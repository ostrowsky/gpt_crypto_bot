"""Five pre-specified offline WATCH filters. See docs/specs/swing-five.md."""
import gzip
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_swing_cycle as a
import audit_swing_start_features as starts

OUT = a.ROOT / ".runtime/swing_five_20261216"
HOUR = 3600000
DELAYED = ("pullback", "watch_two", "watch_one")


def read(path):
    return json.loads(path.read_bytes())


def flow(q, n, taker, trigger):
    """Pre-breakout day vs six prior days. The trigger candle is excluded."""
    if trigger < 42:
        return None
    history = slice(trigger-42, trigger-6)
    recent = slice(trigger-6, trigger)
    day, old = q[recent].sum(), q[history].sum()
    buys = taker[recent].sum()
    trades, prior = n[recent].sum(), n[history].sum()
    if not np.isfinite([day, old, buys, trades, prior]).all() or min(day, old, trades, prior) <= 0:
        return None
    return buys/day, (day/trades)/(old/prior)


def position(t, oi, funding):
    """No look-through to the next settlement or the current OI tick."""
    now = oi.get(t-300000)
    prev = oi.get(t-300000-a.STEP)
    delta = now/prev-1 if now and prev and min(now, prev) > 0 else None
    idx = np.searchsorted(funding[:, 0], t, side="left")-1
    rate = float(funding[idx, 1]) if idx >= 0 and t-funding[idx, 0] <= 12*HOUR else None
    return delta, rate


def regime(old, current, was_up, up, n):
    if n < 20:
        return None, None
    return bool(old < .5 and current-old >= .10 and up > .5), bool(was_up < .5 and up >= .60)


def delays(path, support, atr):
    """Return decision offsets for the pullback and two confirmation rules."""
    peak = path[0]
    dipped = False
    pull = two = one = None
    for k, price in enumerate(path[1:13], 1):
        if not np.isfinite(price) or price <= support:
            break
        if k <= 6:
            if one is None and price > path[0]:
                one = k
            if two is None and price > path[k-1] > path[0]:
                two = k
        if dipped and price > path[k-1] and pull is None:
            pull = k
        peak = max(peak, price)
        dipped |= peak-price >= .5*atr
    return pull, two, one


def replay_delays(p, events, offsets, left, right):
    flags = np.zeros((len(offsets), *p["c"].shape), bool)
    for j, row in enumerate(offsets):
        for (s, e, _), after in zip(events, row, strict=True):
            if after is not None and e+after < right:
                flags[j, e-1+after, s] = True
    return a.simulate(p, flags, ["lock"]*len(offsets), left, right)


def interest():
    """Read only the two historical intraday marks per trigger, including unsorted ZIP rows."""
    local = read(OUT/"local_oi.json")
    result = {sym: {int(t): v for t, v in rows.items()} for sym, rows in local.items()}
    for path in (OUT/"oi").glob("*.zip"):
        contract, day = path.stem.split("-metrics-")
        sym = contract.removeprefix("1000")
        if sym not in result:
            continue
        with zipfile.ZipFile(io.BytesIO(path.read_bytes())) as z:
            data = z.read(z.namelist()[0]).splitlines()
        assert data[0].startswith(b"create_time,symbol,sum_open_interest,")
        midnight = a.ms(day)
        for line in data[1:]:
            if line[13:19] != b":55:00":
                continue
            hour = int(line[11:13])
            if hour % 4 != 3:
                continue
            date, name, oi, _ = line.split(b",", 3)
            if date[:10].decode() != day or name.decode() != contract or not oi:
                continue
            v = float(oi)
            if np.isfinite(v) and v > 0:
                result[sym][midnight+(hour+1)*HOUR-300000] = v
    return result


def market_data(p):
    for key in ("quote", "trades", "taker"):
        p[key] = np.full_like(p["c"], np.nan)
    oi = interest()
    funding = {}
    for s, sym in enumerate(p["syms"]):
        fund = np.asarray(read(OUT/"fund"/(sym+".json")), float).reshape(-1, 2)
        assert (np.diff(fund[:, 0]) > 0).all() and np.isfinite(fund).all()
        funding[s] = fund
        rows = json.loads(gzip.decompress((OUT/"spot"/(sym+".json.gz")).read_bytes()))
        rows.extend([[r[k] for k in (0, 4, 5, 7, 8, 9, 10)]
                     for r in read(a.OUT/"binance_tail"/(sym+".json"))])
        arr = np.asarray(rows, float)
        t = np.searchsorted(p["t"], arr[:, 0])
        assert np.array_equal(p["t"][t], arr[:, 0]) and (np.diff(t) > 0).all()
        assert np.isfinite(arr).all() and (arr[:, 6] <= arr[:, 3]+1e-6).all()
        same = np.isclose(p["c"][t, s], arr[:, 1], rtol=1e-8, atol=1e-12)
        same &= np.isclose(p["volume"][t, s], arr[:, 2], rtol=1e-7, atol=1e-8)
        for key, col in (("quote", 3), ("trades", 4), ("taker", 6)):
            p[key][t[same], s] = arr[same, col]
    return oi, funding


def conditions(p, events, oi, funding, right):
    c, ma, ret = p["c"], p["ma"], p["ret"]
    screens = []
    following = {}
    for s, e, _ in reversed(events):
        i, sym = e-1, p["syms"][s]
        t = int(p["t"][e])
        act = flow(p["quote"][:, s], p["trades"][:, s], p["taker"][:, s], i)
        quiet = abs(np.log(c[i-1, s]/c[i-7, s])) < p["sd"][i-1, s]
        pressure = None if act is None else bool(quiet and act[0] > .52)
        accumulation = None if act is None else bool(pressure and act[1] > 1)
        change, rate = position(t, oi[sym], funding[s])
        rising = None if change is None else bool(change > 0)
        cheap = None if rate is None else bool(rate <= .0001)
        pair = change is not None and rate is not None
        both = np.isfinite(ma[i]) & np.isfinite(ma[i-6])
        count = int(both.sum())
        old, now, was_up, up = [float(np.count_nonzero(x & both)/max(count, 1)) for x in
                                 (c[i-6] > ma[i-6], c[i] > ma[i], ret[i-6] > 0, ret[i] > 0)]
        recovery, turn = regime(old, now, was_up, up, count)
        # Exclude the next original WATCH decision, even if still waiting.
        end = min(right-1, following.get(s, right), i+13)
        following[s] = i
        path = c[i:end, s]
        waiting = delays(path, p["low_bar"][i-6:i, s].min(), p["atr"][i, s])
        row = dict(accumulation=accumulation, pressure=pressure,
                   positioning=bool(rising and cheap) if pair else None,
                   falling=bool(change < 0 and cheap) if pair else None,
                   rising=rising, funding=cheap, recovery=recovery, turn=turn)
        screens.append((row, waiting, dict(buy_share=act[0] if act else None,
                                          trade_ratio=act[1] if act else None,
                                          oi_change=change, rate=rate, breadth=now,
                                          breadth_before=old, positive=up)))
    return screens[::-1]


def summary(p, events, truth, left, right, cohort):
    r = a.score(p, events, truth, (right-left)/6)
    y = starts.classify(p, events, truth, right)
    r["classification"] = starts.counts(y, y[0])
    if events:
        clock = [int(p["t"][e]) for _, e, _ in events]
        r["first"], r["last"] = a.iso(min(clock)), a.iso(max(clock))
    if not cohort:
        r["historical"] = a.historical(p, events, right)
    else:
        for key, cost in (("account", a.COST), ("stress", 2*a.COST)):
            result = a.account(p, events, left, right, cohort, cost)
            funded = result.pop("accepted")
            if key == "account":
                result["full_cycles"] = a.score(p, funded, truth, (right-left)/6)["full"]
            r[key] = result
    return r


def run_window(p, left, right, cohort, oi, funding, original):
    truth = a.labels(p, left, right)
    events = a.simulate(p, a.signals(p, ["either_lock"]), ["lock"], left, right)[0]
    events.sort(key=lambda x: (x[1], x[0]))
    data = conditions(p, events, oi, funding, right)
    offsets = list(zip(*(row[1] for row in data)))
    delayed = replay_delays(p, events, offsets, left, right)
    subsets = {"base": events}
    matched = {}
    for key in data[0][0]:
        subsets[key] = [ev for ev, (row, _, _) in zip(events, data) if row[key]]
        reference = [ev for ev, (row, _, _) in zip(events, data) if row[key] is not None]
        if len(reference) == len(events):
            matched[key] = "base"
        else:
            name = "eligible_" + {"falling": "positioning", "pressure": "accumulation",
                                 "turn": "recovery"}.get(key, key)
            subsets[name] = reference
            matched[key] = name
    for key, tickets in zip(DELAYED, delayed):
        subsets[key] = tickets
        matched[key] = "base"
    results = {}
    for key, tickets in subsets.items():
        row = summary(p, tickets, truth, left, right, cohort)
        if key == "base":
            assert all(row[k] == original[k] for k in ("signals", "early", "timed", "full", "known", "trends"))
            if cohort:
                assert row["account"] == original["portfolio"]
        results[key] = row
        print(key, row["signals"], row["early"], row["full"],
              round(row.get("account", row.get("historical"))["net"], 4), flush=True)
    trx = []
    for (s, e, _), (row, wait, detail) in zip(events, data):
        if p["syms"][s] == "TRXUSDT" and p["t"][e] >= a.ms("2026-12-01"):
            trx.append(dict(watch=a.iso(p["t"][e]), details=detail, rules=row,
                            delays=dict(zip(DELAYED, wait))))
    for record in trx:
        record["fills"] = {}
        for k, tickets in subsets.items():
            if k.startswith("eligible"):
                continue
            for s, e, x in tickets:
                if p["syms"][s] == "TRXUSDT" and 0 <= p["t"][e]-a.ms(record["watch"]) <= 12*a.STEP:
                    record["fills"][k] = dict(entry=a.iso(p["t"][e]), buy=p["o"][e, s],
                                               exit=None if x is None else a.iso(p["t"][x]))
                    break
    return dict(controls=matched, rows=results, trx=trx)


def verdict(windows, key):
    gates = []
    for w in windows:
        row, ref = w["rows"][key], w["rows"][w["controls"][key]]
        if row["known"] < 100 or not ref["known"]:
            return "unknown"
        gates.extend((row["precision"] > ref["precision"],
                      row["account"]["full_cycles"] >= ref["account"]["full_cycles"]))
        for k in ("account", "stress"):
            gates.append(row[k]["net"] > max(row[k]["btc"], 0))
    return "shortlist" if all(gates) else "reject"


def save(name, data):
    (OUT/name).write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf8")


def main():
    print("Loading spot and archived activity", flush=True)
    inputs = read(a.OUT/"inputs.json")
    reference = read(a.OUT/"exploratory.json")
    p = a.load(with_activity=True)
    assert inputs["sources"] == p["sources"]
    oi, funding = market_data(p)
    print("Matched spot", np.isfinite(p["quote"]).sum(), flush=True)
    t = p["t"]
    i, j = np.searchsorted(t, [a.ms("2024-01-01"), a.ms("2026-01-01")]).tolist()
    cohort = [p["syms"].index(k) for k in inputs["cohort"]]
    later = []
    for window, lo, hi in (("discovery", 0, i), ("validation", i, j), ("test", j, len(t))):
        print(window, flush=True)
        report = run_window(p, lo, hi, cohort if lo else [], oi, funding, reference[window]["either_lock"])
        save(window+".json", report)
        if lo:
            later.append(report)
    results = {key: verdict(later, key) for key in later[0]["controls"]}
    print(results, flush=True)
    save("verdict.json", dict(diagnostic=True, verdict=results, script=a.digest(Path(__file__)),
                              baseline=a.digest(a.OUT/"inputs.json"), spot=int(np.isfinite(p["quote"]).sum()),
                              local_oi=a.digest(OUT/"local_oi.json"), funding_pairs=sum(bool(len(f)) for f in funding.values()),
                              archives=len(list((OUT/"oi").glob("*.zip")))))


if __name__ == "__main__":
    main()
