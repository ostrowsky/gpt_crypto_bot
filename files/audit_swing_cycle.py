"""Offline paired swing research. See docs/specs/swing-cycle-replay.md."""
from collections import defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as windows

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".runtime/regime_start_history"
OUT = ROOT / ".runtime/swing_cycle_20261216"
STEP = 14_400_000
COST = .0015
CONTROLS = ["day_atr2", "day_atr3", "breadth_sigma"]
HYBRIDS = [f"{k}_{stop}" for k in ("break", "grind", "either", "capped")
           for stop in ("atr2", "atr3", "tight")]
EXTRA = ["quiet_tight", "either_lock", "quiet_lock"]


def ms(day):
    return int(datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp() * 1000)


def iso(t):
    return datetime.fromtimestamp(int(t) / 1000, timezone.utc).isoformat()


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def runs(valid):
    edges = np.flatnonzero(np.diff(np.r_[False, valid, False]))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def indicators(t, c, h, low):
    """One continuous segment. No rolling calculation straddles a missing bar."""
    n = len(c)
    f = {k: np.full(n, np.nan) for k in
         ("sd", "atr", "high", "don", "floor", "ma", "ret", "rise", "r2")}
    if n < 366:
        return f
    end = np.flatnonzero((t + STEP) % (6 * STEP) == 0)
    end = end[end >= 5]
    if len(end) >= 61:
        sd = windows(np.diff(np.log(c[end])), 60).std(axis=1, ddof=1)
        f["sd"][end[60]:] = np.clip(np.repeat(sd, 6)[:n-end[60]], .01, .12)
    prev = np.r_[c[0], c[:-1]]
    tr = np.maximum(h, prev) - np.minimum(low, prev)
    atr = f["atr"]
    atr[0] = tr[0]
    for i in range(1, n):
        atr[i] = atr[i-1] + (tr[i] - atr[i-1]) / 14
    f["high"][6:] = windows(h[:-1], 6).max(axis=1)
    f["don"][30:] = windows(c[:-1], 30).max(axis=1)
    f["floor"][29:] = windows(c, 30).min(axis=1)
    f["ma"][149:] = windows(c, 150).mean(axis=1)
    f["ret"][6:] = c[6:] / c[:-6] - 1
    y = windows(np.log(c), 12)
    y = y - y.mean(axis=1, keepdims=True)
    x = np.arange(12) - 5.5
    slope = (y * x).sum(axis=1) / (x @ x)
    f["rise"][11:] = slope * 11
    f["r2"][11:] = slope**2 * (x @ x) / np.maximum(1e-20, (y*y).sum(axis=1))
    return f


def load(with_activity=False, *, tail=None, end="2026-12-16T12:00"):
    tail = tail or OUT / "binance_tail"
    receipt = json.loads((tail / "receipt.json").read_bytes())
    cutoff = ms(end)
    assert cutoff == receipt["end_ms"]
    syms = sorted(receipt["symbols"])
    assert len(syms) == 105
    clock = np.arange(ms("2017-08-17T04:00"), cutoff, STEP)
    p = dict(t=clock, syms=syms, sources={})
    for s, sym in enumerate(syms):
        path = CACHE / sym / "4h.npz"
        with np.load(path, allow_pickle=False) as z:
            fields = ("t", "o", "h", "l", "c", "v") if with_activity else ("t", "o", "h", "l", "c")
            a = np.column_stack([z[k] for k in fields])
            a = a[a[:, 0] + STEP <= int(z["requested_end_ms"])]
        file = tail / (sym + ".json")
        assert digest(file) == receipt["symbols"][sym]["sha256"]
        b = np.array([row[:len(fields)] for row in json.loads(file.read_bytes())
                      if int(row[6]) < cutoff], float).reshape(-1, len(fields))
        _, ia, ib = np.intersect1d(a[:, 0], b[:, 0], return_indices=True)
        np.testing.assert_allclose(a[ia], b[ib], rtol=1e-8, atol=1e-12)
        d = np.vstack((a, b[b[:, 0] > a[-1, 0]]))
        t = d[:, 0].astype(np.int64)
        assert np.all(np.diff(t) > 0) and np.isfinite(d).all() and d[:, 3].min() > 0
        assert (d[:, 2] >= np.maximum(d[:, 1], d[:, 4])).all()
        assert (d[:, 3] <= np.minimum(d[:, 1], d[:, 4])).all()
        idx = np.searchsorted(clock, t)
        assert np.array_equal(clock[idx], t)
        chunks = np.split(np.arange(len(t)), np.flatnonzero(np.diff(t) != STEP) + 1)
        p["sources"][sym] = dict(first=iso(t[0]), end=iso(t[-1]+STEP), bars=len(t),
                                  gaps=len(chunks)-1, archive=digest(path), tail=digest(file))
        for ids in chunks:
            _, o, h, low, c = d[ids, :5].T
            f = indicators(t[ids], c, h, low)
            if with_activity:
                f.update(high_bar=h, low_bar=low, volume=d[ids, 5])
            for key, values in dict(f, o=o, c=c).items():
                if key not in p:
                    p[key] = np.full((len(clock), len(syms)), np.nan)
                p[key][idx[ids], s] = values
    return p


def throttle(flag, r2):
    out = np.zeros_like(flag)
    free = 0
    for i in np.flatnonzero(flag.any(axis=1)):
        if i >= free:
            col = np.argmax(np.where(flag[i], r2[i], -np.inf))
            out[i, col] = True
            free = i+2
    return out


def signals(p, names):
    c, sd = p["c"], p["sd"]
    valid = np.isfinite(sd)
    have = np.isfinite(p["ma"])
    n = have.sum(axis=1)
    breadth = ((n >= 10) & (2*(c > p["ma"]).sum(axis=1) >= n))[:, None]
    ret = p["ret"]
    btc = p["syms"].index("BTCUSDT")
    regime = (ret > 0) & (breadth | (ret > ret[:, btc:btc+1]))
    breakout = c > p["high"]
    grind = (p["r2"] >= .65) & (p["rise"] >= .5*sd)
    either = breakout | grind
    cap = np.log(c / p["floor"]) <= 2*sd
    flags = {"day": breakout, "breadth": (c > p["don"]) & breadth,
             "break": breakout & regime, "grind": grind & regime,
             "either": either & regime, "capped": either & regime & cap}
    for key, flag in flags.items():
        flag = flag & valid
        if key != "breadth":
            flag[1:] = flag[1:] & ~flag[:-1]
        flags[key] = flag
    if any(name.startswith("quiet_") for name in names):
        flags["quiet"] = throttle(flags["either"], p["r2"])
    return np.stack([flags[name.split("_")[0]] for name in names])


def swings(c, sd):
    """Closed legs for scoring only. The last unresolved low censors entries."""
    low = peak = 0
    legs = []
    log = np.log(c)
    for i in range(1, len(c)):
        if log[i] > log[peak]:
            peak = i
        if log[peak] - log[i] >= 2.5*sd[low]:
            g = log[peak] - log[low]
            if peak-low >= 24 and g >= max(np.log1p(.08), 4*sd[low])-1e-12:
                third = low + int(np.flatnonzero(log[low:peak+1] >= log[low]+g/3)[0])
                legs.append((low, peak, third))
            low = peak = i
        elif log[i] <= log[low]:
            low = peak = i
    return legs, low


def hit(leg, bottom, top, entry, exit_at, buy, sell):
    a, k, first = leg
    early = a < entry <= first and bottom <= buy <= bottom*(top/bottom)**(1/3)
    timed = early and abs(exit_at - k - 1) <= 6
    full = timed and sell >= bottom + .8*(top-bottom) and sell*(1-COST) > buy*(1+COST)
    return early, timed, full


def simulate(p, entries, stops, left, right):
    """Store actual fill indices. Mark unclosed trades with None at gaps or end."""
    v, _, s = entries.shape
    tickets = [[] for _ in stops]
    active = np.full((v, s), -1)
    peak, floor, price, sigma = [np.zeros((v, s)) for _ in range(4)]
    free = np.zeros((v, s), int)
    kind = np.array(stops)[:, None]
    base = np.where((kind == "atr2") | (kind == "fast"), 2., np.where(kind == "patient", 4., 3.))
    tight, wide = kind == "tight", kind == "sigma"
    lock = (kind == "lock") | (kind == "fast") | (kind == "patient")
    min_gain = np.where(kind == "fast", 1.04, np.where(kind == "patient", 1.08, 1.06))
    retain = np.where(kind == "patient", .85, .9)
    use_lock = lock.any()

    def close(mask, at):
        for j, col in zip(*np.nonzero(mask)):
            tickets[j].append((int(col), int(active[j, col]), at))
        active[mask] = -1

    for i in range(left, right):
        c = p["c"][i]
        if i == right-1:
            close(active >= 0, None)
            break
        op = p["o"][i+1]
        valid = np.isfinite(c) & np.isfinite(op) & np.isfinite(p["c"][i+1])
        close((active >= 0) & ~valid, None)
        peak = np.fmax(peak, c)
        mult = np.where(tight & (peak >= price*np.exp(2*sigma)), 1.5, base)
        trail = np.where(wide, peak*np.exp(-3*sigma), peak-mult*p["atr"][i])
        if use_lock:
            armed = lock & (peak >= price*np.maximum(min_gain, np.exp(base*sigma)))
            trail = np.where(armed, np.maximum(trail, price+retain*(peak-price)), trail)
        floor = np.fmax(floor, trail)
        buy = entries[:, i] & valid & (active < 0) & (i+1 >= free)
        close((active >= 0) & (c < floor), i+1)
        if buy.any():
            active[buy] = i+1
            free[buy] = i+7
            price = np.where(buy, op, price)
            peak = np.where(buy, op, peak)
            sigma = np.where(buy, p["sd"][i], sigma)
            initial = np.where(wide, op*np.exp(-3*sigma), op-base*p["atr"][i])
            floor = np.where(buy, initial, floor)
    return tickets

def labels(p, left, right):
    lookup = {}
    legs = []
    known = np.zeros_like(p["c"], bool)
    for s in range(len(p["syms"])):
        for lo, hi in runs(np.isfinite(p["sd"][left:right, s])):
            lo, hi = left+lo, left+hi
            completed, boundary = swings(p["c"][lo:hi, s], p["sd"][lo:hi, s])
            known[lo+1:lo+boundary+1, s] = True
            for a, k, third in completed:
                leg = (lo+a, lo+k, lo+third)
                for entry in range(leg[0]+1, leg[2]+1):
                    lookup[s, entry] = len(legs)
                legs.append(leg)
    return known, lookup, legs


def ratio(x, n):
    return x/n if n else None


def score(p, tickets, truth, days):
    known, lookup, legs = truth
    early, timed, full = set(), set(), set()
    resolved = positive = completed = 0
    lag, giveback = [], []
    c, o = p["c"], p["o"]
    for s, e, x in tickets:
        if x is None:
            continue
        completed += 1
        positive += int(o[x, s]*(1-COST) > o[e, s]*(1+COST))
        if not known[e, s]:
            continue
        resolved += 1
        pos = lookup.get((s, e))
        if pos is None:
            continue
        a, k, _ = legs[pos]
        ok, near, good = hit(legs[pos], c[a, s], c[k, s], e, x, o[e, s], o[x, s])
        if ok and pos not in early:
            early.add(pos)
            lag.append(4*(x-k-1))
            giveback.append(1-o[x, s]/c[k, s])
        if near:
            timed.add(pos)
        if good:
            full.add(pos)
    return dict(trends=len(legs), signals=len(tickets), per_day=len(tickets)/days,
                known=resolved, unknown=len(tickets)-resolved, closed=completed,
                positive=positive, early=len(early), timed=len(timed), full=len(full),
                recall=ratio(len(full), len(legs)), precision=ratio(len(full), resolved),
                f1=ratio(2*len(full), len(legs)+resolved) if resolved and legs else None,
                median_first_exit_hours=float(np.median(lag)) if lag else None,
                median_first_giveback=float(np.median(giveback)) if giveback else None)


def account(p, tickets, left, right, cohort, cost):
    """One shared account on a continuous grid. Exits release cash before buys."""
    scheduled = defaultdict(list)
    for s, e, x in tickets:
        if s in cohort:
            scheduled[e].append((s, x))
    holds = {}
    cash = peak = 10000.
    opened = missed = 0
    drawdown = 0.
    accepted = []
    for i in range(left, right+1):
        px = p["o"][i] if i < right else p["c"][right-1]
        for s, (units, x) in list(holds.items()):
            if x == i or i == right:
                cash += units*px[s]*(1-cost)
                del holds[s]
        equity = cash + sum(u*px[s]*(1-cost) for s, (u, _) in holds.items())
        budget = equity/10
        for s, x in sorted(scheduled.get(i, []), key=lambda pair: p["syms"][pair[0]]):
            assert s not in holds
            if len(holds) >= 10 or cash <= 1e-9:
                missed += 1
                continue
            spend = min(cash, budget)
            units = spend/(px[s]*(1+cost))
            cash -= spend
            equity += units*px[s]*(1-cost)-spend
            holds[s] = units, x
            opened += 1
            accepted.append((s, i, x))
        assert cash >= 0 and np.isfinite(equity)
        peak = max(peak, equity)
        drawdown = max(drawdown, 1-equity/peak)
    btc = p["syms"].index("BTCUSDT")
    benchmark = p["c"][right-1, btc]/p["o"][left, btc]*(1-cost)/(1+cost)-1
    return dict(opened=opened, missed=missed, net=cash/10000-1, drawdown=drawdown,
                btc=benchmark, accepted=accepted)


def historical(p, tickets, right):
    """Discovery supplement. No marks across missing BTC bars."""
    btc = p["syms"].index("BTCUSDT")
    blocks = []
    capital = benchmark = 1.
    bars = 0
    for lo, hi in runs(np.isfinite(p["c"][:right, btc])):
        prices = np.isfinite(p["c"][lo:hi])
        continuous = prices[-1] & ~np.any(prices[:-1] & ~prices[1:], axis=0)
        cohort = np.flatnonzero(continuous).tolist()
        events = [(s, e, x if x is not None and x < hi else None)
                  for s, e, x in tickets if lo <= e < hi]
        r = account(p, events, lo, hi, cohort, COST)
        r.pop("accepted")
        blocks.append(dict(start=iso(p["t"][lo]), end=iso(p["t"][hi-1]+STEP),
                           symbols=len(cohort), **r))
        capital *= 1+r["net"]
        benchmark *= 1+r["btc"]
        bars += hi-lo
    return dict(net=capital-1, btc=benchmark-1, bars=bars, blocks=blocks)


def choose(rows):
    pool = [name for name in HYBRIDS if rows[name]["f1"] is not None]
    pool.sort(key=lambda k: (-rows[k]["f1"], rows[k]["signals"], k))
    quiet = [k for k in pool if rows[k]["per_day"] <= 3]
    return list(dict.fromkeys(pool[:1] + quiet[:1]))


def replay(p, names, left, right, cohort, incident=False):
    truth = labels(p, left, right)
    tickets = simulate(p, signals(p, names), [k.split("_")[1] for k in names], left, right)
    days = (right-left)/6
    rows = {}
    for name, events in zip(names, tickets):
        row = score(p, events, truth, days)
        if cohort:
            for mult, key in [(1, "portfolio"), (2, "stress")]:
                r = account(p, events, left, right, cohort, COST*mult)
                accepted = r.pop("accepted")
                if mult == 1:
                    r["full_cycles"] = score(p, accepted, truth, days)["full"]
                row[key] = r
        elif left == 0:
            row["historical"] = historical(p, events, right)
        if incident:
            row["trx"] = [
                dict(entry=iso(p["t"][e]), buy=p["o"][e, s],
                     exit=iso(p["t"][x]) if x is not None else None,
                     sell=p["o"][x, s] if x is not None else None)
                for s, e, x in events if p["syms"][s] == "TRXUSDT" and
                (x is None or p["t"][x] >= ms("2026-12-01"))]
        rows[name] = row
        print(name, "trends", row["trends"], "signals", row["signals"], "early", row["early"],
              "timed", row["timed"], "full", row["full"], "net", row.get("portfolio", {}).get("net"))
    return rows


def save(name, data):
    (OUT / name).write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf8")


def main():
    p = load()
    t = p["t"]
    a, b = np.searchsorted(t, [ms("2024-01-01"), ms("2026-01-01")]).tolist()
    cohort = np.flatnonzero(np.isfinite(p["c"][a:]).all(axis=0)).tolist()
    assert p["syms"].index("BTCUSDT") in cohort
    save("inputs.json", dict(sources=p["sources"], script=digest(Path(__file__)),
                             receipt=digest(OUT/"binance_tail/receipt.json"),
                             cohort=[p["syms"][i] for i in cohort], cost=COST))
    print("cohort", len(cohort), "discovery", iso(t[0]))
    discovery = replay(p, CONTROLS+HYBRIDS, 0, a, [])
    save("discovery.json", discovery)
    print("validation")
    val = replay(p, CONTROLS+HYBRIDS, a, b, cohort)
    chosen = choose(val)
    assert chosen
    save("validation.json", dict(rows=val, selected=chosen))
    print("frozen", chosen, "test")
    check = replay(p, CONTROLS+chosen, b, len(t), cohort, True)
    verdict = {}
    for k in chosen:
        gates = []
        for rows in (val, check):
            for field in ("precision", "recall"):
                gates.append(rows[k][field] > max(rows[c][field] for c in CONTROLS))
            for key in ("portfolio", "stress"):
                r = rows[k][key]
                gates.append(r["net"] > max(0, r["btc"]))
        verdict[k] = "shortlist" if all(gates) else "reject"
    save("test.json", dict(rows=check, verdict=verdict, diagnostic=True))
    print(verdict)
    print("Post hoc diagnostics only")
    extra = {}
    for name, lo, hi in (("discovery", 0, a), ("validation", a, b), ("test", b, len(t))):
        extra[name] = replay(p, EXTRA, lo, hi, cohort if lo else [], lo == b)
    save("exploratory.json", extra)


if __name__ == "__main__":
    main()
