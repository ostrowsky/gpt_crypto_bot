"""Five independent spot strategies. Offline only, see docs/specs/swing-regimes.md."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_swing_cycle as a

OUT = a.ROOT / ".runtime/swing_regimes_20261216"
MODES = ("market", "solo", "reversal", "continuation", "range")
EXITS = ("fast", "lock", "patient")


def rules(f):
    recovery = ((f["old_up"] < .5) & (f["up"] >= .60) & (f["n"] >= 20)
                & (f["daily"] > 0) & (f["close"] > f["short_high"]))
    relative = ((f["daily"] > 0) & (f["daily"] > f["btc"]) & f["higher"]
                & ((f["btc"] <= 0) | ((f["n"] >= 20) & (f["breadth"] < .5)))
                & (f["rise"] >= .5*f["sd"]))
    turn = f["rising"] & f["fading"] & (f["close"] > f["mean"])
    resume = f["trend"] & f["reclaim"]
    breakout = (f["close"] > f["ceiling"]) & f["narrow"]
    return {
        "market_loose": recovery,
        "market_strict": recovery & (f["gain"] >= .10),
        "solo_loose": relative & (f["r2"] >= .55),
        "solo_strict": relative & (f["r2"] >= .75),
        "reversal_loose": turn & (f["drop"] >= 2.5*f["sd"]) & (f["spike"] >= 1.5),
        "reversal_strict": turn & (f["drop"] >= 3.5*f["sd"]) & (f["spike"] >= 2),
        "continuation_loose": resume & (f["depth"] >= 1),
        "continuation_strict": resume & (f["depth"] >= 1.5) & f["higher"],
        "range_loose": breakout & (f["width"] <= 3*f["sd"]) & (f["volume"] >= 1),
        "range_strict": breakout & (f["width"] <= 2*f["sd"]) & (f["volume"] >= 1.5),
    }


def lag(x, k):
    out = np.full_like(x, np.nan)
    out[k:] = x[:-k]
    return out


def roll(x, length, reduce, offset=0):
    out = np.full_like(x, np.nan)
    source = x[:-offset] if offset else x
    out[length-1+offset:] = reduce(a.windows(source, length), axis=1)
    return out


def detectors(p):
    c, ma, ret = p["c"], p["ma"], p["ret"]
    old_ma = lag(ma, 6)
    common = np.isfinite(ma) & np.isfinite(old_ma)
    n = common.sum(axis=1)
    now, old, up, old_up = [np.sum(x & common, axis=1)/np.maximum(1, n) for x in
                            (c > ma, lag(c, 6) > old_ma, ret > 0, lag(ret, 6) > 0)]
    btc = ret[:, p["syms"].index("BTCUSDT")]
    out = {}
    for s in range(len(p["syms"])):
        x, h, low, vol = (p[k][:, s] for k in ("c", "high_bar", "low_bar", "volume"))
        spread = (h-low)/x
        floor = roll(low, 6, np.min)
        mean = roll(x, 6, np.mean)
        peak_vol = roll(vol, 12, np.max)
        ceiling = roll(h, 42, np.max, 1)
        valid = np.isfinite(p["sd"][:, s])
        with np.errstate(divide="ignore", invalid="ignore"):
            signals = rules(dict(
                old_up=old_up, up=up, n=n, breadth=now, gain=now-old,
                daily=ret[:, s], btc=btc, close=x, short_high=roll(x, 3, np.max, 1),
                higher=floor > lag(floor, 6), rise=p["rise"][:, s], sd=p["sd"][:, s],
                r2=p["r2"][:, s], drop=np.log(roll(x, 42, np.max, 12)/roll(low, 12, np.min)),
                spike=peak_vol/roll(vol, 42, np.mean, 12), fading=vol < peak_vol,
                rising=x > lag(x, 1), mean=mean,
                trend=(x > ma[:, s]) & (ma[:, s] > old_ma[:, s]),
                depth=(roll(x, 18, np.max, 6)-floor)/p["atr"][:, s],
                reclaim=(x > mean) & (lag(x, 1) <= lag(mean, 1)),
                ceiling=ceiling, width=np.log(ceiling/roll(low, 42, np.min, 1)),
                narrow=roll(spread, 6, np.mean, 1) < roll(spread, 36, np.mean, 7),
                volume=vol/roll(vol, 42, np.mean, 1)))
        for name, values in signals.items():
            if name not in out:
                out[name] = np.zeros_like(c, bool)
            flag = valid & values
            out[name][:, s] = flag & ~np.r_[False, flag[:-1]]
    out["baseline"] = a.signals(p, ["either_lock"])[0]
    return out


def simulate(p, flags, specs, lo, hi):
    entries, exits = zip(*specs)
    arr = np.stack([flags[k][lo:hi] for k in entries])
    part = {k: p[k][lo:hi] for k in ("o", "c", "sd", "atr")}
    trades = a.simulate(part, arr, list(exits), 0, hi-lo)
    return {spec: [(s, e+lo, x+lo if x is not None else None) for s, e, x in rows]
            for spec, rows in zip(specs, trades)}


def fit(p, flags, end):
    specs = [(name, stop) for name in flags if name != "baseline" for stop in EXITS]
    trades = simulate(p, flags, specs, 0, end)
    truth = a.labels(p, 0, end)
    rows = {k: a.score(p, v, truth, end/6) for k, v in trades.items()}
    chosen = {}
    for mode in MODES:
        candidates = [k for k in specs if k[0].startswith(mode+"_")]
        chosen[mode] = min(candidates, key=lambda k: (
            rows[k]["known"] < 100, -(rows[k]["f1"] or 0), -rows[k]["early"], k))
    priority = sorted(MODES, key=lambda m: (-(rows[chosen[m]]["f1"] or 0), m))
    save("frozen", dict(priority=priority, chosen=chosen,
                        discovery={"|".join(k): v for k, v in rows.items()}))
    return chosen, priority


def merge(p, groups, priority, alphabetical=False):
    """Select an owner at the decision clock. Exit time is never a ranking key."""
    items = {}
    for mode in priority:
        for s, e, x in groups[mode]:
            if (s, e) in items:
                items[s, e][4] += 1
            else:
                items[s, e] = [s, e, x, mode, 1]

    def key(ticket):
        s, e, _, _, votes = ticket
        if alphabetical:
            return e, p["syms"][s]
        return e, -votes, -p["r2"][e-1, s], p["syms"][s]

    return sorted(map(tuple, items.values()), key=key)


def account(p, pool, left, right, cohort, cost, capacity=10, per_mode=None):
    """Single shared cash ledger. Rejected tickets cannot reserve future slots."""
    scheduled = defaultdict(list)
    for s, e, x, mode, votes in pool:
        if s in cohort and left <= e < right:
            scheduled[e].append((s, x, mode))
    active, free = {}, {}
    pnl, opened = Counter(), Counter()
    accepted, owners = [], []
    capital = peak = 10000.
    busy = missed = max_used = limited = 0
    dd = 0.
    for i in range(left, right+1):
        px = p["o"][i] if i < right else p["c"][right-1]
        for s, (units, x, owner, paid) in list(active.items()):
            if x == i or i == right:
                proceeds = units*px[s]*(1-cost)
                pnl[owner] += proceeds-paid
                capital += proceeds
                del active[s]
        equity = capital + sum(hold[0]*px[s]*(1-cost) for s, hold in active.items())
        budget = equity/capacity
        for s, x, owner in scheduled.get(i, []):
            if s in active or i < free.get(s, 0):
                busy += 1
                continue
            if per_mode and sum(h[2] == owner for h in active.values()) >= per_mode:
                limited += 1
                continue
            if len(active) >= capacity or capital <= 1e-9:
                missed += 1
                continue
            paid = min(budget, capital)
            units = paid/(px[s]*(1+cost))
            capital -= paid
            equity += units*px[s]*(1-cost)-paid
            active[s] = units, x, owner, paid
            accepted.append((s, i, x if x is not None and x < right else None))
            owners.append(owner)
            opened[owner] += 1
            free[s] = i+6
        peak = max(peak, equity)
        dd = max(dd, 1-equity/peak)
        max_used = max(max_used, len(active))
        assert max_used <= capacity and capital >= 0 and np.isfinite(equity)
    assert not active and abs(sum(pnl.values())+10000-capital) < 1e-5
    btc = p["syms"].index("BTCUSDT")
    bench = p["c"][right-1, btc]/p["o"][left, btc]*(1-cost)/(1+cost)-1
    return dict(net=capital/10000-1, final=capital, btc=bench, drawdown=dd, max_used=max_used,
                opened=len(accepted), missed=missed, busy=busy, limited=limited, pnl=dict(pnl), by_mode=dict(opened),
                accepted=accepted, owners=owners)


def without_cap(pool, closes):
    """One open signal per symbol across modes, 24h cooldown, no capital constraint."""
    free = {}
    out = []
    for s, e, x, mode, _ in pool:
        if e < free.get(s, 0):
            continue
        out.append((s, e, x))
        if x is None:
            missing = np.flatnonzero(~np.isfinite(closes[e:, s]))
            x = e+int(missing[0]) if len(missing) else len(closes)
        free[s] = max(e+6, x)
    return out


def discovery_account(p, pool, end, fee, per_mode=None):
    btc = p["syms"].index("BTCUSDT")
    capital = benchmark = 1.
    blocks, funded = [], []
    for lo, hi in a.runs(np.isfinite(p["c"][:end, btc])):
        marks = np.isfinite(p["c"][lo:hi])
        subset = set(np.flatnonzero(marks[-1] & ~(marks[:-1] & ~marks[1:]).any(axis=0)))
        r = account(p, pool, lo, hi, subset, fee, per_mode=per_mode)
        capital *= 1+r["net"]
        benchmark *= 1+r["btc"]
        funded.extend(r["accepted"])
        blocks.append(dict(start=a.iso(p["t"][lo]), end=a.iso(p["t"][hi-1]+a.STEP),
                           symbols=len(subset), net=r["net"], btc=r["btc"], opened=r["opened"]))
    return dict(net=capital-1, final=capital*10000, btc=benchmark-1, opened=len(funded),
                blocks=blocks, accepted=funded, owners=[])


def run(p, flags, chosen, priority, lo, hi, cohort, name):
    print(name, flush=True)
    truth = a.labels(p, lo, hi)
    specs = dict(chosen, baseline=("baseline", "lock"))
    raw = simulate(p, flags, list(specs.values()), lo, hi)
    groups = {mode: raw[spec] for mode, spec in specs.items()}
    configs = {mode: [mode] for mode in groups}
    configs.update(combined=priority, alphabetical=priority, balanced=priority)
    if name == "continuous":
        for m in MODES:
            configs["without_"+m] = [k for k in priority if k != m]
    result = {}
    days = (hi-lo)/6
    for strategy, modes in configs.items():
        pool = merge(p, groups, modes, strategy == "alphabetical")
        stream = without_cap(pool, p["c"][:hi])
        total = a.score(p, stream, truth, days)
        row = dict(signal=total, concurrent=sum(t[4] > 1 for t in pool))
        for key, fee in (("account", a.COST), ("stress", 2*a.COST)):
            cap = 2 if strategy == "balanced" else None
            r = (account(p, pool, lo, hi, cohort, fee, per_mode=cap) if lo else
                 discovery_account(p, pool, hi, fee, cap))
            funded = r.pop("accepted")
            owners = r.pop("owners")
            if key == "account":
                r["funded"] = a.score(p, funded, truth, days)
                if name in ("test", "continuous"):
                    row["trx"] = [
                        dict(entry=a.iso(p["t"][e]), buy=p["o"][e, s],
                             exit=None if x is None else a.iso(p["t"][x]),
                             admitted=(s, e, x) in funded)
                        for s, e, x in stream if p["syms"][s] == "TRXUSDT" and
                        (x is None or p["t"][x] >= a.ms("2026-12-01"))]
                if strategy in ("combined", "balanced") and owners:
                    r["attribution"] = {
                        m: a.score(p, [ticket for ticket, owner in zip(funded, owners) if owner == m],
                                   truth, days) for m in modes}
                    ledger = name + ("_ledger" if strategy == "combined" else "_balanced_ledger")
                    save(ledger, [dict(symbol=p["syms"][s], mode=mode, buy=p["o"][e, s],
                                               start=a.iso(p["t"][e]), end=a.iso(p["t"][x]) if x else None,
                                               sell=p["o"][x, s] if x else None)
                                          for (s, e, x), mode in zip(funded, owners)])
            row[key] = r
        result[strategy] = row
        print(strategy, total["known"], total["early"], total["full"], row["account"]["opened"],
              row["account"]["funded"]["full"], round(row["account"]["net"], 4), flush=True)
    save(name, result)
    return result


def decision(later, key):
    gates = []
    for rows in later:
        r, control = rows[key], rows["baseline"]
        if r["signal"]["known"] < 100 or not r["account"]["funded"]["known"]:
            return "unknown"
        gates.extend(r["account"]["funded"][field] > control["account"]["funded"][field]
                     for field in ("full", "precision"))
        gates.extend(r[k]["net"] > max(0, r[k]["btc"]) for k in ("account", "stress"))
    return "shortlist" if all(gates) else "reject"


def save(name, data):
    (OUT/(name+".json")).write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf8")


def main():
    p = a.load(with_activity=True, tail=OUT/"binance_tail", end="2026-12-16T16:00")
    t = p["t"]
    i, j = np.searchsorted(t, [a.ms("2024-01-01"), a.ms("2026-01-01")]).tolist()
    old = json.loads((a.OUT/"inputs.json").read_bytes())
    cohort = {p["syms"].index(k) for k in old["cohort"]}
    assert len(cohort) == 81 and np.isfinite(p["c"][i:, sorted(cohort)]).all()
    assert all(v["archive"] == old["sources"][s]["archive"] for s, v in p["sources"].items())
    save("inputs", dict(cohort=old["cohort"], sources=p["sources"], engine=a.digest(Path(a.__file__)),
                        runner=a.digest(Path(__file__)), candles=int(np.isfinite(p["c"]).sum())))
    print("Indicators", flush=True)
    flags = detectors(p)
    chosen, priority = fit(p, flags, i)
    print("Frozen", chosen, priority, flush=True)
    results = {}
    for name, lo, hi in (("discovery", 0, i), ("validation", i, j), ("test", j, len(t)),
                         ("continuous", i, len(t))):
        results[name] = run(p, flags, chosen, priority, lo, hi, cohort, name)
    verdict = {}
    for key in results["test"]:
        first = results["discovery"][key]["account"]
        second = results["continuous"][key]["account"]
        status = "exploratory" if key == "balanced" else decision([results["validation"], results["test"]], key)
        verdict[key] = dict(decision=status,
                            mixed_net=(1+first["net"])*(1+second["net"])-1,
                            mixed_btc=(1+first["btc"])*(1+second["btc"])-1)
    save("verdict", verdict)
    print(verdict, flush=True)


if __name__ == "__main__":
    main()
