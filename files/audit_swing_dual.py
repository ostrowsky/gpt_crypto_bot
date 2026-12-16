"""Core AW+S plus independent quiet recoveries. Offline, see swing-dual.md."""
from collections import defaultdict, deque
import json
from pathlib import Path
import sys

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_swing_capture as c
from audit_swing_capture import a, ext, f, r

OUT = a.ROOT / ".runtime/swing_dual_20261216"
CONFIG = {"base": (10, 0, 0.), "alone": (0, 10, .10), "shared": (10, 10, .10),
          "two": (10, 2, .05), "one": (10, 1, .025), "split": (8, 2, .50)}


def save(name, obj):
    (OUT/(name+".json")).write_text(json.dumps(obj, allow_nan=False), encoding="utf8")


def signals(p):
    close, low, sd = p["c"], p["low_bar"], p["sd"]
    bottom = np.full_like(close, np.nan)
    bottom[11:] = a.windows(close, 12, axis=0).min(axis=-1)
    before = r.lag(f.prior(close, 42, np.max), 11)
    bounce = np.log(close/bottom)
    higher = low > r.lag(low, 1)
    early = ((sd <= .03) & (np.log(before/bottom) >= 3*sd)
             & (bounce >= .25*sd) & (bounce <= 1.5*sd)
             & (close > f.prior(close, 3, np.max)) & higher)
    early[1:] = early[1:] & ~early[:-1]
    confirmed = np.zeros_like(early)
    confirmed[1:] = early[:-1] & higher[1:] & (close[1:] > close[:-1]) & np.isfinite(sd[1:])
    return early, confirmed


def account(p, spans, main, extra, mode, cost, exclude=None, cache=None):
    limits = CONFIG[mode]
    separate = mode == "split"
    cash = [9000., 1000.] if separate else [10000.]
    active, tickets, curve = {}, [], []
    blocked, pnl = [0, 0], [0., 0.]
    weights = {} if cache is None else cache
    peak, dd, exposure = 10000., 0., 0.
    for left, right, cohort in spans:
        free = {}
        for i in range(left, right+1):
            px = p["o"][i] if i < right else p["c"][i-1]
            for s, (qty, due, owner, paid) in list(active.items()):
                if due == i or i == right:
                    proceeds = qty*px[s]*(1-cost)
                    cash[owner if separate else 0] += proceeds
                    pnl[owner] += proceeds-paid
                    del active[s]
            balances = cash.copy()
            counts = [0, 0]
            for s, (qty, _, owner, _) in active.items():
                counts[owner] += 1
                balances[owner if separate else 0] += qty*px[s]*(1-cost)
            equity = sum(balances)
            if i < right:
                for owner, orders in enumerate((main, extra)):
                    if not limits[owner]:
                        continue
                    slot = owner if separate else 0
                    for s, x, margin in orders.get(i, ()):
                        if s == exclude or s not in cohort:
                            continue
                        if (s in active or i < free.get(s, 0) or len(active) >= 10
                                or counts[owner] >= limits[owner] or cash[slot] <= 1e-9):
                            blocked[owner] += 1
                            continue
                        weight = limits[2]
                        if owner == 0:
                            k = i, s, tuple(active), margin
                            if k not in weights:
                                weights[k] = ext.weight(p, i, s, active, margin)
                            weight = weights[k]
                        paid = min(cash[slot], balances[slot]*weight)
                        qty = paid/(px[s]*(1+cost))
                        cash[slot] -= paid
                        equity += qty*px[s]*(1-cost)-paid
                        due = x if x is not None and x < right else None
                        active[s] = qty, due, owner, paid
                        free[s] = i+6
                        counts[owner] += 1
                        tickets.append((s, i, due, owner, paid))
            assert len(active) <= 10 and min(cash) >= 0 and np.isfinite(equity)
            peak = max(peak, equity)
            dd = max(dd, 1-equity/peak)
            curve.append(equity)
            exposure += 1-sum(cash)/equity
        assert not active
    final = sum(cash)
    assert abs(sum(pnl)+10000-final) < 1e-5
    return dict(tickets=tickets, net=final/10000-1, final=final, drawdown=dd,
                curve=curve, exposure=exposure/len(curve), blocked=blocked, pnl=pnl)


def score(p, tickets, truth):
    known, lookup, legs = truth
    resolved = 0
    hits = [set(), set(), set()]
    for s, e, x, *_ in tickets:
        if x is None or not known[e, s]:
            continue
        resolved += 1
        idx = lookup.get((s, e))
        if idx is None:
            continue
        b, top, _ = legs[idx]
        result = a.hit(legs[idx], p["c"][b, s], p["c"][top, s], e, x,
                       p["o"][e, s], p["o"][x, s])
        for group, passed in zip(hits, result):
            if passed:
                group.add(idx)
    return dict(signals=len(tickets), known=resolved, unknown=len(tickets)-resolved,
                early=len(hits[0]), timed=len(hits[1]), full=len(hits[2]),
                precision=a.ratio(len(hits[2]), resolved), ids=hits)


def compare(s, base):
    ids = s.pop("ids")
    s.update(new_early=len(ids[0]-base[0]), new_full=len(ids[2]-base[2]),
             lost_full=len(base[2]-ids[2]))
    return s


def core(p, name, eligible, hi):
    pool = c.read("pool_"+name)
    with np.load(c.OUT/(name+".npz"), allow_pickle=False) as arrays:
        rows, _ = c.candidates(p, pool, arrays, eligible, hi)
    # Reuse the original exits. No duration override or add-on was enabled in S.
    paths = {j: [(pool[j][2], None)] for j, *_ in rows}
    return {i: [(s, x, margin) for s, x, _, margin, _ in orders]
            for i, orders in c.schedule(rows, paths, "S", 0.).items()}


def ledger(p, tickets):
    return [dict(symbol=p["syms"][s], entry=a.iso(p["t"][e]), buy=p["o"][e, s],
                 paid=paid, owner="recovery" if owner else "core",
                 exit=a.iso(p["t"][x]) if x else None, sell=p["o"][x, s] if x else None)
            for s, e, x, owner, paid in tickets]


def proposals(p, stream, eligible, spans):
    orders = defaultdict(list)
    expiry = {i: right for left, right, _ in spans for i in range(left, right)}
    for s, e, x in stream:
        if eligible[e, s]:
            orders[e].append((s, x if x is not None and x < expiry[e] else None, 0.))
    for group in orders.values():
        group.sort(key=lambda v: p["syms"][v[0]])
    return orders


def watch(p, stream, truth, fills, base, spans):
    # Ignore starts already held or bought by core on this clock.
    held = defaultdict(set)
    expiry = {i: right for left, right, _ in spans for i in range(left, right)}
    for s, e, x, *_ in fills:
        for i in range(e, x or expiry[e]):
            held[i].add(s)
    signals = [(s, e, x) for e in sorted(stream) for s, x, _ in stream[e] if s not in held[e]]
    solo = compare(score(p, signals, truth), base)
    union = compare(score(p, fills+signals, truth), base)
    return dict(watch=solo, combined=union, per_month=len(signals)*180/len(expiry),
                trx=[a.iso(p["t"][e]) for s, e, _ in signals if p["syms"][s] == "TRXUSDT"
                     and p["t"][e] >= a.ms("2026-12-01")]), signals


def profitable(p, stream, spans):
    """Filter funding using virtual exits strictly before this open."""
    approved = {}
    for left, right, _ in spans:
        history, pending = deque(), defaultdict(list)
        for i in range(left, right):
            while history and history[0][0] < i-90*6:
                history.popleft()
            group = stream.get(i, ())
            if group and len(history) >= 10 and sum(v for _, v in history) > 0:
                approved[i] = group
            for s, buy in pending.pop(i, ()):
                history.append((i, p["o"][i, s]/buy*(1-a.COST)/(1+a.COST)-1))
            for s, x, _ in group:
                if x is not None:
                    pending[x].append((s, p["o"][i, s]))
    return approved


def run(p, cohort, flags, name, lo, hi):
    print(name, flush=True)
    spans = f.blocks(p, lo, hi, cohort)
    eligible, count = f.universe(p, spans)
    truth = a.labels(p, lo, hi)
    main = core(p, name, eligible, hi)
    raw = r.simulate(p, flags, [(k, "patient") for k in flags], lo, hi)
    ref = c.read(name)
    info = ref["info"]
    assert count == info["eligible_trends"] and len(truth[2]) == info["trends"]
    weights, arms, alerts, chart = {}, {}, {}, {}
    trx = p["syms"].index("TRXUSDT")
    baseline = account(p, spans, main, {}, "base", a.COST, cache=weights)
    fills = baseline["tickets"]
    ids = score(p, fills, truth)["ids"]
    starts = {(s, e) for s, e, *_ in fills}

    for kind in flags:
        stream = proposals(p, raw[kind, "patient"], eligible, spans)
        alerts[kind], notes = watch(p, stream, truth, fills, ids, spans)
        if name == "continuous":
            save("alerts_"+kind, ledger(p, [(s, e, x, 1, None) for s, e, x in notes]))
        for variant in [*CONFIG, "gated"]:
            mode = "two" if variant == "gated" else variant
            orders = profitable(p, stream, spans) if variant == "gated" else stream
            if mode == "base" and "base" in arms:
                continue
            key = kind+"_"+variant if mode != "base" else mode
            row = account(p, spans, main, orders, mode, a.COST, cache=weights)
            row["stress"] = account(p, spans, main, orders, mode, 2*a.COST, cache=weights)["net"]
            tickets, curve = row.pop("tickets"), row.pop("curve")
            row["score"] = compare(score(p, tickets, truth), ids)
            row["recovery"] = compare(score(p, [v for v in tickets if v[3]], truth), ids)
            row["lost_starts"] = len(starts-{(s, e) for s, e, _, owner, _ in tickets if not owner})
            if key == "base":
                ctrl = ref["arms"]["S"]
                for k in ("net", "stress", "drawdown"):
                    assert abs(row[k]-ctrl[k]) < 1e-8, (name, k, row[k], ctrl[k])
                for k in ("signals", "known", "early", "timed", "full"):
                    assert row["score"][k] == ctrl["score"][k], (name, k)
            if name == "continuous":
                chart[key] = np.round(curve[:-1:6]+[curve[-1]], 2).tolist()
                trades = ledger(p, tickets)
                row["trx"] = [t for t in trades if t["symbol"] == "TRXUSDT" and t["entry"] >= "2026-12-01"]
                save("ledger_"+key, trades)
                other = account(p, spans, main, orders, mode, a.COST, exclude=trx, cache=weights)
                row["without_trx"] = dict(net=other["net"], full=score(p, other["tickets"], truth)["full"])
                if key == "base":
                    other_ids = score(p, other["tickets"], truth)["ids"]
                    for variant in flags:
                        all_orders = proposals(p, raw[variant, "patient"], eligible, spans)
                        filtered = {i: [v for v in group if v[0] != trx] for i, group in all_orders.items()}
                        extra, _ = watch(p, filtered, truth, other["tickets"], other_ids, spans)
                        save("without_trx_"+variant, extra)
            arms[key] = row
            print(key, len(tickets), row["score"]["full"], round(row["net"], 4), flush=True)
    if chart:
        chart["btc"] = c.read("chart")["btc"]
        save("chart", chart)
    save(name, dict(info=info, arms=arms, alerts=alerts))
    return arms


def decision(data, key):
    if key == "base":
        return "control"
    passed = True
    for name in ("validation", "test"):
        row, ref = data[name][key], data[name]["base"]
        if row["score"]["known"] < 100:
            return "unknown"
        passed &= row["score"]["full"] > ref["score"]["full"] and row["drawdown"] <= .25
        passed &= all(row[k] > max(0, ref[k]) for k in ("net", "stress"))
    return "shortlist" if passed else "reject"


def replay():
    OUT.mkdir(exist_ok=True)
    p, cohort, windows = c.load()
    inputs = c.read("inputs")
    assert p["sources"] == inputs["sources"]
    inputs["cache"] = {v.name: a.digest(v) for name, _, _ in windows
                       for v in (c.OUT/(name+".npz"), c.OUT/("pool_"+name+".json"))}
    inputs["code"] = {v.__name__: a.digest(Path(v.__file__))
                      for v in (a, c, c.o, r, f, ext, sys.modules[__name__])}
    save("inputs", inputs)
    early, confirmed = signals(p)
    flags = dict(early=early, confirmed=confirmed)
    data = {name: run(p, cohort, flags, name, lo, hi) for name, lo, hi in windows}
    save("verdict", {k: dict(status=decision(data, k),
                             mixed_net=(1+data["discovery"][k]["net"]) *
                                       (1+data["continuous"][k]["net"])-1)
                     for k in data["continuous"]})


if __name__ == "__main__":
    replay()
