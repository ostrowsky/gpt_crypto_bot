"""Isolate the opportunity cost of each P6 exit branch, frozen BUY stream."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import sys

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_swing_progression as previous
from audit_swing_progression import a, cap, m, r, w

OUT = a.ROOT / ".runtime/swing_opportunity_20261217"
MODES = ("P0", "R", "H", "P6", "P7")


def save(name, obj):
    (OUT/(name+".json")).write_text(json.dumps(obj, default=np.generic.item, allow_nan=False), encoding="utf8")


def records(name):
    trials = previous.read("trials_"+name)
    p6 = previous.read("P6_"+name)
    truth = {(t+3, sym): slow[0][3] for t, _, sym, _, _, _, *slow in cap.read("inputs_"+name) if slow}
    assert len(p6) == len(trials) == len(truth)
    rows = []
    for row, new in zip(trials, p6):
        old = previous.ticket(row, [])
        assert old[:3] == tuple(new[:3]) and old[4] <= new[4] <= old[5]
        tag = ""
        if new[4] > old[4]:
            tag = "H" if row[4][3][0] != old[4] else "R"
            assert row[4][3 if tag == "H" else 1][0] > old[4]
        rows.append((old, tuple(new), tag, truth[old[0], old[2]]))
    return rows


def release(active, t):
    # Only already-observed stops are eligible. No future due date or label used here.
    options = [(branch != "H", first, sym) for sym, (_, _, first, branch, _, _) in active.items()
               if branch and first <= t]
    return min(options)[2] if options else None


def stream(rows, key):
    return [(new if key in ("P6", "P7", branch) else old, old[4], branch, label)
            for old, new, branch, label in rows]


def account(events, prices, lo, hi, switch=False, cost=a.COST, writeoff=False):
    cash = peak = 10000.
    dd = 0.
    active, fills, released = {}, [], []
    exposure = Counter()
    interrupted = blocked = 0
    queue = defaultdict(list)
    for order in events:
        queue[order[0][0]].append(order)
    for t in range(lo, hi+1):
        for sym, (qty, ticket, _, _, _, _) in list(active.items()):
            if ticket[4] != t:
                continue
            start, o, c, _ = prices[sym]
            if t == ticket[5]:
                interrupted += int(t < hi)
                price = 0. if writeoff and t < hi else c[t-start-1]
            else:
                price = o[t-start]
            cash += qty*price*(1-cost)
            del active[sym]
        initial = cash+sum(pos[0]*prices[s][1][t-prices[s][0]]*(1-cost) for s, pos in active.items())
        equity = initial
        for v, original, branch, label in queue.get(t, ()):
            sym = v[2]
            if sym in active:
                blocked += 1
                continue
            if len(active) == 10 or cash <= 1e-9:
                sell = release(active, t) if switch else None
                if sell is None:
                    blocked += 1
                    continue
                qty, old, first, tag, history, ix = active.pop(sell)
                offset, px, _, _ = prices[sell]
                price = px[t-offset]
                cash += qty*price*(1-cost)
                g, k = cap.grade(history, t, old[5], px[old[0]-offset], price)
                fills[ix] = (*old[:3], t, t, old[5], g, k)
                released.append((t, sell, sym, tag, t-first))
            if cash <= 1e-9:
                blocked += 1
                continue
            amount = min(.10*initial, cash)
            offset, px, _, _ = prices[sym]
            qty = amount/(px[t-offset]*(1+cost))
            cash -= amount
            equity -= amount*(1-(1-cost)/(1+cost))
            active[sym] = (qty, v, original, branch, label, len(fills))
            fills.append(v)
        peak = max(peak, equity)
        dd = max(dd, 1-equity/peak)
        assert cash >= 0 and len(active) <= 10 and np.isfinite(equity)
        for _, _, first, tag, _, _ in active.values():
            if first <= t:
                exposure[tag] += 1
    assert not active and blocked+len(fills) == len(events)
    return dict(net=cash/10000-1, dd=dd, interruptions=interrupted, blocked=blocked,
                released=len(released), extra_bars=exposure, **w.score(fills)), fills, released


def verdict(results):
    keep = results["full"]["arms"]["P7"]["portfolio"]["full"] >= results["full"]["arms"]["P6"]["portfolio"]["full"]
    economic = True
    for name in previous.LATE:
        z = results[name]
        ref, six, seven = (z["arms"][key]["portfolio"] for key in ("P0", "P6", "P7"))
        keep &= min(six["known"], seven["known"]) >= 100 and seven["full"] >= six["full"]
        keep &= seven["precision"] >= six["precision"] and seven["dd"] <= six["dd"]
        keep &= seven["net"] > six["net"] and seven["stress"] > six["stress"]
        economic &= seven["dd"] <= .25 and all(seven[k] > max(0., ref[k], z["btc"])
                                               for k in ("net", "stress", "gap_loss"))
    return dict(retain=bool(keep), economic=bool(keep and economic))


def run():
    OUT.mkdir(exist_ok=True)
    assert previous.read("checkpoint")["retained"] == "P6"
    assert a.digest(Path(previous.__file__)) == previous.read("code")[previous.__name__]
    prices = cap.market()
    assert len(prices) == 659
    results = {}
    for name in previous.WINDOWS:
        lo, hi = m.read("limits")["design_"+name]
        rows = records(name)
        reference = previous.read(name)
        out = {k: reference[k] for k in ("pairs", "trends", "btc", "start", "end")}
        arms = {}
        for key in MODES:
            events = stream(rows, key)
            tickets = [v[0] for v in events]
            q, fills, released = account(events, prices, lo, hi, key == "P7")
            for metric in ("stress", "gap_loss"):
                q[metric] = account(events, prices, lo, hi, key == "P7", 2*a.COST, metric == "gap_loss")[0]["net"]
            if key in ("P0", "P6"):
                target = (reference["arms"]["P0"] if key == "P0"
                          else previous.read("review")["P6"][name])
                m.parity(q, target["portfolio"], False)
                assert abs(q["gap_loss"]-target["portfolio"]["gap_loss"]) < 1e-7
                assert w.score(tickets) == target["signals"]
                assert [list(v) for v in fills] == previous.read("ledger_"+name+"_"+key)["fills"]
            if key == "P0":
                base = fills
                filled = {v[:3] for v in base}
                original = tickets
            matched = [v for v in tickets if v[:3] in filled]
            arms[key] = dict(portfolio=q, signals=w.score(tickets), fixed=w.score(matched) if key != "P7" else None,
                             added=r.compare(base, fills), paired=previous.paired(original, tickets))
            save("ledger_"+name+"_"+key, dict(fills=fills, released=released))
        out["arms"] = arms
        results[name] = out
        save(name, out)
        print(name, [(k, h["portfolio"]["full"], round(h["portfolio"]["net"], 4)) for k, h in arms.items()],
              flush=True)
    save("verdict", verdict(results))
    save("code", {v.__name__: a.digest(Path(v.__file__)) for v in (previous, cap, sys.modules[__name__])})


if __name__ == "__main__":
    run()
