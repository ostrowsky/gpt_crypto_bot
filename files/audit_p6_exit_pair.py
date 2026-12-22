"""Matched exits, offline only. See docs/specs/p6-exit-pair.md."""
import csv
import json
from pathlib import Path
import sys
import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_p6_adaptive_exits as prev
from audit_p6_attribution import t, ref, x, trail, FACTOR, avg

OUT = prev.OUT.parent/"p6_exit_pair"
RULES = ("GPT4", "GPT_B", "Claude4", "Claude_B", "Claude_parallel")


def alternate(p, i, low, high):
    c, atr = p["c"], p["atr"]
    buy, initial = p["o"][i], atr[i-1]
    peak = buy
    floor = keep = buy-4*initial
    parallel = buy-6*initial
    arm = buy*max(1.08, np.exp(4*p["sd"][i-1]))
    switched = False
    due = [len(c)]*3
    for j in range(i, len(c)-1):
        last = c[j]
        peak = max(peak, last)
        switched |= j >= i+2 and last > c[j-1] > c[j-2] and last >= buy+2*initial
        lock = buy+.85*(peak-buy) if peak >= arm else -np.inf
        floor = max(floor, peak-4*atr[j], lock)
        keep = max(keep, peak-(6 if switched else 4)*atr[j], lock)
        parallel = max(parallel, peak-6*atr[j], lock)
        a = low[j]
        zone = False
        if last > buy/FACTOR and 0 <= a < i and j-a >= 24:
            bottom, top = c[a], c[high[j]]
            g = np.log(top/bottom)
            zone = (g >= max(np.log(1.08), 4*p["sd"][a]) and bottom <= buy <= bottom*np.exp(g/3)
                    and last >= bottom+.8*(top-bottom))
        for k, level in enumerate((floor, keep, parallel if switched else floor)):
            if due[k] == len(c) and (zone or last < level):
                due[k] = j+1
        if max(due) < len(c):
            break
    return due


def market(bars):
    clock = [bars[s][:, 0].astype(int)//x.STEP for s in bars.files]
    first = min(a[0] for a in clock)
    n = max(a[-1] for a in clock)-first+1
    prices = np.full((n, len(clock)), np.nan)
    total, count = np.zeros(n), np.zeros(n)
    for k, (s, a) in enumerate(zip(bars.files, clock)):
        op = bars[s][:, 1]
        prices[a-first, k] = op
        valid = np.diff(a) == 1
        at = a[1:][valid]-first
        total[at] += np.clip((op[1:]/op[:-1]-1)[valid], -.9, 3)
        count[at] += 1
    level = np.cumprod(1+np.where(count >= 5, total/np.maximum(count, 1), 0))
    live = np.isfinite(prices)
    for j in range(1, n):
        prices[j, ~live[j]] = prices[j-1, ~live[j]]
    return first, prices, live, level


def benchmarks(m, start, end):
    first, prices, live, level = m
    a, b = start-first, end-first
    keep = live[a]
    return (prices[b, keep]/prices[a, keep]).mean()-1, level[b]/level[a]-1


def paths():
    OUT.mkdir(exist_ok=True)
    d = t.sample()
    bars = t.w.OUT/"bars.npz"
    assert x.a.digest(bars) == t.read("inputs")["bars"] and len(d["symbols"]) == 659
    with np.load(bars) as z:
        m = market(z)
    with np.load(ref.OUT/"D.npz") as z:
        meta = json.loads((ref.OUT/"transfer_inputs.json").read_bytes())
        assert x.a.digest(ref.OUT/"D.npz") == meta["hashes"]["D"]
        chosen = np.flatnonzero(z["plan"] >= 0)
        ids = np.r_[np.arange(len(d["sid"])), chosen]
        col = np.r_[np.zeros(len(d["sid"]), int), z["plan"][chosen]]
        qvk = np.r_[np.zeros(len(d["sid"]), bool), ref.choose(z, "QVK")[1][chosen]]
    raw = np.arange(len(ids)) < len(d["sid"])
    p6 = raw & (d["source"][ids] != 2)
    masks = dict(P6=p6, B=raw & ~p6, D=~raw, QVK=qvk)
    assert [v.sum() for v in masks.values()] == [24684, 54856, 42939, 618]
    sid, start, desc = d["sid"][ids], d["times"][ids, col], d["desc"][ids, col]
    shape = (len(ids), len(RULES))
    sale = np.full(shape, np.inf)
    net, held, reb = [np.full(shape, np.nan) for _ in range(3)]
    hit = np.zeros(shape, bool)
    seen = np.zeros(len(ids), int)
    jobs = {s: np.flatnonzero(sid == k) for k, s in enumerate(d["symbols"])}
    for k, (sym, p, warm) in enumerate(t.e.life.segments()):
        if k % 300 == 0:
            print(k, seen.sum(), flush=True)
        first, n = int(p["t"][0]), len(p["c"])
        js = jobs[sym]
        js = js[(start[js] > first+warm) & (start[js] < first+n)]
        if not len(js):
            continue
        c = p["c"]
        low = t.e.crest.origins(c, p["sd"], warm)
        high = low.copy()
        for j in range(warm+1, n):
            if low[j] != j:
                high[j] = j if c[j] > c[high[j-1]] else high[j-1]
        wide = dict(p, atr=p["atr"]*1.5)
        lookup, known = t.m.labels(p, warm, n)
        for row in js:
            seen[row] += 1
            i = start[row]-first
            if p6[row]:
                stop, longer = trail(p, i, 4), trail(p, i, 6)
            else:
                stop = int(desc[row, t.SALE])-first
                longer = t.simple(wide, low, i)
            buy = p["o"][i]
            assert buy == desc[row, t.PRICE]
            b = stop
            if longer > stop:
                for j in range(i+2, stop):
                    if c[j] > c[j-1] > c[j-2] and c[j] >= buy+2*p["atr"][i-1]:
                        b = longer
                        break
            times = np.array([stop, b, *alternate(p, i, low, high)])
            truth = t.cap.label(p, i, lookup, known, first)
            for due in set(times):
                if due >= n:
                    continue
                assert due > i
                take = times == due
                price = p["o"][due]
                sale[row, take] = first+due
                net[row, take] = price/buy*FACTOR-1
                held[row, take], reb[row, take] = benchmarks(m, start[row], first+due)
                hit[row, take] = t.cap.grade(truth, first+due, first+n, buy, price)[0] == 3
    assert (seen == 1).all()
    with np.load(prev.OUT/"tracks.npz") as prior:
        for a in ("sale", "net", "hit"):
            arr = dict(sale=sale, net=net, hit=hit)[a]
            np.testing.assert_allclose(np.vstack([arr[p6], arr[qvk]])[:, :2], prior[a][:, [0, 2]])
    np.savez(OUT/"paths.npz", **masks, ids=ids, start=start, watch=d["times"][ids, 0],
             sid=sid, desc=desc, sale=sale, net=net, hit=hit, held=held, reb=reb)
    print("finished", flush=True)


def export(name, rows):
    with (OUT/(name+".csv")).open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summary():
    with np.load(OUT/"paths.npz") as data:
        z = dict(data)
    desc, sale, net = z["desc"], z["sale"], z["net"]
    results = []
    for name in ("P6", "B", "D", "QVK"):
        for period, (lo, hi) in t.periods().items():
            mask = z[name] & (z["watch"] >= lo) & (z["start"] < hi)
            known = mask & (desc[:, t.RESET] >= 0) & (desc[:, t.RESET] <= hi)
            early = known & (desc[:, t.PEAK] > 0)
            keys = z["sid"]*1000000+desc[:, t.PEAK]
            month = ref.months(z["start"])
            month -= month[mask].min()
            weights = ref.resample(month[mask])
            for j, rule in enumerate(RULES):
                sold = mask & (sale[:, j] < hi)
                both = sold & (sale[:, 1] < hi)
                good = early & sold
                rise = desc[good, t.TOP]/desc[good, t.PRICE]-1
                ids = good & z["hit"][:, j]
                row = dict(stream=name, period=period, rule=rule, entries=mask.sum(),
                           known=known.sum(), early=early.sum(), sold=sold.sum(), pending=(mask & ~sold).sum(),
                           cycles=len(set(keys[ids])), captured=good.sum(), capture=avg(net[good, j]/rise),
                           pooled=net[good, j].sum()/rise.sum(), other=(sold & known & ~early).sum(),
                           bad=avg(net[sold & known & ~early, j]), paired=both.sum(),
                           paired_cycles=len(set(keys[ids & both])),
                           paired_base_cycles=len(set(keys[early & both & z["hit"][:, 1]])),
                           changed=(both & (sale[:, j] != sale[:, 1])).sum())
                for k, values in (("net", net), ("held", net-z["held"]), ("reb", net-z["reb"])):
                    y = values[both, j]-values[both, 1]
                    row[k] = avg(values[sold, j])
                    row[k+"_diff"] = avg(y)
                    row[k+"_lo"], row[k+"_hi"] = t.v.interval(t.v.draws(
                        np.ones(len(y)), month[both], y, weights))
                row["win"] = row["paired_cycles"] > row["paired_base_cycles"] and all(
                    row[k+"_diff"] > 0 for k in ("net", "held", "reb"))
                results.append(row)
    export("paired", results)


if __name__ == "__main__":
    paths()
    summary()
