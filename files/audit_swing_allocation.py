"""Offline factorial replay. See docs/specs/swing-allocation.md."""
from collections import Counter, defaultdict
from pathlib import Path
from math import isfinite
import csv
import json
import sys

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_swing_adaptive as prev
from audit_swing_adaptive import a, cap, life, m, p6, r, s, u, w

OUT = a.ROOT / ".runtime/swing_allocation_20261217"
CASH_KEYS = [k for k in r.KEYS if "E" not in k]
CASE = (124762, "TRXUSDT")


def save(name, obj):
    (OUT/(name+".json")).write_text(json.dumps(obj, default=np.generic.item, allow_nan=False), encoding="utf8")


def read(name):
    return s.read(name, OUT)


def check():
    OUT.mkdir(exist_ok=True)
    for mod in (prev, a, cap, life, m, p6, r, s, u, w):
        assert a.digest(Path(mod.__file__)) == prev.read("code")[mod.__name__]
    info = s.read("inputs")
    assert a.digest(w.OUT/"bars.npz") == info["bars"] and a.digest(s.OUT/"volume.npz") == info["volume"]
    assert len(life.read("coverage")) == 659 and prev.read("verdict")["retained"] == "P6"
    with np.load(prev.OUT/"samples.npz", allow_pickle=False) as archive:
        samples = archive["starts"]
    assert np.all(samples[:, 0] > samples[:, -1]) and len(samples) == 24244
    models, evidence = r.fit_samples(samples[:, :-1], 0, 300)
    for year, row in evidence.items():
        assert row["last"] <= row["cutoff"]
        np.testing.assert_allclose(row["coefficients"], prev.read("fit")["E"][str(year)]["coefficients"])
    save("training", evidence)
    return models


def correction(first, closes, threshold, trailing):
    if not first:
        return "other"
    if np.max(closes) >= threshold:
        return "armed"
    if closes[-1] <= np.mean(trailing):
        return "weak"
    return "intact"


def ticket(row, prices, partial):
    t, rank, sym, x, end, arm, score, truth = row
    origin, o, _, _ = prices[sym]
    buy = o[t-origin]
    sale = o[x-origin] if x < end else None
    grade, peak = cap.grade(truth, x, end, buy, sale)
    terminal = grade
    split = arm if partial and arm < x else 0
    if split and grade == 3:
        avg = (o[split-origin]+sale)/2
        grade = cap.grade(truth, x, end, buy, avg)[0]
    both = grade == 3 and (not split or abs(split-peak-1) <= 6)
    return (t, rank, sym, arm, x, end, grade, peak, split, terminal, both, score)


def prepare(name, models, prices):
    truth = {(t+3, sym): tail[0][3] for t, _, sym, _, _, _, *tail in cap.read("inputs_"+name) if tail}
    source = prev.read("inputs_"+name)
    assert len(source) == len(truth) and (name != "full" or len(source) == 24684)
    rows = defaultdict(list)
    groups = defaultdict(Counter)
    for t, rank, sym, end, first, features, _, paths in source:
        start, o, c, _ = prices[sym]
        threshold = o[t-start]*max(1.08, np.exp(4*features[0]))
        base, extra, _, trail = [v[0] for v in paths]
        status = correction(first, c[t-start:base-start], threshold, c[base-start-6:base-start])
        old = min(extra if first else base, trail)
        new = min(extra if status == "intact" else base, trail)
        score = life.forecast(models, t, features)[0]
        for key, x in (("P6", base), ("AD", old), ("D", new)):
            # Only a previously closed bar can activate a split or a maturity slot.
            hit = np.flatnonzero(c[t-start:x-start] >= threshold)
            arm = t+int(hit[0])+1 if len(hit) else x
            item = t, rank, sym, x, end, arm, score, truth[t, sym]
            v = ticket(item, prices, False)
            rows[key].append(v)
            if key != "AD":
                rows[key+"C"].append(ticket(item, prices, True))
            if key == "P6":
                assert list(v[6:8]) == paths[0][1:]
            groups[status][key] += int(v[6] == 3)
        groups[status]["count"] += 1
    for key in ("P6", "AD"):
        assert w.score(rows[key]) == prev.read(name)["arms"][key]["signals"]
    save("corrections_"+name, groups)
    for key, batch in rows.items():
        save("signals_"+name+"_"+key, batch)
    return rows


def build():
    models = check()
    prices = cap.market()
    assert len(prices) == 659
    for name in p6.WINDOWS:
        batches = prepare(name, models, prices)
        print(name, {k: w.score(v)["full"] for k, v in batches.items()}, flush=True)

def plan(rows, prices, lo, hi, rank=False, seed=None):
    orders, limits = prev.schedule(rows, prices, lo, hi)
    rng = np.random.default_rng(seed) if seed is not None else None
    for batch in orders:
        if len(batch) > 1:
            if rng is not None:
                rng.shuffle(batch)
            elif rank:
                batch.sort(key=lambda b: (-b[0][11], b[0][1], b[0][2]))
    return orders, limits


def capacity(limit, eligible, mature):
    return min(40, limit+max(0, eligible-1)+mature)


def book(prepared, lo, flexible, cost, writeoff=False):
    orders, limits = prepared
    n = len(orders)
    marked = np.zeros(n)
    due, change, mature_change, closing = ([0.]*n for _ in range(4))
    until, fills, reasons = {}, [], Counter()
    cash = peak = 10000.
    total = max_names = used = names = mature = 0
    max_units = dd = fees = 0.
    gaps = splits = clipped = 0
    case = None
    for j, batch in enumerate(orders):
        # Each due bucket contains only events on that open. No future
        # price or grade enters the decision to allocate a slot.
        cash += due[j]
        names -= closing[j]
        used += change[j]
        mature += mature_change[j]
        if batch:
            limit = limits[j]
            if flexible:
                arrivals = {v[2] for v, *_ in batch if until.get(v[2], -1) <= j}
                limit = capacity(limit, len(arrivals), mature)
            target = .025*(cash+marked[j])
            if flexible:
                target = min(target, cash/max(1, limit-used))
            for v, path, sale, gap in batch:
                sym = v[2]
                why = ("duplicate" if until.get(sym, -1) > j else "slots" if used+1 > limit
                       else "cash" if cash <= 1e-9 else "buy")
                if (v[0], sym) == CASE:
                    case = dict(reason=why, units=used, limit=limit, cash=cash)
                if why != "buy":
                    reasons[why] += 1
                    continue
                paid = min(cash, target)
                clipped += int(paid < target-1e-9)
                qty = paid/(path[0]*(1+cost))
                cash -= paid
                end = until[sym] = v[4]-lo
                if v[3] < v[4]:
                    mature_change[v[3]-lo] += 1
                    mature_change[end] -= 1
                fees += qty*path[0]*cost
                if v[8]:
                    k = v[8]-lo
                    assert j < k < end
                    marked[j:k] += path[:k-j]*qty*(1-cost)
                    qty *= .5
                    due[k] += path[k-j]*qty*(1-cost)
                    fees += path[k-j]*qty*cost
                    change[k] -= .5
                    change[end] -= .5
                    marked[k:end] += path[k-j:]*qty*(1-cost)
                    splits += 1
                else:
                    change[end] -= 1
                    marked[j:end] += path*qty*(1-cost)
                value = 0. if gap and writeoff else qty*sale
                due[end] += value*(1-cost)
                fees += value*cost
                gaps += int(gap)
                closing[end] += 1
                names += 1
                used += 1
                fills.append(v)
        equity = cash+marked[j]
        peak = max(peak, equity)
        dd = max(dd, 1-equity/peak)
        max_names = max(max_names, names)
        max_units = max(max_units, used)
        total += used
        assert isfinite(equity) and cash >= 0 and 0 <= mature <= names and 0 <= used <= 40
    assert not names and not used and not mature
    return dict(net=cash/10000-1, dd=dd, interrupted=gaps, fees=fees, clipped=clipped, splits=splits,
                max_names=max_names, max_units=max_units, mean_units=total/(n-1), blocked=reasons, trx=case), fills


def measure(rows):
    return dict(**w.score(rows), terminal=len({(v[2], v[7]) for v in rows if v[9] == 3}),
                both=len({(v[2], v[7]) for v in rows if v[10]}))


def expose(fills, all_rows, shadow):
    visible = all_rows if shadow else fills
    extra = r.compare(fills, visible)
    return dict(**measure(visible), extra=extra["new_full"], extra_early=extra["new_early"])


def control(rows, prices, lo, hi):
    results = []
    for seed in range(20):
        q, fills = book(plan(rows, prices, lo, hi, seed=seed), lo, False, a.COST)
        results.append(dict(net=q["net"], **w.score(fills)))
    return dict(draws=results, **{k: float(np.median([q[k] for q in results]))
                                  for k in ("net", "full", "precision")})


def period(name, prices):
    lo, hi = m.read("limits")["design_"+name]
    old = prev.read(name)
    arms = {}
    reference = prev.read("ledger_"+name+"_P6")["reserve"]
    baseline = old["arms"]["P6"]["modes"]["reserve"]
    streams = {k: read("signals_"+name+"_"+k) for k in ("P6", "D", "P6C", "DC")}
    for key in CASH_KEYS:
        tag = key or "P6"
        rows = streams[("D" if "D" in key else "P6")+("C" if "C" in key else "")]
        prepared = plan(rows, prices, lo, hi, rank="A" in key)
        q, fills = book(prepared, lo, "B" in key, a.COST)
        q.update(measure(fills))
        assert len(fills)+sum(q["blocked"].values()) == len(rows)
        q["stress"] = book(prepared, lo, "B" in key, 2*a.COST)[0]["net"]
        q["gap_loss"] = (book(prepared, lo, "B" in key, 2*a.COST, True)[0]["net"]
                         if q["interrupted"] else q["stress"])
        if not key:
            m.parity(q, baseline, False)
            assert abs(q["gap_loss"]-baseline["gap_loss"]) < 1e-7
            assert [v[:3]+v[4:8] for v in fills] == [v[:3]+v[4:8] for v in reference]
            base = fills
        by_buy = {(v[0], v[2]): v for v in rows}
        q["change"] = prev.attribute([v[:8] for v in base], [v[:8] for v in fills], by_buy)
        q["symbols"] = len({v[2] for v in fills})
        for shadow in (False, True):
            arms[key+"E" if shadow else tag] = dict(portfolio=q, alerts=expose(fills, rows, shadow))
        save("ledger_"+name+"_"+tag, fills)
        print(name, tag, q["full"], round(q["net"], 4), flush=True)
    assert len(arms) == 32
    save(name, dict(arms=arms, **{k: old[k] for k in ("trends", "pairs", "btc", "start", "end")}))
    save("random_"+name, control(streams["P6"], prices, lo, hi))


def replay(windows=p6.WINDOWS):
    prices = cap.market()
    for name in windows:
        period(name, prices)

def earlier(closes, first, sale):
    """Determine state at first decline after last peak using closes before sale."""
    peak = max(closes[first:sale])
    last = sale-1-int(np.argmax(closes[first:sale][::-1]))
    j = last+1
    if j >= sale:
        return False
    return bool(closes[j] > np.mean(closes[j-5:j+1]))


def diagnostic(name, prices):
    lo, hi = m.read("limits")["design_"+name]
    candidates, table = [], defaultdict(Counter)
    rows = read("signals_"+name+"_D")
    previous = prev.read("inputs_"+name)
    assert len(previous) == len(rows)
    for v, row in zip(rows, previous):
        t, rank, sym, end, first, f, _, paths = row
        assert v[:3] == row[:3]
        start, o, c, _ = prices[sym]
        x = paths[0][0]
        if first and np.max(c[t-start:x-start]) < o[t-start]*max(1.08, np.exp(4*f[0])):
            intact = earlier(c, t-start, x-start)
            counts = table["above" if intact else "below"]
            counts["n"] += 1
            counts["original"] += int(v[6] == 3)
            if x+18 <= end:
                counts["known"] += 1
                counts["recovered"] += int(np.max(c[x-start:x-start+18]) >= np.max(c[t-start:x-start]))
            if intact:
                due, grade, peak = min((paths[1], paths[3]), key=lambda p: p[0])
                # No split or adaptive winner slots in the diagnostic.
                v = (t, rank, sym, due, due, end, grade, peak, 0, grade, grade == 3, v[11])
            counts["revised"] += int(v[6] == 3)
        candidates.append(v)
    prepared = plan(candidates, prices, lo, hi)
    q, fills = book(prepared, lo, False, a.COST)
    q.update(measure(fills))
    for key in ("stress", "gap_loss"):
        q[key] = book(prepared, lo, False, 2*a.COST, key == "gap_loss")[0]["net"]
    return dict(groups=table, portfolio=q, alerts=measure(candidates),
                change=r.compare(rows, candidates), vs_d=r.compare(read("ledger_"+name+"_D"), fills))

def deferred(name, prices):
    lo, hi = m.read("limits")["design_"+name]
    truth = {(t+3, sym): tail[0][3] for t, _, sym, _, _, _, *tail in cap.read("inputs_"+name) if tail}
    rows = []
    previous = prev.read("inputs_"+name)
    original = read("signals_"+name+"_P6")
    assert len(previous) == len(original)
    for v, row in zip(original, previous):
        t, rank, sym, arm, x, end = v[:6]
        assert v[:3] == row[:3]
        # Both triggers are known at the current open. The first one
        # executes, with priority for P6 when they coincide.
        trail = min(x, row[-1][3][0])
        assert arm <= trail
        split = ticket((t, rank, sym, x, end, trail, v[11], truth[t, sym]), prices, True)
        rows.append((*split[:3], arm, *split[4:]))
    prepared = plan(rows, prices, lo, hi)
    q, fills = book(prepared, lo, False, a.COST)
    q.update(measure(fills))
    for key in ("stress", "gap_loss"):
        q[key] = book(prepared, lo, False, 2*a.COST, key == "gap_loss")[0]["net"]
    save("ledger_"+name+"_deferred", fills)
    return dict(portfolio=q, alerts=measure(rows), vs_p6=r.compare(read("ledger_"+name+"_P6"), fills))


def screen(data, key, parent, random):
    def get(name, rule):
        return data[name]["arms"][rule]["portfolio"]
    timing = get("full", key)["full"] > get("full", parent)["full"]
    economics = True
    for name in p6.LATE:
        q = get(name, key)
        timing &= prev.better(q, get(name, parent))
        if "A" in key:
            timing &= q["precision"] > random[name]["precision"]
        economics &= q["dd"] <= .25 and all(q[k] > max(0., data[name]["btc"], get(name, "P6")[k])
                                            for k in ("net", "stress", "gap_loss"))
    return dict(timing=timing, economic=timing and economics)


def sequential(data, random):
    parent, steps = "P6", []
    for step in "ABCD":
        key = ("" if parent == "P6" else parent)+step
        result = screen(data, key, parent, random)
        steps.append(dict(parent=parent, child=key, **result))
        if result["timing"]:
            parent = key
    return parent, steps


def export(data):
    matrix = []
    for name, z in data.items():
        for key, row in z["arms"].items():
            q = row["portfolio"]
            if "E" in key:
                assert q == z["arms"][key[:-1] or "P6"]["portfolio"]
            base = {k: v for k, v in q.items() if not isinstance(v, dict) and k != "trx"}
            matrix.append(dict(window=name, rule=key, trends=z["trends"], btc=z["btc"], **base,
                               **{"alert_"+k: v for k, v in row["alerts"].items()},
                               **{"blocked_"+k: q["blocked"].get(k, 0) for k in ("cash", "duplicate", "slots")},
                               **{k: q["change"][k] for k in ("exit_delta", "composition_delta")},
                               trx=(q["trx"] or {}).get("reason", "")))
    assert len(matrix) == 160
    with (OUT/"matrix.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, list(matrix[0]))
        writer.writeheader()
        writer.writerows(matrix)
    coverage = life.read("coverage")
    assert len(coverage) == 659
    columns = {"all": read("signals_full_P6")}
    columns.update({k or "P6": read("ledger_full_"+(k or "P6")) for k in CASH_KEYS})
    with (OUT/"pairs.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["symbol", "start", "end_exclusive", *columns])
        counts = [Counter(v[2] for v in rows) for rows in columns.values()]
        for sym, segments in sorted(coverage.items()):
            writer.writerow([sym, a.iso(segments[0][0]*a.STEP), a.iso(segments[-1][1]*a.STEP),
                             *(col[sym] for col in counts)])


def summarize():
    data = {name: read(name) for name in p6.WINDOWS}
    random = {name: read("random_"+name) for name in data}
    parent, steps = sequential(data, random)
    screens = {key: screen(data, key, "P6", random) for key in CASH_KEYS if key}
    export(data)
    prices = cap.market()
    early = {name: diagnostic(name, prices) for name in data}
    later = {name: deferred(name, prices) for name in data}
    save("verdict", dict(retained=parent, steps=steps, screens=screens, earlier=early, deferred=later))
    save("code", {v.__name__: a.digest(Path(v.__file__)) for v in
                  (a, r, s, w, m, u, life, cap, p6, prev, sys.modules[__name__])})
    print(steps, flush=True)


if __name__ == "__main__":
    build()
    replay()
    summarize()
