"""Offline multi-day coverage replay. See docs/specs/swing-capture.md."""
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_swing_extension as ext
from audit_swing_extension import a, f, h, o, r

OUT = a.ROOT / ".runtime/swing_capture_20261216"
END = "2026-12-16T20:00"
ARMS = ["".join(v) for k in range(6) for v in combinations("SADBC", k)]
BUCKETS = {3: (2.5, 4, 2, .90), 5: (3, 6, 3, .90), 10: (4, 8, 4, .85), 20: (5, 10, 5, .80)}


def save(name, data):
    (OUT/(name+".json")).write_text(json.dumps(data, allow_nan=False), encoding="utf8")


def accumulate(p):
    c, high, low, volume = p["c"], p["high_bar"], p["low_bar"], p["volume"]
    spread = (high-low)/c
    down = volume*(c < p["o"])
    location = (2*c-high-low)/np.maximum(1e-12, high-low)
    total = f.prior(volume, 12, np.sum)
    share = f.prior(down, 12, np.sum)/np.maximum(total, 1e-12)
    previous = r.lag(f.prior(down, 30, np.sum)/np.maximum(f.prior(volume, 30, np.sum), 1e-12), 12)
    floor = f.prior(low, 6, np.min)
    flag = ((f.prior(spread, 12, np.mean) <= .8*r.lag(f.prior(spread, 30, np.mean), 12))
            & (share < .45) & (share < previous) & (f.prior(volume*location, 12, np.sum) > 0)
            & (floor > r.lag(floor, 6)) & (c > f.prior(c, 6, np.max)) & (c > p["o"])
            & (np.log(c/p["floor"]) <= 2*p["sd"]))
    flag[1:] = flag[1:] & ~flag[:-1]
    return flag


def targets(p, pool):
    follow, duration = np.full((2, len(pool)), np.nan)
    for j, (s, e, *_) in enumerate(pool):
        path = p["c"][e:e+120, s]
        buy = p["o"][e, s]
        if len(path) >= 30 and np.isfinite(path[:30]).all():
            follow[j] = path[29] > buy and path[[17, 23, 29]].mean() >= buy*np.exp(.5*p["sd"][e-1, s])
        if len(path) == 120 and np.isfinite(path).all():
            duration[j] = (3, 5, 10, 20)[np.searchsorted([18, 30, 60], 1+path.argmax())]
    return follow, duration


def pools(p, flags, lo, hi):
    original = h.frozen_pool(p, flags, lo, hi)
    specs = [(name, "patient") for name in ("smooth", "accumulation")]
    streams = r.simulate(p, flags, specs, lo, hi)
    return original + [(s, e, x, name, 1) for name, stop in specs for s, e, x in streams[name, stop]]


def matrices(p, pool):
    features = f.features(p, pool)
    sources = np.array([v[3] for v in pool])
    smooth = sources == "smooth"
    acc = sources == "accumulation"
    return features, np.column_stack([features, smooth, acc]), smooth, ~(smooth | acc)


def predict(models, arrays, use, results):
    multi, direct, cut, growth, level, length = models
    rows, extended, smooth, orig = arrays
    risk, utility, prob, bucket = results
    base = use & orig
    if multi is not None and base.any():
        risk[base] = multi.predict(rows[base], thread_count=3)
    if direct is not None and base.any():
        utility[base] = direct.predict(rows[base], thread_count=3)-cut
    if growth is not None and (use & smooth).any():
        prob[use & smooth] = h.predict(growth, rows[use & smooth])-level
    if length is not None and use.any():
        bucket[use] = length.predict(extended[use], thread_count=3).reshape(-1).astype(int)


def estimates(p, pool, end, models=None):
    from catboost import CatBoostClassifier, CatBoostRegressor

    opt = dict(iterations=80, depth=4, learning_rate=.06, random_seed=73, thread_count=3,
               verbose=False, allow_writing_files=False)
    arrays = matrices(p, pool)
    rows, extended, smooth, orig = arrays
    n = len(pool)
    results = np.full((n, 8), np.nan), np.full(n, np.inf), np.full(n, -np.inf), np.zeros(n, int)
    if models is not None:
        predict(models, arrays, np.ones(n, bool), results)
        return models, results
    base_pool = pool[:int(orig.sum())]
    entries = np.array([v[1] for v in pool])
    outcomes = o.outcomes(p, base_pool)
    follow, duration = targets(p, pool)
    fits = {}
    for year in range(2018, 2025):
        start = int(np.searchsorted(p["t"], a.ms(f"{year}-01-01")))
        stop = len(p["t"]) if year == 2024 else int(np.searchsorted(p["t"], a.ms(f"{year+1}-01-01")))
        assert start <= end
        valid = (entries[:len(base_pool)]+84 <= start) & np.isfinite(outcomes[:, 0])
        record = fits[year] = dict(risk=int(valid.sum()))
        multi = direct = cut = growth = level = length = None
        if valid.sum() >= 1000:
            multi = CatBoostRegressor(loss_function="MultiRMSE", **opt).fit(rows[orig][valid], outcomes[valid])
        m = int(np.searchsorted(entries[:len(base_pool)], start-180))
        if m >= 1000:
            y = o.utility(p, base_pool[:m], a.labels(p, 0, start), start)
            known = np.isfinite(y)
            if known.sum() >= 1000 and (y > 0).sum() >= 100:
                direct = CatBoostRegressor(**opt).fit(rows[:m][known], y[known])
                cut = float(np.quantile(direct.predict(rows[:m][known], thread_count=3), .75))
                record["cutoff"] = cut
        mask = smooth & (entries+30 <= start) & np.isfinite(follow)
        record.update(smooth=int(mask.sum()), positive=int(follow[mask].sum()))
        if mask.sum() >= 1000 and follow[mask].sum() >= 100:
            growth = CatBoostClassifier(**opt).fit(rows[mask], follow[mask])
            level = float(np.quantile(h.predict(growth, rows[mask]), .85))
            record["threshold"] = level
        mask = (entries+120 <= start) & np.isfinite(duration)
        record["duration"] = int(mask.sum())
        if mask.sum() >= 1000:
            length = CatBoostClassifier(loss_function="MultiClass", **opt).fit(extended[mask], duration[mask])
        models = multi, direct, cut, growth, level, length
        predict(models, arrays, (entries >= start) & (entries < stop), results)
        print(year, record, flush=True)
    assert all(m is not None for m in models)
    save("fits", fits)
    return models, results


def plan(p, s, e, original, bucket, end):
    price = best = p["o"][e, s]
    sd = p["sd"][e-1, s]
    mult, gain, level, retain = BUCKETS.get(bucket, BUCKETS[10])
    floor = price-min(mult, 4)*p["atr"][e-1, s]
    lock = price*max(1+gain/100, np.exp(level*sd))
    confirm = price*np.exp(.5*sd)
    second = None
    for i in range(e, end-1):
        close = p["c"][i, s]
        if not np.isfinite(close) or not np.isfinite(p["o"][i+1, s]):
            break
        if bucket:
            best = max(best, close)
            floor = max(floor, best-mult*p["atr"][i, s])
            if best >= lock:
                floor = max(floor, price+retain*(best-price))
            if close < floor:
                return i+1, second
        elif i+1 == original:
            return original, second
        if (second is None and i < e+12 and close >= confirm and close > p["o"][i, s]
                and close > p["c"][i-3:i, s].max()):
            second = i+1
        if not bucket and (second is not None or i >= e+11):
            return original, second
    return None, second


def select(rows):
    good = [v for v in rows if v["net"] > 0 and v["drawdown"] <= .25 and v["precision"] is not None]
    return max(good, key=lambda v: (v["full"], v["precision"], v["net"], -v["drawdown"]), default=None)


def load():
    p = a.load(with_activity=True, tail=OUT/"binance_tail", end=END)
    old = f.read("inputs")
    for s in p["syms"]:
        assert p["sources"][s]["archive"] == old["sources"][s]["archive"]
        filename = s+".json"
        prior = json.loads((r.OUT/"binance_tail"/filename).read_bytes())
        assert json.loads((OUT/"binance_tail"/filename).read_bytes())[:len(prior)] == prior
    cohort = {p["syms"].index(s) for s in old["cohort"]}
    i, j = np.searchsorted(p["t"], [a.ms("2024-01-01"), a.ms("2026-01-01")]).tolist()
    assert len(cohort) == 81 and np.isfinite(p["c"][i:, sorted(cohort)]).all()
    windows = (("discovery", 0, i), ("validation", i, j), ("test", j, len(p["t"])),
               ("continuous", i, len(p["t"])))
    return p, cohort, windows


def prepare():
    p, cohort, windows = load()
    flags = r.detectors(p)
    flags.update(smooth=ext.smooth(p), accumulation=accumulate(p))
    models = None
    for name, lo, hi in windows:
        pool = pools(p, flags, lo, hi)
        models, outputs = estimates(p, pool, hi, models)
        save("pool_"+name, pool)
        np.savez(OUT/(name+".npz"), risk=outputs[0], utility=outputs[1], prob=outputs[2], bucket=outputs[3])
        print(name, len(pool), flush=True)
    save("inputs", dict(sources=p["sources"], names=sorted(cohort), cutoff=END,
                        candles=int(np.isfinite(p["c"]).sum())))


def account(p, orders, spans, cost, staged, scale, fixed=False, weights=None):
    active, events, debits, curve = {}, [], [], []
    cache = {} if weights is None else weights
    cash = peak = 10000.
    dd = exposure = 0.
    busy = missed = 0
    for left, right, cohort in spans:
        free = {}
        for i in range(left, right+1):
            px = p["o"][i] if i < right else p["c"][i-1]
            for s, (qty, x, due, amount, idx) in list(active.items()):
                if i == right or x == i:
                    cash += qty*px[s]*(1-cost)
                    del active[s]
            for s, (qty, x, due, amount, idx) in active.items():
                if due == i and cash > 1e-9:
                    add = min(cash, amount)
                    cash -= add
                    active[s] = qty+add/(1+cost)/px[s], x, None, 0., idx
                    events[idx][3] = i
                    events[idx][5] = add
            equity = cash+sum(v[0]*px[s]*(1-cost) for s, v in active.items())
            initial = equity
            for s, x, q, margin, source in orders.get(i, ()) if i < right and scale else ():
                if s not in cohort:
                    continue
                if s in active or i < free.get(s, 0):
                    busy += 1
                    continue
                if len(active) >= 10 or cash <= 1e-9:
                    missed += 1
                    continue
                if fixed:
                    weight = .1
                else:
                    key = i, s, tuple(active), margin
                    if key not in cache:
                        cache[key] = ext.weight(p, i, s, active, margin)
                    weight = cache[key]
                budget = initial*weight*scale
                paid = min(cash, budget*(.35 if staged else 1.))
                qty = paid/(px[s]*(1+cost))
                cash -= paid
                equity += qty*px[s]*(1-cost)-paid
                x = x if x is not None and x < right else None
                active[s] = qty, x, q if staged else None, .65*budget, len(events)
                events.append([s, i, x, None, paid, 0., source])
                debits.append(budget)
                free[s] = i+6
            assert len(active) <= 10 and cash >= 0 and np.isfinite(equity)
            peak = max(peak, equity)
            dd = max(dd, 1-equity/peak)
            curve.append(equity)
            exposure += 1-cash/equity
        assert not active
    return dict(tickets=events, budgets=debits, curve=curve, net=cash/10000-1, final=cash,
                drawdown=dd, exposure=exposure/len(curve), missed=missed, busy=busy)


def score(p, tickets, truth):
    known, lookup, legs = truth
    early, timed, complete = {}, set(), {}
    resolved = added = 0
    for s, e, x, q, first, second, _ in tickets:
        added += int(q is not None)
        if x is None or not known[e, s]:
            continue
        resolved += 1
        idx = lookup.get((s, e))
        if idx is None:
            continue
        leg = legs[idx]
        b, k, _ = leg
        low, high = p["c"][b, s], p["c"][k, s]
        price, sell = p["o"][e, s], p["o"][x, s]
        if not a.hit(leg, low, high, e, x, price, sell)[0]:
            continue
        units, ratio = first/price, 1.
        if q is not None:
            extra = second/p["o"][q, s]
            if not a.hit(leg, low, high, q, x, p["o"][q, s], sell)[0]:
                ratio = units/(units+extra)
            units += extra
        avg = (first+second)/units
        ok, near, full = a.hit(leg, low, high, e, x, avg, sell)
        if not ok or ratio < .5:
            continue
        early.setdefault(idx, x-k-1)
        if near:
            timed.add(idx)
        if full:
            complete.setdefault(idx, (ratio, q is None))
    return dict(signals=len(tickets), known=resolved, unknown=len(tickets)-resolved,
                early=len(early), timed=len(timed), full=len(complete), added=added,
                first_only=sum(int(z[1]) for z in complete.values()),
                early_share=a.ratio(sum(z[0] for z in complete.values()), len(complete)),
                too_soon=sum(t < -6 for t in early.values()), too_late=sum(t > 6 for t in early.values()),
                precision=a.ratio(len(complete), resolved))


def read(key):
    return json.loads((OUT/(key+".json")).read_bytes())


def candidates(p, pool, result, eligible, end):
    orig = sum(v[3] not in ("smooth", "accumulation") for v in pool)
    gate, state = o.gate(p, pool[:orig])
    risk = result["risk"][:orig]
    margin = ext.risk_margin(risk, state, True)
    fixed = ext.risk_margin(risk, state, False)
    scores, prob, bucket = result["utility"], result["prob"], result["bucket"]
    rows = []
    paths = {}
    for j, (s, e, x, source, votes) in enumerate(pool):
        if not eligible[e, s]:
            continue
        if j < orig:
            if not gate[j] or scores[j] < -.005 or (margin[j] < 0 and fixed[j] < 0):
                continue
            rank = 0, -scores[j]
            gap = scores[j]
            parts = margin[j], fixed[j]
            source = "aw"
        else:
            rank = (1 if source == "smooth" else 2), -p["r2"][e-1, s]
            gap = prob[j] if source == "smooth" else 0.
            parts = 0., 0.
        paths[j] = [plan(p, s, e, x, b, end) for b in (0, int(bucket[j]))]
        rows.append((j, s, e, source, rank, gap, parts))
    return rows, paths


def schedule(rows, paths, arm, offset):
    orders = defaultdict(list)
    fixed = arm == "RFO"
    for j, s, e, source, rank, gap, margins in rows:
        if source == "smooth":
            if arm != "raw" and ("S" not in arm or gap < 0):
                continue
        elif source == "accumulation":
            if "A" not in arm:
                continue
        elif gap < offset or margins[fixed] < 0:
            continue
        x, q = paths[j][int("D" in arm)]
        orders[e].append((rank, -margins[fixed], s, x, q, source))
    for e, items in orders.items():
        used, out = set(), []
        for rank, neg, s, x, q, source in sorted(items, key=lambda t: (t[0], t[1], t[2] if t[0][0] else 0)):
            if s not in used:
                out.append((s, x, q, -neg, source))
                used.add(s)
        orders[e] = out
    return orders


def ledger(p, tickets, budgets):
    return [dict(symbol=p["syms"][s], entry=a.iso(p["t"][e]), buy=p["o"][e, s], paid=paid,
                 add=a.iso(p["t"][q]) if q else None, add_price=p["o"][q, s] if q else None,
                 second=second, budget=budget, source=source,
                 exit=a.iso(p["t"][x]) if x else None, sell=p["o"][x, s] if x else None)
            for (s, e, x, q, paid, second, source), budget in zip(tickets, budgets)]


def run(p, cohort, name, lo, hi, selected):
    print(name, flush=True)
    spans = f.blocks(p, lo, hi, cohort)
    eligible, count = f.universe(p, spans)
    truth = a.labels(p, lo, hi)
    pool = read("pool_"+name)
    with np.load(OUT/(name+".npz"), allow_pickle=False) as arrays:
        rows, paths = candidates(p, pool, arrays, eligible, hi)
        follow, duration = targets(p, pool)
        mask = np.array([v[3] == "smooth" and eligible[v[1], v[0]] and v[1]+30 <= hi for v in pool])
        smooth = o.rates(follow, mask & np.isfinite(follow), arrays["prob"] >= 0)
        valid = np.array([eligible[v[1], v[0]] and v[1]+120 <= hi for v in pool])
        valid &= np.isfinite(duration) & (arrays["bucket"] != 0)
        actual, forecast = duration[valid], arrays["bucket"][valid]
        timing = dict(n=len(actual), correct=int((actual == forecast).sum()),
                      majority=max(int((actual == k).sum()) for k in BUCKETS))
    btc = p["syms"].index("BTCUSDT")
    benchmark = []
    for fee in (a.COST, 2*a.COST):
        gain = 1.
        for left, right, _ in spans:
            gain *= p["c"][right-1, btc]/p["o"][left, btc]*(1-fee)/(1+fee)
        benchmark.append(gain-1)
    info = dict(eligible_trends=count, trends=len(truth[2]), btc=benchmark[0],
                btc_stress=benchmark[1], smooth=smooth, duration=timing)
    weights, chart, results, trials = {}, {}, {}, {}
    for arm in ["RFO", "raw"] + [v for v in ARMS if "C" not in v]:
        key = arm or "base"
        staged = "B" in arm
        fixed = arm == "RFO"
        schedules = {offset: schedule(rows, paths, arm, offset) for offset in (0., -.005)}
        grid = []
        options = [(key, 0., 1.)]
        if arm not in ("RFO", "raw"):
            if not lo:
                for offset, orders in schedules.items():
                    for scale in (1., .60, .35):
                        acc = account(p, orders, spans, a.COST, staged, scale, weights=weights)
                        s = score(p, acc["tickets"], truth)
                        grid.append(dict(offset=offset, scale=scale, full=s["full"], precision=s["precision"],
                                         drawdown=acc["drawdown"], net=acc["net"]))
                trials[key] = grid
                selection = select(grid)
                selected[key] = (selection["offset"], selection["scale"]) if selection else (0., 0.)
            options.append((arm+"C", *selected[key]))
        for variant, offset, scale in options:
            orders = schedules[offset]
            row = account(p, orders, spans, a.COST, staged, scale, fixed, weights)
            row["stress"] = account(p, orders, spans, 2*a.COST, staged, scale, fixed, weights)["net"]
            curve, tickets, budgets = row.pop("curve"), row.pop("tickets"), row.pop("budgets")
            row.update(score=score(p, tickets, truth), scale=scale, offset=offset,
                       by_source={k: score(p, [v for v in tickets if v[-1] == k], truth)
                                  for k in ("aw", "smooth", "accumulation")})
            if variant in ("base", "RFO") and name in ("discovery", "validation"):
                old = json.loads((ext.OUT/(name+".json")).read_bytes())["arms"]["AW" if variant == "base" else "base"]
                for k in ("net", "stress", "drawdown"):
                    assert abs(row[k]-old[k]) < 1e-8, (name, variant, k, row[k], old[k])
                for k in ("signals", "known", "early", "timed", "full"):
                    assert row["score"][k] == old["score"][k], (variant, k)
            if name == "continuous":
                chart[variant] = np.round(curve[:-1:6]+[curve[-1]], 2).tolist()
                trades = ledger(p, tickets, budgets)
                row["trx"] = [t for t in trades if t["symbol"] == "TRXUSDT" and t["entry"] >= "2026-12-06"]
                save("ledger_"+variant, trades)
            results[variant] = row
            if len(variant) == 1 or variant in ("base", "RFO", "raw", "SADBC"):
                print(variant, len(tickets), row["score"]["full"], round(row["net"], 4), flush=True)
    if not lo:
        save("grid", trials)
        save("selected", selected)
    if chart:
        chart["btc"] = np.round(np.r_[p["o"][lo:hi:6, btc], p["c"][hi-1, btc]] *
                                10000/p["o"][lo, btc]*(1-a.COST)/(1+a.COST), 2).tolist()
        save("chart", chart)
    assert len(results) == 34
    save(name, dict(info=info, arms=results))
    return results, info


def decision(data, key):
    if key in ("base", "RFO", "raw"):
        return "control"
    checks = []
    for name in ("validation", "test"):
        rows, info = data[name]
        row, ref = rows[key], rows["base"]
        if row["score"]["known"] < 100:
            return "unknown"
        checks.extend(row["score"][k] > ref["score"][k] for k in ("full", "precision"))
        checks.extend(row[k] > max(0, ref[k], info[b]) for k, b in (("net", "btc"), ("stress", "btc_stress")))
        checks.append(row["drawdown"] <= .25)
    return "shortlist" if all(checks) else "reject"


def replay():
    p, cohort, windows = load()
    assert p["sources"] == read("inputs")["sources"]
    selected, data = {}, {}
    for name, lo, hi in windows:
        data[name] = run(p, cohort, name, lo, hi, selected)
    save("verdict", {key: dict(status=decision(data, key),
                               mixed_net=(1+data["discovery"][0][key]["net"]) *
                                         (1+data["continuous"][0][key]["net"])-1)
                     for key in data["continuous"][0]})
    save("code", {v.__name__: a.digest(Path(v.__file__)) for v in (a, r, f, h, o, ext, sys.modules[__name__])})


if __name__ == "__main__":
    prepare()
    replay()
