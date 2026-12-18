"""Offline continuation study on uncapped P6 and recovery signals."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_p6_entry as e
from audit_p6_entry import a, cap, life, m, r, s, w

OUT = a.ROOT / ".runtime/p6_continuation_20261218"
KEYS = [k.translate(str.maketrans("ABCDE", "VPRST")) for k in r.KEYS]
GROUPS = ("P6", "B", "union")
TIERS = ("priority", "broad")
LATE = ("validation", "test")


def save(name, obj):
    (OUT/(name+".json")).write_text(json.dumps(obj, allow_nan=False, default=np.generic.item), encoding="utf8")


def read(name):
    return s.read(name, OUT)


def pressure(p, i):
    sl = slice(i-18, i)
    c, o, h, l, v = [p[k][sl] for k in ("c", "o", "h", "l", "v")]
    green = c > o
    flow = np.sign(c-o)*v
    loc = ((2*c-l-h)/np.maximum(h-l, 1e-15))*v
    total = v.reshape(3, 6).sum(1)
    daily = flow.reshape(3, 6).sum(1)/np.maximum(total, 1e-15)
    volume = (green*v).reshape(3, 6).sum(1)
    red = total-volume
    return [*daily, daily.min(), daily[-1]-daily[0], loc.sum()/max(v.sum(), 1e-15),
            np.log((1+volume[-1])/(1+volume[0])), np.log((1+red[-1])/(1+red[0]))]


def pullback(c, v, sd):
    # Only the observed part of the first correction is available.
    dips = np.flatnonzero(np.diff(c) < 0)
    if not len(dips) or dips[0] == 0:
        return [0.]*7
    k = int(dips[0])
    bounce = np.flatnonzero(c[k+1:] >= c[k])
    end = k+1+int(bounce[0]) if len(bounce) else len(c)-1
    low = k+1+int(np.argmin(c[k+1:end+1]))
    depth = np.log(c[k]/c[low])/sd
    recovery = np.log(c[end]/c[low])/sd
    return [1., float(bool(len(bounce))), depth, end-k, recovery/max(depth, 1e-10),
            recovery/max(1, end-low), np.log((1+v[k+1:low+1].mean())/(1+v[1:k+1].mean()))]


def relative(c, btc, sd):
    if len(btc) != 19 or not np.isfinite(btc).all():
        return [1.]+[0.]*6
    own, market = [np.log(x[-1]/x[[-7, -19]]) for x in (c, btc)]
    daily = np.diff(np.log(c[::6]))
    bench = np.diff(np.log(btc[::6]))
    return [0., *((own-market)/sd), *(market/.03), (daily*(bench <= 0)).sum()/sd,
            ((daily > 0) & (bench <= 0)).mean()]


def squeeze(c, sd):
    log = np.log(c)
    ret = np.diff(log)
    recent, old = ret[-15:-3], ret[:-15]
    compact = np.ptp(log[-16:-3])
    release = (log[-1]-log[-16:-3].max())/sd
    ratio = recent.std()/max(old.std(), 1e-9)
    return [ratio, compact/sd, compact/max(np.ptp(log[:-15]), 1e-9),
            release, ret[-3:].sum()/sd, release*max(0, 1-ratio)]


def trajectory(closes, buy, sd):
    if len(closes) != 42:
        return [-1]*3
    path = np.log(closes/buy)/sd
    stops = np.flatnonzero(path <= -1)
    best = path[:int(stops[0]) if len(stops) else 42].max(initial=-np.inf)
    return [int(best >= level) for level in (1, 2, 3)]


def prepare():
    OUT.mkdir(exist_ok=True)
    info = s.read("inputs")
    assert a.digest(w.OUT/"bars.npz") == info["bars"] and a.digest(s.OUT/"volume.npz") == info["volume"]
    assert a.digest(e.OUT/"sample.npz") == e.read("fit")["sample"]
    rows, f, _, legs, symbols = e.data()
    assert len(rows) == 79540 and len(legs) == 15027 and len(symbols) == 659
    blocks = {"G": f[:, [0, 1, 2, 3, 8, 9, 10, 11, 12]]}
    for k, n in zip("VPRSY", (8, 7, 7, 6, 3)):
        blocks[k] = np.full((len(rows), n), np.nan)
    with np.load(w.OUT/"bars.npz", allow_pickle=False) as z:
        btc = z["BTCUSDT"]
        clock = (btc[:, 0]//a.STEP).astype(int)
        prices = np.full(int(rows[:, e.LIMIT].max())+1, np.nan)
        prices[clock] = btc[:, 4]
    lookup = {sym: np.flatnonzero(rows[:, e.S] == j) for j, sym in enumerate(symbols)}
    seen = set()
    for sym, p, warm in life.segments():
        seen.add(sym)
        start = int(p["t"][0])
        c, v = p["c"], p["v"]
        low = e.crest.origins(c, p["sd"], warm)
        idx = lookup[sym]
        for j in idx[rows[idx, e.LIMIT] == start+len(c)]:
            t = int(rows[j, e.T])
            i = t-start
            sd = p["sd"][i-1]
            assert i >= 43 and sd == f[j, 2] and rows[j, e.BUY] == p["o"][i]
            sl = slice(low[i-1], i)
            blocks["V"][j] = pressure(p, i)
            blocks["P"][j] = pullback(c[sl], v[sl], sd)
            blocks["R"][j] = relative(c[i-19:i], prices[t-19:t], sd)
            blocks["S"][j] = squeeze(c[i-43:i], sd)
            blocks["Y"][j] = trajectory(c[i:i+42], p["o"][i], sd)
    assert seen == set(symbols) and all(np.isfinite(v).all() for v in blocks.values())
    for days in (4, 7):
        blocks[str(days)] = e.fixed_returns(rows, symbols, 6*days)
    times, sales, hits = e.settled(rows, symbols)
    blocks["sale"] = sales[:, 1]
    blocks["hits"] = hits[:, 1]
    with np.load(e.OUT/"scores.npz", allow_pickle=False) as z:
        assert np.array_equal(z["times"], times) and np.array_equal(z["win"], hits)
        blocks["previous"] = z["pred"][0]
    np.savez(OUT/"features.npz", **blocks)
    save("inputs", dict(sample=e.read("fit")["sample"], bars=info["bars"], volume=info["volume"],
                        features=a.digest(OUT/"features.npz"), missing_btc=blocks["R"][:, 0].sum(),
                        pairs=len(seen), candles=info["candles"]))
    print("prepared", read("inputs"), flush=True)


def samples():
    manifest = read("inputs")
    assert a.digest(e.OUT/"sample.npz") == manifest["sample"]
    assert a.digest(OUT/"features.npz") == manifest["features"]
    with np.load(OUT/"features.npz", allow_pickle=False) as z:
        return e.data(), {k: z[k] for k in z.files}


def forward(rows, cut):
    return (rows[:, e.T]+42 <= cut) & (rows[:, e.T]+42 <= rows[:, e.LIMIT])


def enough(y):
    return len(y) >= 500 and min(y.sum(), len(y)-y.sum()) >= 20


def predict_paths(rows, f, target, years):
    from catboost import CatBoostClassifier

    x = f[:, [0, 1, 2, 3, 4, 5, 6, 7, 14, 15, 18, 19, 20, 21, 22]]
    paths = np.full((len(rows), 3), -1.)
    logs = {}
    for year, cut in zip(m.YEARS, m.BOUND):
        train = forward(rows, cut)
        test = years == year
        y = target[train]
        assert np.all(y >= 0) and np.all(rows[test, e.T] >= cut)
        logs[year] = dict(cutoff=cut, n=len(y), hits=y.sum(0).tolist())
        if not all(enough(col) for col in y.T):
            continue
        logs[year]["last"] = int(rows[train, e.T].max()+42)
        for j, col in enumerate(y.T):
            model = CatBoostClassifier(depth=4, iterations=80, learning_rate=.06,
                                       l2_leaf_reg=5, random_seed=e.SEED, thread_count=3,
                                       allow_writing_files=False, verbose=False)
            model.fit(x[train], col.astype(int))
            paths[test, j] = model.predict_proba(x[test])[:, 1]
        print("path", year, train.sum(), flush=True)
    late = (years == 2024) & forward(rows, np.inf)
    assert np.all(paths[late] >= 0)
    for j in range(3):
        y = target[late, j]
        prior = logs[2024]["hits"][j]/logs[2024]["n"]
        logs["level"+str(j+1)] = dict(n=len(y), hits=y.sum(), forecast=paths[late, j].mean(),
                                      brier=np.mean((paths[late, j]-y)**2), prior=prior,
                                      naive=np.mean((prior-y)**2))
    save("paths", logs)
    return paths


def fit():
    (rows, f, _, _, _), z = samples()
    years = 2017+np.searchsorted(m.BOUND, rows[:, e.T], side="right")
    paths = predict_paths(rows, f, z["Y"], years)
    missing = paths[:, 0] < 0
    z["T"] = np.column_stack([np.where(missing[:, None], 0., paths), missing])
    prob = np.full((len(KEYS), len(rows)), -1.)
    broad = np.zeros(prob.shape, bool)
    y = (rows[:, e.PEAK] > 0).astype(float)
    logs = {}
    for year, cut in zip(m.YEARS, m.BOUND):
        idx = e.resolved(rows, cut)
        test = years == year
        logs[year] = record = dict(n=idx.sum(), hits=y[idx].sum(), cutoff=cut, thresholds={})
        if not enough(y[idx]):
            continue
        record["last"] = rows[idx, e.READY].max()
        assert not (test & idx).any() and np.all(rows[test, e.T] >= cut)
        for j, key in enumerate(KEYS):
            x = np.column_stack([z[k] for k in "G"+key])
            model = r.fit_logit(x[idx], y[idx])
            threshold = np.median(r.predict(model, x[idx]))
            prob[j, test] = r.predict(model, x[test])
            broad[j, test] = prob[j, test] >= threshold
            record["thresholds"][key or "G"] = threshold
        print("early", year, idx.sum(), flush=True)
    assert np.isfinite(prob).all() and (prob[:, years == 2024] >= 0).all()
    np.savez(OUT/"predictions.npz", prob=prob, broad=broad, paths=paths)
    save("training", logs)


def variants(prob, broad, previous):
    yield "raw", np.ones(len(previous), bool)
    yield "prior", previous >= .20
    for j, key in enumerate(KEYS):
        yield "priority_"+(key or "G"), prob[j] >= .20
        yield "broad_"+(key or "G"), broad[j]


def groups(extra):
    return dict(P6=~extra, B=extra, union=np.ones(len(extra), bool))


def rates(q):
    return [q[k] for k in ("precision", "p4", "p7")]


def improves(q, ref):
    return all(x is not None and y is not None and x > y for x, y in zip(rates(q), rates(ref)))


def gate(q, original, geometry):
    tests = dict(size=q["known"] >= 100, precision=(q["precision"] or 0) >= .20,
                 count=q["unique"] >= .9*original["unique"], vs_p6=improves(q, original),
                 vs_geometry=improves(q, geometry), control=(q["precision"] or 0) >
                 max(q["random_precision"] or 0, q["matched_precision"] or 0))
    return dict(**tests, passed=all(tests.values()))


def sequential(arms):
    keep = ""
    steps = []
    for k in "VPRST":
        key = keep+k
        parent = keep or "G"
        better = improves(arms["priority_"+key], arms["priority_"+parent])
        steps.append(dict(parent=parent, proposal=key, retain=better))
        if better:
            keep = key
    return dict(steps=steps, retained=keep or "G")


def horizons(returns, t, hi, idx):
    out = {}
    for d in (4, 7):
        values = returns[str(d)][idx]
        valid = np.isfinite(values) & (t[idx]+d*6 < hi)
        v = values[valid]
        out.update({"available"+str(d): len(v), "positive"+str(d): (v > 0).sum(),
                    "p"+str(d): e.ratio((v > 0).sum(), len(v)), "median"+str(d): e.median(v)})
    return out


def window(rows, f, legs, z, prob, broad, lo, hi, custom=None):
    t = rows[:, e.T].astype(int)
    live = (t >= lo) & (t < hi)
    active = e.resolved(rows, hi) & live
    early = active & (rows[:, e.PEAK] > 0)
    sid = rows[:, e.S].astype(int)
    ids = sid*1000000+rows[:, e.PEAK].astype(int)
    growth = rows[:, e.TOP]/rows[:, e.BUY]
    trends = int(np.sum((legs[:, 3] >= lo) & (legs[:, 4] <= hi)))
    extra = rows[:, e.B] == 1
    base = set(ids[early & ~extra])
    month = (t*a.STEP).astype("datetime64[ms]").astype("datetime64[M]").astype(int)
    month -= month[live].min()
    bucket = (month*2+extra).clip(min=0)
    strata = np.column_stack([bucket, f[:, 1], np.floor(f[:, 2]/.025), np.floor(f[:, 12]*2)])
    _, strict = np.unique(strata, axis=0, return_inverse=True)
    sold = (rows[:, e.EASY] < hi) & np.isfinite(z["sale"])
    net = z["sale"]/rows[:, e.BUY]*(1-a.COST)/(1+a.COST)-1
    cycles = early & sold & z["hits"]
    n = month[live].max()+1
    weights = np.random.default_rng(e.SEED).multinomial(n, np.ones(n)/n, size=5000)
    ref = e.precision_draws(weights, month, live & ~extra, active, early)
    result = {}
    for source, candidate in groups(extra).items():
        raw = live & candidate
        result[source] = arms = {}
        choices = custom.items() if custom is not None else variants(prob, broad, z["previous"])
        for name, rule in choices:
            chosen = raw & rule
            idx = np.flatnonzero(chosen)
            q = e.entries(chosen, active, early, ids, growth, trends, base)
            q.update(e.control(raw, chosen, active, early, bucket))
            strict_stats = e.control(raw, chosen, active, early, strict.ravel())
            q.update({"matched_"+k.removeprefix("random_"): v for k, v in strict_stats.items()})
            q.update(horizons(z, t, hi, idx))
            ok = sold & chosen
            q.update(cycles=len(set(ids[chosen & cycles])), sold=ok.sum(),
                     mean=net[ok].mean() if ok.any() else None, median=e.median(net[ok]))
            if source == "union" and name.endswith("_VPRST"):
                delta = e.precision_draws(weights, month, chosen, active, early)-ref
                good = delta[np.isfinite(delta)]
                q["low"], q["high"] = np.quantile(good, [.025, .975]) if len(good) else (None, None)
            arms[name] = q
    return result


def export_csv(name, records):
    with (OUT/(name+".csv")).open("w", encoding="utf-8-sig", newline="") as h:
        writer = csv.DictWriter(h, fieldnames=list(dict.fromkeys(k for row in records for k in row)))
        writer.writeheader()
        writer.writerows(records)


def checks(report):
    combined = {}
    for tier in TIERS:
        for key in KEYS[1:]:
            name = tier+"_"+key
            combined[name] = {}
            for period in LATE:
                q = report[period]
                combined[name][period] = gate(q["union"][name], q["P6"]["raw"], q["union"][tier+"_G"])
    passed = [k for k, tests in combined.items() if all(v["passed"] for v in tests.values())]
    return dict(passed=passed, checks=combined, sequence=sequential(report["discovery"]["union"]))


def details(rows, legs, symbols, z, prob, broad, paths):
    pair = []
    sid = rows[:, e.S].astype(int)
    known = e.resolved(rows, np.inf)
    early = rows[:, e.PEAK] > 0
    for i, sym in enumerate(symbols):
        local = np.flatnonzero(sid == i)
        for source, stream in groups(rows[local, e.B] == 1).items():
            idx = local[stream]
            rec = dict(symbol=sym, source=source, trends=(legs[:, 0] == i).sum())
            for name, mask in variants(prob[:, idx], broad[:, idx], z["previous"][idx]):
                if name not in ("raw", "priority_G", "priority_VPRST", "broad_VPRST"):
                    continue
                j = idx[mask]
                rec[name+"_signals"] = len(j)
                rec[name+"_known"] = known[j].sum()
                rec[name+"_early"] = early[j].sum()
                rec[name+"_unique"] = len(set(rows[j[early[j]], e.PEAK]))
            pair.append(rec)
    export_csv("pairs", pair)
    with (OUT/"signals.csv").open("w", encoding="utf-8-sig", newline="") as h:
        writer = csv.writer(h)
        writer.writerow(["symbol", "utc", "source", "G", "V", "P", "R", "S", "T", "joint",
                         "broad", "level1", "level2", "level3", "early", "net4", "net7"])
        for i, row in enumerate(rows):
            scores = [*prob[:6, i], prob[-1, i], int(broad[-1, i]), *paths[i]]
            writer.writerow([symbols[sid[i]], a.iso(int(row[e.T])*a.STEP), "B" if row[e.B] else "P6",
                             *[v if v >= 0 else "" for v in scores], int(early[i]) if known[i] else "",
                             *[z[k][i] if np.isfinite(z[k][i]) else "" for k in ("4", "7")]])


def matched_ranking(bucket, order, counts):
    # Retrospective comparison only. Monthly totals are not live features.
    keys = bucket[order]
    size = np.bincount(keys, minlength=len(counts))
    assert np.all(size >= counts)
    ranks = np.arange(len(keys))-(np.cumsum(size)-size)[keys]
    return order[ranks < counts[keys]]


def marginal(periods, rows, f, z, prob):
    """Post-selection diagnostic. Equalize child and parent signal counts."""
    t = rows[:, e.T].astype(int)
    month = (t*a.STEP).astype("datetime64[ms]").astype("datetime64[M]").astype(int)
    bucket = (month-month.min())*3+2*rows[:, e.B].astype(int)+f[:, 1].astype(int)
    size = int(bucket.max()+1)
    output = []
    for name, (lo, hi) in periods.items():
        known = e.resolved(rows, hi)
        early = rows[:, e.PEAK] > 0
        universe = np.flatnonzero((t >= lo) & (t < hi) & (prob[0] >= 0))
        def summarize(idx):
            result = horizons(z, t, hi, idx)
            result.update(n=len(idx), early=(known[idx] & early[idx]).sum(), known=known[idx].sum(),
                          precision=e.ratio((known[idx] & early[idx]).sum(), known[idx].sum()))
            return result
        for j, parent in enumerate(KEYS):
            order = universe[np.lexsort((-prob[j, universe], bucket[universe]))]
            raw = summarize(universe[prob[j, universe] >= .20])
            for block in "VPRST":
                if block in parent:
                    continue
                child = "".join(k for k in "VPRST" if k in parent+block)
                idx = universe[prob[KEYS.index(child), universe] >= .20]
                count = np.bincount(bucket[idx], minlength=size)
                ref = matched_ranking(bucket, order, count)
                assert np.array_equal(np.bincount(bucket[ref], minlength=size), count)
                rec = dict(period=name, block=block, parent=parent or "G", child=child)
                for label, metrics in (("raw", raw), ("matched", summarize(ref)), ("child", summarize(idx))):
                    rec.update({label+"_"+k: v for k, v in metrics.items()})
                output.append(rec)
    export_csv("marginal", output)
    save("marginal", output)


def past_threshold(t, source, base, scores):
    """Use past forecasts only. All tickets at a common open share a cutoff."""
    assert np.all(np.diff(t) >= 0)
    selected = np.zeros(len(t), bool)
    for k in np.unique(source):
        idx = np.flatnonzero((source == k) & (base >= 0) & (scores >= 0))
        dates, first, counts = np.unique(t[idx], return_index=True, return_counts=True)
        left = np.searchsorted(t[idx], dates-90*6)
        for lo, hi, n in zip(left, first, counts):
            cutoff = .20
            if hi-lo >= 100:
                past = idx[lo:hi]
                frequency = (base[past] >= .20).mean()
                if frequency == 0:
                    continue
                cutoff = np.quantile(scores[past], 1-frequency) if frequency < 1 else 0.
            now = idx[hi:hi+n]
            selected[now] = scores[now] >= cutoff
    return selected


def paired_months(child, parent, month, known, early):
    n = int(month.max()+1)
    weights = np.random.default_rng(e.SEED).multinomial(n, np.ones(n)/n, size=5000)
    def rate(idx):
        total = np.bincount(month[idx[known[idx]]], minlength=n)
        hits = np.bincount(month[idx[known[idx] & early[idx]]], minlength=n)
        counts = weights@total
        return (weights@hits)/np.where(counts, counts, np.nan), hits/np.where(total, total, np.nan)
    a1, b1 = rate(child)
    a0, b0 = rate(parent)
    delta = a1-a0
    valid = delta[np.isfinite(delta)]
    bounds = np.quantile(valid, [.025, .975]).tolist() if len(valid) else [None, None]
    return dict(months=np.isfinite(b1-b0).sum(), better=(b1 > b0).sum(), worse=(b1 < b0).sum(),
                interval=bounds)


def followup():
    (rows, f, _, legs, _), z = samples()
    with np.load(OUT/"predictions.npz", allow_pickle=False) as npz:
        prob = npz["prob"]
    t = rows[:, e.T].astype(int)
    month = (t*a.STEP).astype("datetime64[ms]").astype("datetime64[M]").astype(int)
    source = 2*rows[:, e.B].astype(int)+f[:, 1].astype(int)
    bucket = (month-month.min())*3+source
    rules = {k: past_threshold(t, source, prob[0], prob[KEYS.index(k)]) for k in ("T", "VPRST")}
    summary, records = {}, []
    for name, (lo, hi) in periods_for(rows).items():
        universe = np.flatnonzero((t >= lo) & (t < hi) & (prob[0] >= 0))
        child = universe[prob[KEYS.index("T"), universe] >= .20]
        order = universe[np.lexsort((-prob[0, universe], bucket[universe]))]
        parent = matched_ranking(bucket, order, np.bincount(bucket[child], minlength=int(bucket.max()+1)))
        monthly = paired_months(child, parent, (month-month[universe].min()).clip(0, np.ptp(month[universe])),
                                e.resolved(rows, hi), rows[:, e.PEAK] > 0)
        result = window(rows, f, legs, z, prob, None, lo, hi, rules)
        for g, arms in result.items():
            for key, rec in arms.items():
                records.append(dict(period=name, source=g, rule=key, **rec))
        summary[name] = dict(matched_T=monthly, rolling=result)
        print(name, monthly, flush=True)
    save("followup", summary)
    export_csv("rolling", records)


def periods_for(rows):
    cut = m.BOUND[-1]
    end = int(rows[:, e.LIMIT].max())
    last = int(np.datetime64("2026-01-01", "ms").astype(int)/a.STEP)
    return dict(full=(0, end), discovery=(0, cut), validation=(cut, last),
                test=(last, end), continuous=(cut, end))


def replay():
    (rows, f, _, legs, symbols), z = samples()
    with np.load(OUT/"predictions.npz", allow_pickle=False) as npz:
        prob, broad, paths = (npz[key] for key in ("prob", "broad", "paths"))
    periods = periods_for(rows)
    matrix, report = [], {}
    for name, (lo, hi) in periods.items():
        result = window(rows, f, legs, z, prob, broad, lo, hi)
        old = e.read(name)["arms"]
        for source, variant, previous in (("P6", "raw", "simple"), ("P6", "prior", "A"),
                                          ("union", "raw", "B"), ("union", "prior", "AB")):
            for metric in ("signals", "known", "early", "unique", "cycles", "sold"):
                assert result[source][variant][metric] == old[previous][metric]
        for source, arms in result.items():
            for rule, rec in arms.items():
                matrix.append(dict(period=name, source=source, rule=rule, **rec))
        save(name, result)
        report[name] = result
        print(name, result["union"]["priority_VPRST"]["precision"], flush=True)
    assert len(matrix) == 990
    verdict = checks(report)
    save("gates", verdict)
    print("passed", verdict["passed"], verdict["sequence"], flush=True)
    export_csv("matrix", matrix)
    marginal(periods, rows, f, z, prob)
    details(rows, legs, symbols, z, prob, broad, paths)


if __name__ == "__main__":
    prepare()
    fit()
    replay()
    followup()
