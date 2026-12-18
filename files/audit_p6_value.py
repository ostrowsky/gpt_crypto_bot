"""Offline P6 and B entry value study. See docs/specs/p6-value.md."""
import csv
from pathlib import Path
import json
import sys

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_p6_continuation as c
from audit_p6_continuation import a, cap, e, m, w, s

OUT = a.ROOT / ".runtime/p6_value_20261218"
KEYS = [k.translate(str.maketrans("VPRST", "EDUQS")) for k in c.KEYS]
TARGETS = ("early", "net", "risk", "depth", "up15", "up30", "up60", "mfe", "mae")
BINARY = {"early", "risk", "up15", "up30", "up60"}


def save(name, obj):
    (OUT/(name+".json")).write_text(json.dumps(obj, allow_nan=False, default=np.generic.item), encoding="utf8")


def read(name):
    return s.read(name, OUT)


def excursions(relative):
    """84 closes divided by the entry open. All extrema are nonnegative magnitudes."""
    assert relative.shape[1] == 84 and np.isfinite(relative).all()
    before = np.maximum.accumulate(relative, axis=1) < 1.08
    depth = 1-np.minimum(1., np.where(before, relative, 1.).min(1))
    best = relative.max(1)
    return np.column_stack([depth >= .08-1e-12, depth, best >= 1.15, best >= 1.30, best >= 1.60,
                            np.maximum(0., best-1), np.maximum(0., 1-relative.min(1))])


def targets(rows, symbols, sale):
    y = np.full((len(rows), len(TARGETS)), np.nan)
    y[rows[:, e.READY] >= 0, 0] = rows[rows[:, e.READY] >= 0, e.PEAK] > 0
    y[:, 1] = sale/rows[:, e.BUY]*(1-a.COST)/(1+a.COST)-1
    ready = np.full(y.shape, -1, dtype=int)
    ready[:, 0] = rows[:, e.READY]
    ready[np.isfinite(sale), 1] = rows[np.isfinite(sale), e.EASY]+1
    prices = cap.market()
    complete = rows[:, e.T]+84 <= rows[:, e.LIMIT]
    for sid, sym in enumerate(symbols):
        i = np.flatnonzero(complete & (rows[:, e.S] == sid))
        if not i.size:
            continue
        start, _, close, _ = prices[sym]
        index = rows[i, e.T].astype(int)[:, None]-start+np.arange(84)
        y[i, 2:] = excursions(close[index]/rows[i, e.BUY, None])
        ready[i, 2:] = rows[i, e.T, None]+84
    assert np.array_equal(np.isfinite(y), ready >= 0)
    assert np.all((ready == -1) | (ready > rows[:, e.T, None]))
    return y, ready


def percentile(ref, values):
    ordered = np.sort(ref)
    return (np.searchsorted(ordered, values)+np.searchsorted(ordered, values, side="right"))/(2*len(ref))


def score_blocks(raw, prior):
    # Rank each component in the same source before equal weighting.
    def rank(v):
        return percentile(v[prior], v)
    upside = np.maximum(0., raw[:, 7])
    ratio = upside/(.003+np.maximum(0., raw[:, 8]))
    return dict(H=rank(raw[:, 0]), E=rank(raw[:, 1]),
                D=(rank(-raw[:, 2])+rank(-raw[:, 3]))/2,
                U=sum(rank(raw[:, j]) for j in (4, 5, 6))/3, Q=rank(ratio))


def combine(blocks, key):
    letters = key.replace("S", "") or "H"
    return sum(blocks[k] for k in letters)/len(letters)


def train_one(x, y, valid, method):
    from catboost import CatBoostClassifier, CatBoostRegressor

    out = np.full(len(x), np.nan)
    train = y[valid]
    if len(train) < 400:
        return out, "missing"
    binary = method in BINARY
    if binary and min(train.sum(), len(train)-train.sum()) < 15:
        return np.full(len(x), train.mean()), "prior"
    cls = CatBoostClassifier if binary else CatBoostRegressor
    model = cls(depth=4, iterations=80, learning_rate=.06, l2_leaf_reg=5, random_seed=e.SEED,
                thread_count=3, allow_writing_files=False, verbose=False)
    model.fit(x[valid], train.astype(int) if binary else train)
    scores = model.predict_proba(x, thread_count=3)[:, 1] if binary else model.predict(x, thread_count=3)
    return scores, "fit"


def design():
    (rows, f, _, legs, symbols), z = c.samples()
    meta = c.read("inputs")
    assert a.digest(w.OUT/"bars.npz") == meta["bars"] and a.digest(s.OUT/"volume.npz") == meta["volume"]
    assert len(rows) == 79540 and len(symbols) == 659 and len(legs) == 15027
    with np.load(c.OUT/"predictions.npz", allow_pickle=False) as prev:
        paths = prev["paths"]
        old = prev["prob"][[0, 5, 3]]
    missing = paths[:, 0] < 0
    x = np.column_stack([f, *(z[k] for k in "VPRS"), np.where(missing[:, None], 0., paths), missing])
    assert np.isfinite(x).all()
    return rows, f, legs, symbols, z, x, old


def fit():
    OUT.mkdir(exist_ok=True)
    rows, f, legs, symbols, z, x, old = design()
    y, ready = targets(rows, symbols, z["sale"])
    np.savez(OUT/"targets.npz", y=y, ready=ready)
    years = 2017+np.searchsorted(m.BOUND, rows[:, e.T], side="right")
    side = rows[:, e.B].astype(int)
    keep = np.zeros((len(KEYS), len(x)), bool)
    score = np.full(keep.shape, np.nan)
    forecasts = np.full((2, len(x), len(TARGETS)), np.nan)
    logs = {}
    for year, cut in zip(m.YEARS, m.BOUND):
        test = years == year
        past = rows[:, e.T] < cut
        assert not (past & test).any()
        logs[year] = record = dict(cut=cut, models={}, thresholds={})
        for group in ("union", "P6", "B"):
            split = group != "union"
            group_mask = side == int(group == "B") if split else np.ones(len(x), bool)
            members = np.flatnonzero(group_mask & (past | test))
            record["models"][group] = details = {}
            if not members.size:
                continue
            raw = np.full((len(members), len(TARGETS)), np.nan)
            for j, name in enumerate(TARGETS):
                clock = ready[members, j]
                valid = (clock >= 0) & (clock <= cut)
                assert np.all(past[members[valid]])
                raw[:, j], status = train_one(x[members], y[members, j], valid, name)
                details[name] = dict(n=valid.sum(), last=clock[valid].max(initial=-1),
                                     mean=y[members[valid], j].mean() if valid.any() else None, status=status)
            forecasts[int(split), members[test[members]]] = raw[test[members]]
            for b in (0, 1):
                local = side[members] == b
                idx = members[local]
                prior = past[idx]
                if not prior.any() or prior.all():
                    continue
                out = idx[~prior]
                # Percentiles are undefined when a required target has no model.
                cols = raw[local].copy()
                available = np.isfinite(cols).all(0)
                cols[:, ~available] = 0.
                blocks = score_blocks(cols, prior)
                ok = dict(H=available[0], E=available[1], D=available[2:4].all(),
                          U=available[4:7].all(), Q=available[7:].all())
                for j, key in enumerate(KEYS):
                    if ("S" in key) != split or not all(ok[k] for k in (key.replace("S", "") or "H")):
                        continue
                    rank = combine(blocks, key)
                    threshold = np.quantile(rank[prior], 2/3)
                    record["thresholds"][str(b)+(key or "H")] = threshold
                    score[j, out] = rank[~prior]
                    keep[j, out] = rank[~prior] >= threshold
            print(year, group, len(members), details["net"]["n"], flush=True)
        save("training", logs)
    assert np.isfinite(score[:, years == 2024]).all()
    assert not keep[~np.isfinite(score)].any()
    np.savez(OUT/"predictions.npz", score=score, keep=keep, forecasts=forecasts)
    save("inputs", dict(**c.read("inputs"), targets=a.digest(OUT/"targets.npz"),
                        predictions=a.digest(OUT/"predictions.npz"),
                        previous=a.digest(c.OUT/"predictions.npz")))


def mean(values):
    return values.mean() if len(values) else None


def ratio(x, n):
    return float(x/n) if n else None


def draws(weight, month, net, samples):
    den = samples@np.bincount(month, weights=weight, minlength=samples.shape[1])
    num = samples@np.bincount(month, weights=weight*net, minlength=samples.shape[1])
    return num/np.where(den, den, np.nan)


def interval(delta):
    valid = delta[np.isfinite(delta)]
    if not len(valid):
        return [None, None]
    return np.quantile(valid, [.025, .975]).tolist()


def inclusion(bucket, pool, chosen):
    assert not (chosen & ~pool).any()
    n = bucket.max()+1
    total = np.bincount(bucket[pool], minlength=n)
    take = np.bincount(bucket[chosen], minlength=n)
    return (take/np.maximum(1, total))[bucket]*pool


def masks(keep, old):
    yield "raw", np.ones(keep.shape[1], bool)
    for j, name in enumerate(("prevG", "prevT", "prevR")):
        yield name, old[j] >= .2
    for j, key in enumerate(KEYS):
        yield key or "H", keep[j]


def window(data, lo, hi):
    rows, f, legs, z, old, y, ready, keep, score = data
    ix = np.flatnonzero((rows[:, e.T] >= lo) & (rows[:, e.T] < hi))
    x, target = rows[ix], y[ix]
    known, sold, path = ((ready[ix, j] >= 0) & (ready[ix, j] <= hi) for j in (0, 1, 2))
    day7 = z["7"][ix]
    week = np.isfinite(day7) & (x[:, e.T]+42 < hi)
    early = known & (target[:, 0] == 1)
    ids = (x[:, e.S]*1000000+x[:, e.PEAK]).astype(int)
    growth = x[:, e.TOP]/x[:, e.BUY]
    captured = (z["sale"][ix]-x[:, e.BUY])/np.where(early, x[:, e.TOP]-x[:, e.BUY], np.nan)
    cycle = early & sold & z["hits"][ix]
    extra = x[:, e.B] == 1
    base = set(ids[~extra & early])
    big = {k: set(ids[~extra & early & (growth >= 1+k/100)]) for k in (30, 60)}
    trends = np.sum((legs[:, 3] >= lo) & (legs[:, 4] <= hi))
    month = (x[:, e.T].astype(int)*a.STEP).astype("datetime64[ms]").astype("datetime64[M]").astype(int)
    month -= month.min()
    bucket = 3*month+2*extra+f[ix, 1].astype(int)
    n = month.max()+1
    samples = np.random.default_rng(e.SEED).multinomial(n, np.ones(n)/n, size=5000).astype(float)
    # Zero weights eliminate censored rows from both numerator and denominator.
    net = np.where(sold, target[:, 1], 0.)
    ref = draws((~extra & sold).astype(float), month, net, samples)
    out = {}
    for source, raw in c.groups(extra).items():
        out[source] = arms = {}
        for name, mask in masks(keep[:, ix], old[:, ix]):
            chosen = raw & mask
            q = e.entries(chosen, known, early, ids, growth, int(trends), base)
            if name == "raw":
                unscored = 0
            elif name.startswith("prev"):
                unscored = (raw & (old[("prevG", "prevT", "prevR").index(name), ix] < 0)).sum()
            else:
                unscored = (raw & ~np.isfinite(score[KEYS.index("" if name == "H" else name), ix])).sum()
            ok = chosen & sold
            yes = ok & early
            no = ok & known & ~early
            future = chosen & path
            q.update(unscored=unscored, sold=ok.sum(), pending=(chosen & ~sold).sum(),
                     mean=mean(net[ok]), median=e.median(net[ok]), profitable=(ok & (net > 0)).sum(),
                     early_sold=yes.sum(), early_mean=mean(net[yes]), non_early_sold=no.sum(),
                     non_early_mean=mean(net[no]), non_early_loss=(no & (net < 0)).sum(),
                     capture=e.median(captured[yes]), cycles=len(set(ids[chosen & cycle])),
                     cycle_signals=(chosen & cycle).sum(), wins30=(ok & (net >= .30)).sum(),
                     wins60=(ok & (net >= .60)).sum(), available7=(chosen & week).sum(),
                     mean7=mean(day7[chosen & week]), positive7=(day7[chosen & week] > 0).sum(),
                     complete14=future.sum(), drawdowns=target[future, 2].sum(),
                     depth=mean(target[future, 3]), mfe=mean(target[future, 7]), mae=mean(target[future, 8]))
            for k, j in ((15, 4), (30, 5), (60, 6)):
                q["up"+str(k)] = int(target[future, j].sum())
                if k in big:
                    large = chosen & early & (growth >= 1+k/100)
                    q["common"+str(k)] = len(set(ids[large]) & big[k])
                    q["cycles"+str(k)] = len(set(ids[large & cycle]))
            control = inclusion(bucket, raw, chosen)
            expected = control*sold
            q.update(control_sold=expected.sum(), control_mean=ratio((expected*net).sum(), expected.sum()),
                     control_known=control[known].sum(), control_early=control[early].sum())
            boot = draws(ok.astype(float), month, net, samples)
            random = draws(expected, month, net, samples)
            q["p6_low"], q["p6_high"] = interval(boot-ref)
            q["control_low"], q["control_high"] = interval(boot-random)
            arms[name] = q
    return out


def sequential(arms):
    parent = "H"
    steps = []
    for step in "EDUQS":
        key = parent.replace("H", "")+step
        q, prev = arms[key], arms[parent]
        retain = (q["mean"] > prev["mean"] and q["non_early_mean"] > prev["non_early_mean"]
                  and q["unique30"] >= .90*prev["unique30"])
        steps.append(dict(parent=parent, rule=key, retain=retain))
        if retain:
            parent = key
    return dict(retained=parent, steps=steps)


def gate(q, ref):
    tests = dict(size=q["sold"] >= 100, positive=q["mean"] is not None and q["mean"] > 0,
                 vs_p6=q["p6_low"] is not None and q["p6_low"] > 0,
                 vs_random=q["control_low"] is not None and q["control_low"] > 0,
                 false=q["non_early_mean"] is not None and q["non_early_mean"] > ref["non_early_mean"],
                 cycles=q["cycles"] >= ref["cycles"])
    for metric in ("unique", "unique30", "unique60"):
        tests[metric] = q[metric] >= .9*ref[metric]
    return dict(**tests, passed=all(tests.values()))


def load_data():
    rows, f, legs, symbols, z, _, old = design()
    meta = read("inputs")
    assert a.digest(c.OUT/"predictions.npz") == meta["previous"]
    for name in ("targets", "predictions"):
        assert a.digest(OUT/(name+".npz")) == meta[name]
    with np.load(OUT/"targets.npz", allow_pickle=False) as d:
        y, ready = d["y"], d["ready"]
    with np.load(OUT/"predictions.npz", allow_pickle=False) as d:
        keep, score, forecasts = d["keep"], d["score"], d["forecasts"]
    return (rows, f, legs, z, old, y, ready, keep, score), symbols, forecasts


def export_csv(name, records):
    with (OUT/(name+".csv")).open("w", encoding="utf-8-sig", newline="") as h:
        writer = csv.DictWriter(h, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def export_details(data, symbols, forecasts):
    rows, _, legs, z, old, y, ready, keep, score = data
    source = rows[:, e.B].astype(int)
    sid = rows[:, e.S].astype(int)
    records = []
    for j, sym in enumerate(symbols):
        local = np.flatnonzero(sid == j)
        for name, raw in c.groups(source[local] == 1).items():
            idx = local[raw]
            q = dict(symbol=sym, source=name, trends=(legs[:, 0] == j).sum())
            for label, selected in masks(keep[:, idx], old[:, idx]):
                if label not in ("raw", "E", "D", "U", "Q", "S", "H", "EDUQS"):
                    continue
                ii = idx[selected]
                early = ii[y[ii, 0] == 1]
                sold = ii[ready[ii, 1] >= 0]
                q.update({label+"_"+k: v for k, v in dict(
                    signals=len(ii), known=(ready[ii, 0] >= 0).sum(), early=len(early),
                    unique=len(set(rows[early, e.PEAK])), cycles=len(set(rows[early[z["hits"][early]], e.PEAK])),
                    sold=len(sold), mean=mean(y[sold, 1])).items()})
            records.append(q)
    export_csv("pairs", records)

    def blank(v):
        return v if np.isfinite(v) else ""

    with (OUT/"signals.csv").open("w", encoding="utf-8-sig", newline="") as h:
        writer = csv.writer(h)
        writer.writerow(["symbol", "utc", "source", *[k or "H" for k in KEYS],
                         *[prefix+k for prefix in ("pooled_", "split_") for k in TARGETS],
                         *["actual_"+k for k in TARGETS]])
        for i, row in enumerate(rows):
            writer.writerow([symbols[sid[i]], a.iso(int(row[e.T])*a.STEP), "B" if source[i] else "P6",
                             *[int(b) if np.isfinite(v) else "" for b, v in zip(keep[:, i], score[:, i])],
                             *map(blank, forecasts[:, i].ravel()), *map(blank, y[i])])


def diagnostics(data, forecasts):
    """Descriptive only. No thresholds are chosen from these tables."""
    rows, _, _, z, old, y, ready, keep, _ = data
    t = rows[:, e.T].astype(int)
    years = (t*a.STEP).astype("datetime64[ms]").astype("datetime64[Y]").astype(int)+1970
    extra = rows[:, e.B] == 1
    evidence = read("training")["2024"]["models"]
    annual, calibration = [], []
    for source, pool in c.groups(extra).items():
        for label, mask in masks(keep, old):
            for year in [*np.unique(years), "late"]:
                active = pool & mask & ((years >= 2024) if year == "late" else (years == year))
                # Entry-year attribution with follow-through until archive end.
                valid = active & (ready[:, 1] >= 0)
                net = np.sort(y[valid, 1])
                known = active & (ready[:, 0] >= 0)
                early = known & (y[:, 0] == 1)
                annual.append(dict(source=source, rule=label, year=year, signals=active.sum(),
                                   known=known.sum(), early=early.sum(), sold=len(net), mean=mean(net),
                                   without_top5=mean(net[:-5]), net_top5=net[-5:].sum() if len(net) >= 5 else None,
                                   cycle_tickets=(early & z["hits"]).sum()))
        for split, mode in enumerate(("pooled", "separate")):
            for j, key in enumerate(TARGETS):
                ok = pool & (years >= 2024) & (ready[:, j] >= 0)
                pred = forecasts[split, ok, j]
                obs = y[ok, j]
                assert np.isfinite(pred).all()
                prior = np.where(extra[ok], evidence["B"][key]["mean"], evidence["P6"][key]["mean"])
                if not split:
                    prior[:] = evidence["union"][key]["mean"]
                calibration.append(dict(source=source, mode=mode, target=key, n=len(obs), actual=mean(obs),
                                        prediction=mean(pred), prior=mean(prior), mse=mean((pred-obs)**2),
                                        prior_mse=mean((prior-obs)**2)))
    export_csv("annual", annual)
    export_csv("calibration", calibration)


def volatility_control(data):
    """Post-hoc matching on contemporaneous risk, never used to select models."""
    rows, f, _, _, _, y, ready, keep, _ = data
    t = rows[:, e.T].astype(int)
    month = (t*a.STEP).astype("datetime64[ms]").astype("datetime64[M]").astype(int)
    strata = np.column_stack([month, rows[:, e.B], f[:, 1], np.floor(f[:, 2]/.005),
                              np.floor(f[:, 3]/.005)])
    _, bucket = np.unique(strata, axis=0, return_inverse=True)
    result = []
    for period, (lo, hi) in c.periods_for(rows).items():
        pool = (t >= lo) & (t < hi)
        months = (month-month[pool].min()).clip(0, np.ptp(month[pool]))
        n = months.max()+1
        weights = np.random.default_rng(e.SEED).multinomial(n, np.ones(n)/n, size=5000).astype(float)
        sold = (ready[:, 1] >= 0) & (ready[:, 1] <= hi)
        non_early = sold & (y[:, 0] == 0) & (ready[:, 0] <= hi)
        complete = (ready[:, 2] >= 0) & (ready[:, 2] <= hi)
        for key in ("D", "DS", "U", "EDUQS"):
            chosen = pool & keep[KEYS.index(key)]
            expected = inclusion(bucket.ravel(), pool, chosen)
            for name, valid, col in (("net", sold, 1), ("non_early", non_early, 1),
                                     ("depth", complete, 3), ("up30", complete, 5)):
                values = np.where(valid, y[:, col], 0.)
                observed = (valid & chosen).astype(float)
                control = valid*expected
                delta = draws(observed, months, values, weights)-draws(control, months, values, weights)
                lower, upper = interval(delta)
                result.append(dict(period=period, rule=key, metric=name, n=observed.sum(),
                                   exchangeable=(chosen & valid & (expected < 1)).sum(),
                                   actual=ratio((observed*values).sum(), observed.sum()),
                                   expected_n=control.sum(), expected=ratio((control*values).sum(), control.sum()),
                                   low=lower, high=upper))
    export_csv("volatility", result)


def replay():
    data, symbols, forecasts = load_data()
    matrix, report = [], {}
    for period, (lo, hi) in c.periods_for(data[0]).items():
        result = window(data, lo, hi)
        prior = c.read(period)
        for source, arms in result.items():
            for name, q in arms.items():
                matrix.append(dict(period=period, source=source, rule=name, **q))
                if name in ("raw", "prevG", "prevR", "prevT"):
                    ref = prior[source][name.replace("prev", "priority_")]
                    for metric in ("signals", "known", "early", "unique", "cycles", "sold", "unique30", "unique60"):
                        assert q[metric] == ref[metric]
                    assert np.isclose(q["mean"], ref["mean"])
        save(period, result)
        report[period] = result
        print(period, result["union"]["EDUQS"]["mean"], flush=True)
    assert len(matrix) == 540
    path = sequential(report["discovery"]["union"])
    checks = {key or "H": {wname: gate(report[wname]["union"][key or "H"], report[wname]["P6"]["raw"])
                           for wname in c.LATE} for key in KEYS}
    passed = [key for key, pair in checks.items() if all(q["passed"] for q in pair.values())]
    save("gates", dict(sequence=path, checks=checks, passed=passed))
    print("passed", passed, path, flush=True)
    export_csv("matrix", matrix)
    diagnostics(data, forecasts)
    volatility_control(data)
    export_details(data, symbols, forecasts)


if __name__ == "__main__":
    fit()
    replay()
