"""P6 entry-first replay. See docs/specs/p6-entry.md."""
from collections import defaultdict
from pathlib import Path
import csv
import json
import sys

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_p6_crest as crest
from audit_p6_crest import a, cap, life, m, p6, r, s, w

OUT = a.ROOT / ".runtime/p6_entry_20261218"
FEATURES = ("extra", "recovery", "sd", "atr", "mom12", "mom24", "mom72", "week",
            "age", "height", "peak", "required", "remaining", "fall", "range", "location",
            "flow", "activity", "volatility", "efficiency", "green", "low_slope", "from_ma")
T, S, B, LIMIT, READY, PEAK, FLOOR, BUY, TOP, STD, EASY, ADV, EASY_E, ADV_E = range(14)
POLS = ("P6", "simple", "ABCD", "simple_E", "ABCD_E")
SEED = 20261218


def save(name, obj):
    (OUT/(name+".json")).write_text(json.dumps(obj, default=np.generic.item, allow_nan=False), encoding="utf8")


def read(name):
    return s.read(name, OUT)


def recoveries(p, low, warm, original):
    c, l, sd = p["c"], p["l"], p["sd"]
    j = np.arange(max(3, warm), len(c)-1)
    age = j-low[j]
    rise = np.log(c[j]/c[low[j]])/sd[j]
    mask = ((age >= 2) & (age <= 12) & (rise >= .25) & (rise <= 1)
            & (l[j] > l[j-1]) & (l[j-1] > l[j-2]) & (c[j] > c[j-1])
            & (c[j] > c[j-2]) & (c[j] > c[j-3]))
    last, used = -6, -1
    for k in j[mask]:
        e = int(k+1)
        if low[k] == used or e-last < 6 or any(i in original for i in range(e-5, e+1)):
            continue
        last, used = e, low[k]
        yield e


def inputs(p, e, low, source):
    # No open, volume, close or high at e.
    c, h, l, v = p["c"], p["h"], p["l"], p["v"]
    j = e-1
    sd = p["sd"][j]
    floor, price = c[low], c[j]
    before = c[low:e].max()
    peak = np.log(before/floor)
    gain = np.log(price/floor)
    required = max(np.log1p(.08), 4*p["sd"][low], 3*peak)
    returns = np.diff(np.log(c[e-13:e]))
    flow = v[e-6:e]
    changes = returns[-6:]
    span = h[e-6:e].max()-l[e-6:e].min()
    return [int(source == 2), int(source == 0), sd, p["atr"][j]/price,
            *(np.log(price/c[j-n])/sd for n in (3, 6, 18, 42)), np.log1p(j-low),
            gain/sd, peak/sd, required/sd, (required-gain)/sd, (peak-gain)/sd,
            span/price/sd, (price-l[e-6:e].min())/max(span, 1e-15),
            flow[changes > 0].sum()/max(flow.sum(), 1e-15),
            np.log((1+flow.sum())/(1+v[e-12:e-6].sum())), returns.std()/sd,
            returns.sum()/max(abs(returns).sum(), 1e-15), (changes > 0).mean(),
            np.log(l[e-3:e].min()/l[e-6:e-3].min())/sd, np.log(price/c[e-42:e].mean())/sd]


def extend(p, e, x, zone):
    c = p["c"]
    if x >= len(c) or x not in zone:
        return x
    stop = p["o"][e]
    peak = c[e:x].max()
    factor = np.exp(-p["sd"][e-1])
    for j in range(x-1, min(x+18, len(c)-1)):
        peak = max(peak, c[j])
        if c[j] >= 1.30*stop or c[j] <= max(stop, peak*factor):
            return j+1
    return min(x+18, len(c))


def exit_models():
    bars = np.load(crest.OUT/"bars.npy", allow_pickle=False)
    return r.fit_samples(bars[bars[:, 0] >= 0, :-1], 0, 300)[0]


def exits(p, e, origin, models):
    end = len(p["c"])
    stop = w.exits(p, e, end)[0]
    if stop is None:
        stop = end
    else:
        stop = p6.refined(p, e, stop, end, .80)
    delayed, _, zones = crest.trace(p, origin, e, stop)
    quick = min(delayed, zones[0][0]) if zones else delayed
    adv = delayed
    for x, weak, surge, _, f in zones:
        if x >= delayed:
            break
        if weak or surge or life.forecast(models, p["t"][x], f)[0] >= .5:
            adv = x
            break
    assert quick <= adv
    zone = {z[0] for z in zones}
    decision = zones[0][4] if quick < adv else [0.]*len(crest.FEATURES)
    return [stop, quick, adv, extend(p, e, quick, zone), extend(p, e, adv, zone)], decision


def prepare():
    OUT.mkdir(exist_ok=True)
    for mod in (crest, a, cap, life, m, p6, r, s, w):
        assert a.digest(Path(mod.__file__)) == crest.read("code")[mod.__name__]
    info = s.read("inputs")
    assert a.digest(w.OUT/"bars.npz") == info["bars"] and a.digest(s.OUT/"volume.npz") == info["volume"]
    src = defaultdict(dict)
    for v in p6.read("P6_full"):
        src[v[2]][v[0]] = v
    symbols = sorted(life.read("coverage"))
    rows, features, signals, legs = [], [], [], []
    coverage = defaultdict(list)
    models = exit_models()
    for i, (sym, p, warm) in enumerate(life.segments()):
        start, n = int(p["t"][0]), len(p["t"])
        coverage[sym].append([start+warm, start+n])
        sid = symbols.index(sym)
        low = crest.origins(p["c"], p["sd"], warm)
        reset = life.resolution(p["c"][warm:], p["sd"][warm:])
        lookup, known = m.labels(p, warm, n)
        for b, k, third in set(lookup.values()):
            legs.append([sid, start+b, start+k, start+third, start+warm+int(reset[k-warm])+1])
        original = {t-start: v for t, v in src[sym].items() if warm < t-start < n}
        extra = set(recoveries(p, low, warm, original))
        for e in sorted(set(original) | extra):
            source = 2 if e in extra else original[e][1]
            f = inputs(p, e, low[e-1], source)
            times, decision = exits(p, e, low, models)
            # Grading is separate from event generation and forecasting.
            truth = cap.label(p, e, lookup, known, start)
            ready = int(reset[e-warm])
            assert (truth is None) == (ready < 0)
            ready = start+warm+ready+1 if ready >= 0 else -1
            peak, floor = truth if truth else (0, 0.)
            top = p["c"][peak-start] if peak else 0.
            buy = p["o"][e]
            if source != 2:
                assert times[0]+start == original[e][4] and start+n == original[e][5]
            rows.append([start+e, sid, int(source == 2), start+n, ready, peak, floor, buy, top,
                         *(start+j for j in times)])
            features.append(f)
            signals.append(decision)
        if i % 200 == 0:
            print("segments", i, len(rows), len(legs), flush=True)
    assert len(symbols) == 659 and len(legs) == 15027
    assert coverage == {k: [v[:2] for v in z] for k, z in life.read("coverage").items()}
    rec = np.asarray(rows)
    assert np.sum(rec[:, B] == 0) == 24684
    idx = np.lexsort((rec[:, S], rec[:, T]))
    np.savez(OUT/"sample.npz", rows=rec[idx], entry=np.asarray(features)[idx],
             decision=np.asarray(signals)[idx], legs=sorted(legs), symbols=symbols)
    print("prepared", len(rows), len(legs), flush=True)


def data():
    with np.load(OUT/"sample.npz", allow_pickle=False) as z:
        return tuple(z[k] for k in ("rows", "entry", "decision", "legs", "symbols"))


def settled(rows, symbols):
    times = rows[:, STD:].astype(int)
    valid = times < rows[:, LIMIT, None]
    prices = cap.market()
    sale = np.full(times.shape, np.nan)
    for sid, sym in enumerate(symbols):
        idx = np.flatnonzero(rows[:, S] == sid)
        if not len(idx):
            continue
        start, o, _, _ = prices[sym]
        assert np.allclose(o[rows[idx, T].astype(int)-start], rows[idx, BUY], rtol=1e-10, atol=0)
        i, j = np.where(valid[idx])
        sale[idx[i], j] = o[times[idx[i], j]-start]
    assert np.array_equal(np.isfinite(sale), valid)
    return times, sale, wins(rows, times, sale)


def wins(rows, times, sale):
    return ((rows[:, PEAK, None] > 0) & (np.abs(times-rows[:, PEAK, None]-1) <= 6)
            & (sale >= rows[:, FLOOR, None]) & (sale*(1-a.COST) > rows[:, BUY, None]*(1+a.COST)))


def resolved(rows, cut):
    return (rows[:, READY] >= 0) & (rows[:, READY] <= cut)


def trainable(rows, cut, win):
    ok = resolved(rows, cut)
    different = ((rows[:, B] == 0) & (rows[:, EASY] < rows[:, ADV])
                 & (rows[:, ADV] < np.minimum(rows[:, LIMIT], cut)) & (win[:, 1] != win[:, 2]))
    return ok, ok & different


def fit():
    from catboost import CatBoostClassifier

    rows, entry, decision, _, symbols = data()
    assert np.isfinite(entry).all() and np.isfinite(decision).all()
    assert entry.shape == (len(rows), len(FEATURES))
    assert np.all((rows[:, READY] == -1) | (rows[:, READY] > rows[:, T]))
    times, sale, win = settled(rows, symbols)
    early = rows[:, PEAK] > 0
    big = early & (rows[:, TOP] >= 1.30*rows[:, BUY])
    pred = np.full((3, len(rows)), -1.)
    tag = np.zeros(len(rows), bool)
    log = {}
    years = 2017+np.searchsorted(m.BOUND, rows[:, [T, EASY]], side="right")
    for year, cut in zip(m.YEARS, m.BOUND):
        ok, diff = trainable(rows, cut, win)
        log[year] = record = {}
        for i, (key, y) in enumerate(zip("ACD", (early, big, win[:, 2]))):
            exit_task = key == "D"
            train = diff if exit_task else ok
            test = years[:, int(exit_task)] == year
            if exit_task:
                test &= rows[:, EASY] < rows[:, ADV]
            count = np.bincount(y[train].astype(int), minlength=2)
            rec = record[key] = dict(n=train.sum(), positive=count[1], cutoff=cut)
            if train.sum() < (60 if exit_task else 500) or count.min() < (10 if exit_task else 20):
                continue
            ready = rows[train, READY]
            if exit_task:
                ready = np.maximum(ready, rows[train, ADV]+1)
            rec.update(last=int(ready.max()), prior=y[train].mean())
            assert rec["last"] <= cut
            if exit_task:
                model = r.fit_logit(decision[train], y[train].astype(float))
                pred[i, test] = r.predict(model, decision[test])
            else:
                model = CatBoostClassifier(iterations=120, depth=5, learning_rate=.06, l2_leaf_reg=5,
                                           random_seed=SEED, thread_count=3, allow_writing_files=False,
                                           verbose=False)
                model.fit(entry[train], y[train].astype(int))
                rec["importance"] = dict(zip(FEATURES, model.feature_importances_))
                if test.any():
                    pred[i, test] = model.predict_proba(entry[test])[:, 1]
                if key == "C":
                    rec["thresholds"] = {}
                    for b in (0, 1):
                        group = rows[:, B] == b
                        if (train & group).any():
                            q = float(np.quantile(model.predict_proba(entry[train & group])[:, 1], .75))
                            rec["thresholds"][b] = q
                            tag |= test & group & (pred[i] >= q)
        print(year, ok.sum(), diff.sum(), flush=True)
    scores = {}
    for i, (key, y) in enumerate(zip("AC", (early, big))):
        idx = (rows[:, T] >= m.BOUND[-1]) & resolved(rows, np.inf)
        assert np.all(pred[i, idx] >= 0)
        scores[key] = dict(n=idx.sum(), mean=pred[i, idx].mean(), frequency=y[idx].mean(),
                           brier=np.mean((pred[i, idx]-y[idx])**2),
                           prior_brier=np.mean((log[2024][key]["prior"]-y[idx])**2))
    save("fit", dict(years=log, late=scores, sample=a.digest(OUT/"sample.npz")))
    np.savez(OUT/"scores.npz", pred=pred, tag=tag, times=times, sale=sale, win=win)
    print(scores, flush=True)


def select(key, extra, score, tag):
    raw = ~extra if "B" not in key else np.ones(len(extra), bool)
    if "A" not in key and "C" not in key:
        return raw
    return raw & ((("A" in key) & (score >= .20)) | (("C" in key) & tag))


def policy(key, switch, tag):
    return 1 + (("D" in key) & (switch >= .50)).astype(int) + 2*(("E" in key) & tag)


def ratio(x, n):
    return float(x/n) if n else None


def median(x):
    return float(np.median(x)) if len(x) else None


def control(raw, chosen, known, early, bucket):
    # Exact expected counts under uniform sampling per month and source.
    size = int(bucket.max()+1)
    total = np.bincount(bucket[raw], minlength=size)
    count = np.bincount(bucket[chosen], minlength=size)
    assert np.all(total >= count)
    prob = count/np.maximum(total, 1)
    exp = prob[bucket[raw & early]].sum()
    n = prob[bucket[raw & known]].sum()
    return dict(random_precision=ratio(exp, n), random_early=exp, random_known=n,
                exchangeable=count[count < total].sum())


def precision_draws(weights, month, stream, known, early):
    def counts(mask):
        return weights @ np.bincount(month[mask & stream], minlength=weights.shape[1])
    n = counts(known)
    return counts(early)/np.where(n, n, np.nan)


def entries(mask, known, early, ids, growth, trends, base):
    hits = mask & early
    keys = set(ids[hits])
    n = (mask & known).sum()
    out = dict(signals=mask.sum(), known=n, unknown=mask.sum()-n, early=hits.sum(),
               false=n-hits.sum(), precision=ratio(hits.sum(), n), unique=len(keys),
               duplicates=hits.sum()-len(keys), trends=trends, coverage=ratio(len(keys), trends),
               new=len(keys-base), lost=len(base-keys), retained=ratio(len(keys & base), len(base)))
    for q in (30, 60):
        yes = hits & (growth >= 1+q/100)
        out["hits"+str(q)] = yes.sum()
        out["unique"+str(q)] = len(set(ids[yes]))
        out["rate"+str(q)] = ratio(yes.sum(), n)
    return out


def outcomes(chosen, early, ids, growth, net, fraction, hit, ref_frac, ref_hit):
    sold = chosen & np.isfinite(net)
    common = sold & early & np.isfinite(ref_frac)
    cycles = set(ids[chosen & hit])
    ref = set(ids[chosen & ref_hit])
    big = common & (growth >= 1.30)
    return dict(sold=sold.sum(), mean=net[sold].mean() if sold.any() else None,
                median=median(net[sold]), cycles=len(cycles), cycles_new=len(cycles-ref),
                cycles_lost=len(ref-cycles), common=common.sum(), capture=median(fraction[common]),
                reference=median(ref_frac[common]), capture30=median(fraction[big]),
                reference30=median(ref_frac[big]), cycles30=len(set(ids[big & hit])),
                cycles60=len(set(ids[common & (growth >= 1.60) & hit])))


def csvfile(name, records):
    with (OUT/(name+".csv")).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def window(lo, hi, rows, legs, symbols, scores, design):
    pred, tag, times, sale, win = scores
    ix = np.flatnonzero((rows[:, T] >= lo) & (rows[:, T] < hi))
    x = rows[ix]
    extra = x[:, B] == 1
    active = resolved(x, hi)
    early = active & (x[:, PEAK] > 0)
    ids = (x[:, S]*1000000+x[:, PEAK]).astype(int)
    growth = x[:, TOP]/x[:, BUY]
    eligible = legs[(legs[:, 3] >= lo) & (legs[:, 4] <= hi)]
    all_ids = set(eligible[:, 0]*1000000+eligible[:, 2])
    assert set(ids[early]) <= all_ids and len(all_ids) == len(eligible)
    orig = ~extra
    base = set(ids[orig & early])
    old = set(ids[orig & early & (times[ix, 0] < hi) & np.isfinite(sale[ix, 0])])
    month = (x[:, T].astype('int64')*a.STEP).astype('datetime64[ms]').astype('datetime64[M]').astype(int)
    month -= month.min()
    bucket = month*2+extra
    n = month.max()+1
    weights = np.random.default_rng(SEED).multinomial(n, np.ones(n)/n, size=5000)
    ref = precision_draws(weights, month, orig, active, early)
    cache, results, by_group = {}, {}, {}
    executed = np.where(times[ix] < hi, sale[ix], np.nan)
    net = executed/x[:, BUY, None]*((1-a.COST)/(1+a.COST))-1
    fraction = (executed-x[:, BUY, None])/np.where(early, x[:, TOP]-x[:, BUY], np.nan)[:, None]
    success = win[ix] & early[:, None] & np.isfinite(executed)
    def cycle_ids(j):
        return set(ids[orig & success[:, j]])
    first, later = cycle_ids(1), cycle_ids(2)
    delta = dict(old_count=len(old), prior_missed=len(all_ids-old), entry_only=len(base-old),
                 common=len(first & later), simple_only=len(first-later), crest_only=len(later-first),
                 recovered_by_B=len(set(ids[early & extra])-base), still_missed=len(all_ids-set(ids[early])))
    for lab, j, target in (("simple", 1, first-later), ("crest", 2, later-first)):
        idx = np.flatnonzero(orig & success[:, j] & np.isin(ids, list(target)))
        _, unique = np.unique(ids[idx], return_index=True)
        idx = idx[unique]
        delta[lab] = dict(n=len(idx), above30=(growth[idx] >= 1.30).sum(),
                          growth=median(growth[idx]-1), hours=median((times[ix[idx], 2]-times[ix[idx], 1])*4),
                          switches=(pred[2, ix[idx]] >= .5).sum())
    group = np.isin(symbols[x[:, S].astype(int)], list(design))
    for key in r.KEYS:
        entry = "".join(k for k in key if k in "ABC")
        if entry not in cache:
            mask = select(entry, extra, pred[0, ix], tag[ix])
            raw = select("B" if "B" in entry else "", extra, pred[0, ix], tag[ix])
            metrics = entries(mask, active, early, ids, growth, len(eligible), base)
            metrics.update(control(raw, mask, active, early, bucket))
            diff = precision_draws(weights, month, mask, active, early)-ref
            valid = diff[np.isfinite(diff)]
            metrics["low"], metrics["high"] = (np.quantile(valid, [.025, .975]) if len(valid) else (None, None))
            cache[entry] = mask, metrics
            by_group[entry or "simple"] = {}
            for label, cohort in (("design", group), ("external", ~group)):
                q = mask & active & cohort
                by_group[entry or "simple"][label] = dict(
                    known=q.sum(), early=(q & early).sum(), precision=ratio((q & early).sum(), q.sum()),
                    unique=len(set(ids[q & early])))
        mask, metrics = cache[entry]
        pol = policy(key, pred[2, ix], tag[ix])
        def evaluate(col):
            sel = (np.arange(len(ix)), col)
            return outcomes(mask, early, ids, growth, net[sel], fraction[sel], success[sel],
                            fraction[:, 1], success[:, 1])
        if not key:
            for label, col in (("P6", 0), ("crest", 2)):
                results[label] = dict(**metrics, **evaluate(col))
        results[key or "simple"] = dict(**metrics, **evaluate(pol))
    assert len(results) == 34
    return dict(arms=results, overlap=delta, groups=by_group)


def gate(arms, key):
    source = "".join(k for k in key if k in "ABC")
    q, ref, simple = arms[key], arms["simple"], arms[source or "simple"]
    entry = exit_ok = None
    if source == "B":
        entry = q["unique"] > ref["unique"] and q["precision"] >= ref["precision"]
    elif source:
        entry = (q["known"] >= 100 and q["precision"] >= .20
                 and q["precision"] > max(ref["precision"], q["random_precision"])
                 and q["unique"] >= .9*ref["unique"])
    if "D" in key or "E" in key:
        exit_ok = (q["cycles"] > simple["cycles"] and q["common"] > 0
                   and q["capture"] >= q["reference"])
    return dict(entry=entry, exit=exit_ok, passed=all(v for v in (entry, exit_ok) if v is not None))


def fixed_returns(rows, symbols, bars):
    prices = cap.market()
    result = np.full(len(rows), np.nan)
    target = rows[:, T].astype(int)+bars
    for sid, sym in enumerate(symbols):
        idx = np.flatnonzero((rows[:, S] == sid) & (target < rows[:, LIMIT]))
        if idx.size:
            start, o, _, _ = prices[sym]
            result[idx] = o[target[idx]-start]/rows[idx, BUY]*(1-a.COST)/(1+a.COST)-1
    assert np.array_equal(np.isfinite(result), target < rows[:, LIMIT])
    return result


def diagnostics(rows, features, symbols, scores, periods, legs):
    # Exploratory only. Never used in selection, training or any gate.
    pred, tag = scores[:2]
    sid = rows[:, S].astype(int)
    extra = rows[:, B] == 1
    raw = ~extra
    ids = (sid*1000000+rows[:, PEAK]).astype(int)
    month = (rows[:, T].astype("int64")*a.STEP).astype("datetime64[ms]").astype("datetime64[M]").astype(int)
    strata = np.column_stack([month, features[:, 1], np.floor(features[:, FEATURES.index("remaining")]*2),
                              np.floor(features[:, FEATURES.index("sd")]/.025)])
    _, bucket = np.unique(strata, axis=0, return_inverse=True)
    bucket = bucket.ravel()
    returns = {d: fixed_returns(rows, symbols, d*6) for d in (4, 7)}
    result = {}
    pairs = []
    streams = {key or "P6": select(key, extra, pred[0], tag)
               for key in ("", "A", "B", "C", "AB", "AC", "BC", "ABC")}
    indices = [np.flatnonzero(sid == i) for i in range(len(symbols))]
    for name, (lo, hi) in periods.items():
        active = (rows[:, T] >= lo) & (rows[:, T] < hi)
        known = active & resolved(rows, hi)
        early = known & (rows[:, PEAK] > 0)
        base = active & raw
        selected = base & (pred[0] >= .20)
        result[name] = d = dict(matched=control(base, selected, known, early, bucket))
        for k, mask in [("P6", base), ("A", selected), ("excluded", base & ~selected),
                        ("extra_A", active & extra & (pred[0] >= .20)),
                        ("C", base & tag), ("ABC", active & ((pred[0] >= .20) | tag))]:
            d[k] = detail = dict(known=(known & mask).sum(), early=(early & mask).sum())
            for days, ret in returns.items():
                idx = mask & np.isfinite(ret) & (rows[:, T]+6*days < hi)
                detail[days] = dict(n=idx.sum(), unknown=mask.sum()-idx.sum(), positive=(ret[idx] > 0).sum(),
                                    median=median(ret[idx]), mean=ret[idx].mean() if idx.any() else None)
        for i, sym in enumerate(symbols):
            rec = dict(period=name, symbol=sym,
                       trends=np.sum((legs[:, 0] == i) & (legs[:, 3] >= lo) & (legs[:, 4] <= hi)))
            local = indices[i][active[indices[i]]]
            for label, mask in streams.items():
                idx = local[mask[local]]
                rec[label+"_signals"] = len(idx)
                rec[label+"_known"] = known[idx].sum()
                rec[label+"_early"] = early[idx].sum()
                rec[label+"_unique"] = len(set(ids[idx[early[idx]]]))
            pairs.append(rec)
    csvfile("pairs", pairs)
    save("diagnostics", result)


def replay():
    assert a.digest(OUT/"sample.npz") == read("fit")["sample"]
    rows, features, _, legs, symbols = data()
    with np.load(OUT/"scores.npz", allow_pickle=False) as z:
        scores = tuple(z[k] for k in ("pred", "tag", "times", "sale", "win"))
    design = {sym for sym, v in s.read("manifest", w.OUT)["sources"].items() if v["design"]}
    end = int(rows[:, LIMIT].max())
    cut = m.BOUND[-1]
    last = int(np.datetime64("2026-01-01", "ms").astype(int)/a.STEP)
    periods = dict(full=(0, end), discovery=(0, cut), validation=(cut, last),
                   test=(last, end), continuous=(cut, end))
    report = {}
    matrix = []
    for name, (lo, hi) in periods.items():
        out = window(lo, hi, rows, legs, symbols, scores, design)
        report[name] = out
        save(name, out)
        for key, rec in out["arms"].items():
            matrix.append(dict(period=name, rule=key, **rec))
        print(name, out["overlap"], flush=True)
    full = report["full"]["arms"]
    assert [full[k]["cycles"] for k in ("P6", "simple", "crest")] == [701, 1033, 1060]
    checks = {key: {name: gate(report[name]["arms"], key) for name in ("validation", "test")}
              for key in r.KEYS if key}
    passed = [key for key, record in checks.items() if all(v["passed"] for v in record.values())]
    save("gates", dict(passed=passed, checks=checks))
    csvfile("matrix", matrix)
    diagnostics(rows, features, symbols, scores, periods, legs)
    pred, tag, times, sale, win = scores
    with (OUT/"signals.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["symbol", "utc", "source", "score_A", "score_C", "flag_C", "early",
                         "remaining_gain_if_early", "score_D_at_zone", *POLS])
        for i, row in enumerate(rows):
            writer.writerow([symbols[int(row[S])], a.iso(int(row[T])*a.STEP), "B" if row[B] else "P6",
                             *[v if v >= 0 else "" for v in pred[:2, i]], int(tag[i]),
                             int(row[PEAK] > 0) if row[READY] >= 0 else "",
                             row[TOP]/row[BUY]-1 if row[PEAK] else "",
                             pred[2, i] if pred[2, i] >= 0 else "",
                             *[v/row[BUY]*(1-a.COST)/(1+a.COST)-1 if np.isfinite(v) else ""
                               for v in sale[i]]])
    print("passed", passed, flush=True)


if __name__ == "__main__":
    prepare()
    fit()
    replay()
