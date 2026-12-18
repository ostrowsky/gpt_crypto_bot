"""Entry confirmation and timing on the frozen P6 and B archive."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_p6_value as v
from audit_p6_value import a, c, cap, e, m, s, w

OUT = a.ROOT / ".runtime/p6_timing_20261218"
LAGS = np.array([0, 1, 2, 3, 6])
KEYS = [k.translate(str.maketrans("EDUQS", "CRFMA")) for k in v.KEYS]
HEADS = ("early", "30_5", "30_10", "60_5", "60_10", "risk")
PRICE, RESET, PEAK, TOP, SALE, NET, HIT, WEEK, CONFIRM = range(9)


def save(name, obj):
    (OUT/(name+".json")).write_text(json.dumps(obj, allow_nan=False, default=np.generic.item), encoding="utf8")


def read(name):
    return s.read(name, OUT)


def simple(p, origin, i):
    # Same first-zone sale as p6-entry. No subsequent zone features needed.
    o, close, sd = p["o"], p["c"], p["sd"]
    end = len(close)
    stop = w.exits(p, i, end)[0]
    stop = end if stop is None else e.p6.refined(p, i, stop, end, .80)
    low = origin[i-1]
    buy, bottom = o[i], close[low]
    if buy < bottom:
        return stop
    k = low+int(np.argmax(close[low:i]))
    before = close[k]
    guard = buy*np.exp(-sd[i-1])
    due = stop
    for j in range(i, end-1):
        x = j+1
        if origin[j] != low:
            return x if x > stop else stop
        if close[j] > close[k]:
            k = j
        mature = e.crest.observed(bottom, sd[low], k-low, close[k], before, buy)
        if mature and close[j] >= bottom+.8*(close[k]-bottom) and close[j]*(1-a.COST) > buy*(1+a.COST):
            return x
        if x == stop:
            if mature or close[j] <= guard:
                return stop
            guard = max(guard, close[j]*np.exp(-sd[i-1]))
            due = min(stop+42, end)
        elif x > stop and (x >= due or close[j] <= guard or (mature and close[j] < bottom+.90*(close[k]-bottom))):
            return x
    return due


def barriers(rel, sd):
    assert rel.shape[1] == 84 and np.isfinite(rel).all()
    best = []
    for level in (.95, .90):
        alive = np.minimum.accumulate(rel, axis=1) > level
        best.append(np.where(alive, rel, 0.).max(1))
    log = np.log(rel)/sd[:, None]
    risk = ((log <= -1.5) & (np.maximum.accumulate(log, axis=1) < 2.)).any(1)
    return np.column_stack([*(b >= k for k in (1.30, 1.60) for b in best), risk])


def confirmation(close, buy, sd):
    return (close[-1] > buy and close[-1] >= close[-2] and close[1:].min() > buy*np.exp(-sd))


def features(p, i, watch, low, src, market):
    close, sd, vol = p["c"], p["sd"], p["v"]
    j = i-1
    price, scale = close[j], sd[j]
    before = close[low:i].max()
    peak = np.log(before/close[low])
    rise = np.log(price/close[low])
    need = max(np.log1p(.08), 4*sd[low], 3*peak)
    stamp = int(p["t"][i])
    btc = market[stamp-19:stamp]
    missing = not np.isfinite(btc).all()
    day = np.log(price/close[j-6])
    excess = day-np.log(btc[-1]/btc[-7]) if not missing else 0.
    since = close[watch-1:i]
    change = np.log(price/p["o"][watch])/sd[watch-1] if i > watch else 0.
    fall = np.log(price/since.max())/sd[watch-1]
    return [src == 2, src == 1, scale, p["atr"][j]/price, np.log1p(j-low), rise/scale,
            peak/scale, (need-rise)/scale, (peak-rise)/scale, day/scale, excess/scale, missing,
            *(np.log(price/close[j-n])/scale for n in (1, 3, 18, 42)),
            np.log((1+vol[i-6:i].sum())/(1+vol[i-12:i-6].sum())),
            (p["h"][j]-p["l"][j])/price/scale, i-watch, change, fall,
            np.log(price/since.min())/sd[watch-1]]


def outcome(p, origin, i, watch, lookup, known, reset, warm):
    start = int(p["t"][0])
    buy, close = p["o"][i], p["c"]
    confirm = i > watch and confirmation(close[watch-1:i], p["o"][watch], p["sd"][watch-1])
    x = simple(p, origin, i)
    truth = cap.label(p, i, lookup, known, start)
    ready = int(reset[i-warm])
    assert (truth is None) == (ready < 0)
    ready = start+warm+ready+1 if ready >= 0 else -1
    peak = truth[0] if truth else 0
    top = close[peak-start] if peak else 0.
    factor = (1-a.COST)/(1+a.COST)
    sold = x < len(close)
    sale = p["o"][x] if sold else None
    grade = cap.grade(truth, x+start, start+len(close), buy, sale)[0]
    net = sale/buy*factor-1 if sold else np.nan
    week = p["o"][i+42]/buy*factor-1 if i+42 < len(close) else np.nan
    return [buy, ready, peak, top, start+x, net, grade == 3, week, confirm]


def prepare():
    OUT.mkdir(exist_ok=True)
    (rows, f, _, legs, symbols), prev = c.samples()
    ref = c.read("inputs")
    assert a.digest(w.OUT/"bars.npz") == ref["bars"] and a.digest(s.OUT/"volume.npz") == ref["volume"]
    assert len(symbols) == 659 and len(rows) == 79540 and len(legs) == 15027
    with np.load(w.OUT/"bars.npz", allow_pickle=False) as z:
        bars = z["BTCUSDT"]
        clock = (bars[:, 0]//a.STEP).astype(int)
        market = np.full(clock[-1]+1, np.nan)
        market[clock] = bars[:, 4]
    times = rows[:, e.T, None].astype(int)+LAGS
    slots = times < rows[:, e.LIMIT, None]
    desc = np.full((*slots.shape, 9), np.nan)
    x = np.full((*slots.shape, 22), np.nan)
    races = np.full((*slots.shape, 5), np.nan)
    by_symbol = {k: np.flatnonzero(rows[:, e.S] == j) for j, k in enumerate(symbols)}
    source = np.where(rows[:, e.B], 2, 1-f[:, 1]).astype(int)
    seen = set()
    for seg, (sym, p, warm) in enumerate(e.life.segments()):
        seen.add(sym)
        start, n = int(p["t"][0]), len(p["t"])
        idx = by_symbol[sym]
        idx = idx[rows[idx, e.LIMIT] == start+n]
        if not len(idx):
            continue
        close, sd = p["c"], p["sd"]
        origin = e.crest.origins(close, sd, warm)
        lookup, known = m.labels(p, warm, n)
        reset = e.life.resolution(close[warm:], sd[warm:])
        for row in idx:
            watch = int(rows[row, e.T])-start
            for k, lag in enumerate(LAGS):
                i = watch+int(lag)
                if i >= n:
                    break
                x[row, k] = features(p, i, watch, origin[i-1], source[row], market)
                desc[row, k] = outcome(p, origin, i, watch, lookup, known, reset, warm)
        r, j = np.where(times[idx]+84 <= start+n)
        points = times[idx[r], j]-start
        path = close[points[:, None]+np.arange(84)]/p["o"][points, None]
        races[idx[r], j] = barriers(path, sd[points-1])
        assert np.array_equal(desc[idx, 0, SALE], rows[idx, e.EASY])
        if seg % 250 == 0:
            print("segments", seg, flush=True)
    assert seen == set(symbols) and np.array_equal(np.isfinite(x).all(2), slots)
    for out, orig in ((PRICE, e.BUY), (RESET, e.READY), (PEAK, e.PEAK), (TOP, e.TOP), (SALE, e.EASY)):
        assert np.array_equal(desc[:, 0, out], rows[:, orig])
    assert np.array_equal(desc[:, 0, HIT], prev["hits"])
    assert np.array_equal(np.isfinite(races).all(2), times+84 <= rows[:, e.LIMIT, None])
    np.savez(OUT/"sample.npz", x=x, desc=desc, races=races, times=times, slots=slots,
             source=source, sid=rows[:, e.S].astype(int), symbols=symbols, legs=legs)
    save("inputs", dict(**ref, timing=a.digest(OUT/"sample.npz"), counts=slots.sum(0).tolist()))
    print("prepared", slots.sum(0), flush=True)


def sample():
    assert a.digest(OUT/"sample.npz") == read("inputs")["timing"]
    with np.load(OUT/"sample.npz", allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


RANKS = ("", "C", "R", "CR", "M", "CM", "RM", "CRM")


def scores(raw, past):
    def rank(values):
        if not np.isfinite(values).all():
            return np.full(len(values), np.nan)
        return v.percentile(values[past], values)
    h = rank(raw[:, 0])
    conditional = sum(rank(raw[:, j]) for j in range(1, 5))/4
    risk = rank(-raw[:, 5])
    return [rank(s) for s in (h, h+conditional, h+risk, h+conditional+risk)]


def classify(x, target, eligible):
    train = target[eligible]
    if len(train) < 400:
        return np.full(len(x), np.nan), "missing"
    assert np.isfinite(train).all()
    if min(train.sum(), len(train)-train.sum()) < 15:
        return np.full(len(x), train.mean()), "prior"
    model = e.r.fit_logit(x[eligible], train)
    return e.r.predict(model, x), "fit"


def fit():
    d = sample()
    rows, k = np.where(d["slots"])
    t = d["times"][rows, k]
    x = d["x"][rows, k]
    sd = x[:, 2]
    reset = d["desc"][rows, k, RESET]
    y = np.column_stack([d["desc"][rows, k, PEAK] > 0, d["races"][rows, k]])
    subgroup = d["source"][rows]*len(LAGS)+k
    years = 2017+np.searchsorted(m.BOUND, t, side="right")
    ranks = np.full((len(RANKS), *d["slots"].shape), np.nan)
    fast = np.zeros(d["slots"].shape, bool)
    log = {}
    for year, cut in zip(m.YEARS, m.BOUND):
        past = t < cut
        test = years == year
        assert not (past & test).any()
        threshold = np.median(sd[past & (k == 0)])
        fast[rows[test], k[test]] = sd[test] >= threshold
        log[year] = record = dict(cutoff=cut, threshold=threshold)
        for mode, mask in (("pooled", past | test), ("slow", sd < threshold), ("fast", sd >= threshold)):
            idx = np.flatnonzero(mask & (past | test))
            train_x = x[idx]
            pred = np.empty((len(idx), len(HEADS)))
            record[mode] = heads = {}
            for j, head in enumerate(HEADS):
                ready = reset[idx] if j == 0 else t[idx]+84
                ok = (ready >= 0) & (ready <= cut) & np.isfinite(y[idx, j])
                assert np.all(t[idx[ok]] < cut)
                pred[:, j], status = classify(train_x, y[idx, j], ok)
                heads[head] = dict(n=ok.sum(), hits=y[idx[ok], j].sum(), last=ready[ok].max(initial=-1),
                                   status=status)
            for group in np.unique(subgroup[idx]):
                local = subgroup[idx] == group
                which = idx[local]
                prior = past[which]
                if not prior.any() or prior.all():
                    continue
                future = which[~prior]
                for offset, score in enumerate(scores(pred[local], prior)):
                    j = offset+(4 if mode != "pooled" else 0)
                    ranks[j, rows[future], k[future]] = score[~prior]
        print(year, threshold, record["pooled"]["early"]["n"], flush=True)
        save("training", log)
    assert np.isfinite(ranks[:, rows[years == 2024], k[years == 2024]]).all()
    np.savez(OUT/"ranks.npz", ranks=ranks, fast=fast)


def first_true(mask):
    return np.where(mask.any(1), mask.argmax(1), -1)


def decide(rank, valid, confirm, fixed=False, adaptive=False):
    # Clock positions only. No eventual sale, peak or later observation
    # influences which of the chronological acceptances fires first.
    accept = valid.copy()
    if adaptive:
        accept &= rank >= 2/3
        accept[:, 0] &= rank[:, 0] >= 5/6
    else:
        accept &= rank[:, :1] >= 2/3
        if not fixed:
            accept[:, 1:] = False
    if fixed:
        accept[:, 0] = False
        accept &= confirm
    return first_true(accept)


def strategies(d, ranks):
    valid = d["slots"]
    confirm = d["desc"][:, :, CONFIRM] == 1
    plans = {"raw": np.zeros(len(valid), int)}
    for key in KEYS:
        which = "".join(k for k in key if k in "CRM")
        plans[key or "H"] = decide(ranks[RANKS.index(which)], valid, confirm, "F" in key, "A" in key)
    for j in range(1, len(LAGS)):
        for prefix, active in (("raw", np.ones(len(valid), bool)), ("H", plans["H"] >= 0)):
            eligible = active & valid[:, j]
            plans[prefix+"_wait"+str(LAGS[j]*4)] = np.where(eligible, j, -1)
            plans[prefix+"_confirm"+str(LAGS[j]*4)] = np.where(eligible & confirm[:, j], j, -1)
    return plans


def clock_masks(desc, times, slots, hi):
    active = slots & (times < hi)
    known = active & (desc[:, :, RESET] >= 0) & (desc[:, :, RESET] <= hi)
    early = known & (desc[:, :, PEAK] > 0)
    sold = active & (desc[:, :, SALE] < hi) & np.isfinite(desc[:, :, NET])
    week = active & (times+42 < hi) & np.isfinite(desc[:, :, WEEK])
    return active, known, early, sold, week


def matched(bucket, eligible, known, early, sold, net, size):
    def counts(weights):
        return np.bincount(bucket[eligible], weights=weights[eligible], minlength=size)
    total = np.maximum(1, counts(eligible))
    return np.stack([counts(wt)/total for wt in (known, early, sold, np.where(sold, net, 0.))], axis=1)


def difference(weights, monthly_sum, monthly_count):
    n = weights@monthly_count
    return (weights@monthly_sum)/np.where(n, n, np.nan)


def window(d, plans, ranks, fast, lo, hi):
    t = d["times"][:, 0]
    ix = np.flatnonzero((t >= lo) & (t < hi))
    x = d["desc"][ix]
    times = d["times"][ix]
    source = d["source"][ix]
    active, known, early, sold, week = clock_masks(x, times, d["slots"][ix], hi)
    net = x[:, :, NET]
    ids = d["sid"][ix, None]*1000000+np.nan_to_num(x[:, :, PEAK]).astype(int)
    growth = x[:, :, TOP]/x[:, :, PRICE]
    legs = d["legs"]
    trends = int(((legs[:, 3] >= lo) & (legs[:, 4] <= hi)).sum())
    base = (source != 2) & early[:, 0]
    ref_keys = set(ids[base, 0])
    ref_big = set(ids[base & (growth[:, 0] >= 1.30), 0])
    mth = (t[ix]*a.STEP).astype("datetime64[ms]").astype("datetime64[M]").astype(int)
    mth -= mth.min()
    n = int(mth.max()+1)
    samples = np.random.default_rng(e.SEED).multinomial(n, np.ones(n)/n, size=5000).astype(float)
    ref = v.draws(((source != 2) & sold[:, 0]).astype(float), mth, np.where(sold[:, 0], net[:, 0], 0.), samples)
    # A stratum is defined by watch month, source subtype and actual checkpoint.
    bucket = (3*mth[:, None]+source[:, None])*len(LAGS)+np.arange(len(LAGS))
    size = n*3*len(LAGS)
    expected = matched(bucket, active, known, early, sold, net, size)
    result = {}
    for label, pool in c.groups(source == 2).items():
        result[label] = arms = {}
        for rule, plan in plans.items():
            k = plan[ix]
            selected = np.flatnonzero(pool & (k >= 0))
            idx = selected[active[selected, k[selected]]]
            col = k[idx]
            sel = (idx, col)
            ind = np.ones(len(idx), bool)
            y, ok, z = early[sel], sold[sel], known[sel]
            q = e.entries(ind, z, y, ids[sel], growth[sel], trends, ref_keys)
            cycles = y & ok & (x[sel][:, HIT] == 1)
            q.update(watches=pool.sum(), no24h=(pool & ~active[:, -1]).sum(),
                     censored_entry=len(selected)-len(idx), fast=fast[ix[idx], col].sum(),
                     cycles=len(set(ids[sel][cycles])), cycle_signals=cycles.sum(),
                     cycles30=len(set(ids[sel][cycles & (growth[sel] >= 1.30)])),
                     common30=len(set(ids[sel][y & (growth[sel] >= 1.30)]) & ref_big))
            for j, lag in enumerate(LAGS):
                q["at"+str(lag*4)] = (col == j).sum()
            model = "".join(k for k in rule if k in "CRM") if rule in KEYS else ""
            initial = ranks[RANKS.index(model), ix, 0]
            q["promoted"] = ((initial[idx] < 2/3) & (col > 0)).sum()
            q["initial_missing"] = 0 if rule.startswith("raw") else (pool & ~np.isfinite(initial)).sum()
            r = net[sel]
            bad = z & ~y & ok
            win = y & ok
            b = x[sel][win]
            cap_ratio = ((1+r[win])*(1+a.COST)/(1-a.COST)-1)/(b[:, TOP]/b[:, PRICE]-1)
            seven = x[sel][week[sel], WEEK]
            q.update(sold=ok.sum(), pending=(~ok).sum(), mean=v.mean(r[ok]), median=e.median(r[ok]),
                     early_sold=win.sum(), early_mean=v.mean(r[win]), non_early_sold=bad.sum(),
                     non_early_mean=v.mean(r[bad]), non_early_loss=(r[bad] < 0).sum(),
                     wins30=(r[ok] >= .30).sum(), profitable=(r[ok] > 0).sum(), capture=e.median(cap_ratio),
                     available7=len(seven), mean7=v.mean(seven), positive7=(seven > 0).sum())
            pair = sold[idx, 0] & ok
            same = z & known[idx, 0]
            q.update(paired=pair.sum(), immediate=v.mean(net[idx[pair], 0]), delayed=v.mean(r[pair]),
                     same_known=same.sum(), early_lost=(same & ~y & early[idx, 0]).sum(),
                     early_gained=(same & y & ~early[idx, 0]).sum(),
                     earlier_count=(early[idx, 0] & same).sum(),
                     paired_median_move=e.median(x[sel][:, PRICE]/x[idx, 0, PRICE]-1))
            counts = np.bincount(bucket[sel], minlength=size)
            by_month = (expected*counts[:, None]).reshape(n, -1, 4).sum(1)
            ck, ce, cn, cr = by_month.sum(0)
            q.update(control_known=ck, control_early=ce, control_precision=v.ratio(ce, ck),
                     control_sold=cn, control_mean=v.ratio(cr, cn))
            random = difference(samples, by_month[:, 3], by_month[:, 2])
            draws = v.draws(ok.astype(float), mth[idx], np.where(ok, r, 0.), samples)
            q["p6_low"], q["p6_high"] = v.interval(draws-ref)
            q["control_low"], q["control_high"] = v.interval(draws-random)
            arms[rule] = q
    return result


def sequential(arms):
    parent = "H"
    steps = []
    for step in "CRFMA":
        key = parent.replace("H", "")+step
        prev, q = arms[parent], arms[key]
        retain = (q["mean"] > prev["mean"] and q["precision"] > prev["precision"]
                  and q["unique30"] >= .90*prev["unique30"])
        steps.append(dict(parent=parent, rule=key, retain=retain))
        if retain:
            parent = key
    return dict(retained=parent, steps=steps)


def gate(q, ref):
    tests = v.gate(q, ref)
    tests["precision"] = q["precision"] is not None and q["precision"] > ref["precision"]
    tests["passed"] = tests["passed"] and tests["precision"]
    return tests


def export_csv(name, records):
    with (OUT/(name+".csv")).open("w", encoding="utf-8-sig", newline="") as h:
        writer = csv.DictWriter(h, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def export_details(d, plans, retained):
    sid, x = d["sid"], d["desc"]
    legs, source = d["legs"], d["source"]
    pairs = []
    rules = list(dict.fromkeys(["raw", "H", *"CRFMA", retained, "CRFMA"]))
    for j, symbol in enumerate(d["symbols"]):
        matches = np.flatnonzero(sid == j)
        for name, mask in c.groups(source[matches] == 2).items():
            local = matches[mask]
            q = dict(symbol=symbol, source=name, watches=len(local), trends=(legs[:, 0] == j).sum())
            for key in rules:
                idx = local[plans[key][local] >= 0]
                values = x[idx, plans[key][idx]]
                early = values[:, PEAK] > 0
                sold = np.isfinite(values[:, NET])
                fields = dict(signals=len(idx), known=(values[:, RESET] >= 0).sum(), early=early.sum(),
                              unique=len(set(values[early, PEAK])), sold=sold.sum(), mean=v.mean(values[sold, NET]),
                              cycles=len(set(values[values[:, HIT] == 1, PEAK])))
                q.update({key+"_"+k: value for k, value in fields.items()})
            pairs.append(q)
    export_csv("pairs", pairs)
    with (OUT/"signals.csv").open("w", encoding="utf-8-sig", newline="") as h:
        writer = csv.writer(h)
        writer.writerow(["symbol", "watch_utc", "source", "subtype", *[k+"_hours" for k in plans],
                         *[f"actual_{lag*4}h_{col}" for lag in LAGS for col in ("early", "net", "cycle")]])
        stamps = {t: a.iso(int(t)*a.STEP) for t in np.unique(d["times"][:, 0])}
        for i, t in enumerate(d["times"][:, 0]):
            values = []
            for k, row in enumerate(x[i]):
                known = row[RESET] >= 0
                sold = np.isfinite(row[NET])
                values.extend([int(row[PEAK] > 0) if known else "", row[NET] if sold else "",
                               int(row[HIT]) if sold and known else ""])
            writer.writerow([d["symbols"][sid[i]], stamps[t], "B" if source[i] == 2 else "P6", source[i],
                             *[int(4*LAGS[plan[i]]) if plan[i] >= 0 else "" for plan in plans.values()], *values])


def periods():
    cut = m.BOUND[-1]
    end = np.inf
    last = int(np.datetime64("2026-01-01", "ms").astype(int)/a.STEP)
    return dict(full=(0, end), discovery=(0, cut), validation=(cut, last),
                test=(last, end), continuous=(cut, end))


def sensitivity(d, plans, ranks, retained):
    """Descriptive checks after selection. Do not change any policy."""
    x, times = d["desc"], d["times"]
    source = d["source"]
    t = times[:, 0]
    year = (t*a.STEP).astype("datetime64[ms]").astype("datetime64[Y]").astype(int)+1970
    rows = []
    rules = dict.fromkeys(["raw", "H", "F", "A", retained, "CRFMA", "raw_confirm8", "raw_wait8"])
    for label, pool in c.groups(source == 2).items():
        for key in rules:
            col = plans[key]
            for period, period_mask in (("all", t > 0), ("late", year >= 2024),
                                        ("2024", year == 2024), ("2025", year == 2025), ("2026", year == 2026)):
                mask = pool & period_mask & (col >= 0)
                cohorts = {"all": mask}
                if period == "late" and key == "A":
                    cohorts.update({"at"+str(lag*4): mask & (col == j) for j, lag in enumerate(LAGS)})
                    cohorts["promoted"] = mask & (col > 0) & (ranks[0, :, 0] < 2/3)
                for cohort, chosen in cohorts.items():
                    idx = np.flatnonzero(chosen)
                    sel = (idx, col[idx])
                    stamp = d["sid"][idx]*1000000+times[sel]
                    u = x[sel]
                    net = np.sort(u[np.isfinite(u[:, NET]), NET])
                    hits = u[:, PEAK] > 0
                    peaks = d["sid"][idx]*1000000+u[:, PEAK]
                    # Only 0->4, 4->8 and 8->12 are exact 4h steps in the grid.
                    j = idx[col[idx] < 3]
                    now = x[j, col[j], NET]
                    later = x[j, col[j]+1, NET]
                    paired = np.isfinite(now) & np.isfinite(later)
                    rows.append(dict(source=label, rule=key, period=period, cohort=cohort,
                                     signals=len(idx), duplicate_opens=len(idx)-len(np.unique(stamp)),
                                     known=(u[:, RESET] >= 0).sum(), early=hits.sum(),
                                     unique=len(np.unique(peaks[hits])),
                                     cycles=len(np.unique(peaks[u[:, HIT] == 1])),
                                     sold=len(net), mean=v.mean(net), median=e.median(net),
                                     without_top5=v.mean(net[:-5]), wins30=(net >= .30).sum(),
                                     delay_pairs=paired.sum(), original=v.mean(now[paired]),
                                     plus4h=v.mean(later[paired])))
    export_csv("sensitivity", rows)


def replay():
    d = sample()
    with np.load(OUT/"ranks.npz", allow_pickle=False) as z:
        ranks, fast = z["ranks"], z["fast"]
    plans = strategies(d, ranks)
    assert len(plans) == 49
    matrix, report = [], {}
    for period, (lo, hi) in periods().items():
        result = window(d, plans, ranks, fast, lo, hi)
        prior = v.read(period)
        for source, arms in result.items():
            for key, q in arms.items():
                assert q["signals"] == sum(q["at"+str(lag*4)] for lag in LAGS)
                assert q["known"]+q["unknown"] == q["signals"] == q["sold"]+q["pending"]
                matrix.append(dict(period=period, source=source, rule=key, **q))
            for field in ("known", "early", "unique", "cycles", "sold", "unique30", "unique60"):
                assert arms["raw"][field] == prior[source]["raw"][field], (source, period, field)
            assert np.isclose(arms["raw"]["mean"], prior[source]["raw"]["mean"])
        save(period, result)
        report[period] = result
        print(period, result["union"]["CRFMA"]["mean"], flush=True)
    assert len(matrix) == 735
    path = sequential(report["discovery"]["union"])
    checks = {key or "H": {period: gate(report[period]["union"][key or "H"], report[period]["P6"]["raw"])
                           for period in c.LATE} for key in KEYS}
    passed = [k for k, pair in checks.items() if all(q["passed"] for q in pair.values())]
    save("gates", dict(sequence=path, checks=checks, passed=passed))
    print("passed", passed, path, flush=True)
    export_csv("matrix", matrix)
    sensitivity(d, plans, ranks, path["retained"])
    export_details(d, plans, path["retained"])


if __name__ == "__main__":
    prepare()
    fit()
    replay()
