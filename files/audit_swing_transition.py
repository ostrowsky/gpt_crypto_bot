"""Offline ablation of early transitions and multi-horizon forecasts."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import sys

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_swing_refinement as r
from audit_swing_refinement import a, m, s, w

OUT = a.ROOT / ".runtime/swing_transition_20261217"
HORIZONS = (18, 30, 60)
PERIODS = ("continuous", "validation", "test", "discovery")


def save(name, value):
    (OUT/(name+".json")).write_text(json.dumps(value, default=np.generic.item, allow_nan=False), encoding="utf8")


def read(name):
    return s.read(name, OUT)


def inputs():
    info = s.read("inputs")
    assert a.digest(w.OUT/"bars.npz") == info["bars"] and a.digest(s.OUT/"volume.npz") == info["volume"]
    for name, digest in s.read("proposals").items():
        assert a.digest(w.OUT/(name+".json")) == digest
    with np.load(w.OUT/"bars.npz", allow_pickle=False) as b:
        common = s.market({k: b[k] for k in b.files})
        coin = b["BTCUSDT"]
        btc = np.full(len(common), np.nan)
        btc[coin[:, 0].astype(int)//a.STEP] = coin[:, 4]
    return common, btc


def detect(before, today, dd, change, compression, lows, support, daily, multi, btc):
    flags = (before < 0 and today > 0 and dd <= -1 and change > 0,
             compression < 1 and lows > 0 and support > .5,
             daily >= .5 and multi > 0 and today > btc and btc <= 0)
    return sum(1 << i for i, ok in enumerate(flags) if ok)


def entry(p, e, common, btc):
    # Decision at open e, market returns include only close e-1.
    t = p["t"][e-1]
    base = r.entry_features(p, e)
    sd = base[0]
    c, h, l, v = (p[k][e-43:e] for k in ("c", "h", "l", "v"))
    before = np.log(c[-7]/c[-25])/sd
    change = (common[t, 0]-common[t-6, 0])/sd
    spread = (h-l)/c
    compression = spread[-13:-1].mean()/max(1e-10, spread[:-13].mean())
    lows = np.log(l[-7:-1].min()/l[-13:-7].min())/sd
    top = 2*c[-13:-1] > h[-13:-1]+l[-13:-1]
    support = v[-13:-1][top].sum()/max(1e-10, v[-13:-1].sum())
    daily, multi = common[t]/sd
    coin1, coin3 = np.log(btc[t]/btc[[t-6, t-18]])/sd
    lead = base[2]-daily
    excess = np.log(c[-1]/c[-19])/sd-np.maximum(multi, coin3)
    flag = detect(before, base[2], base[-1], change, compression, lows, support, lead, excess, coin1)
    return flag, np.r_[base, before, change, compression, lows, support, lead, excess, coin1]


def targets(p, e, end):
    return [float(p["c"][e+n-1] >= p["o"][e]*np.exp(p["sd"][e-1])) if e+n <= end else np.nan
            for n in HORIZONS]


def armed(p, e, due, end):
    # due is the reference exit open. No labels enter the features.
    buy, sd = p["o"][e], p["sd"][e-1]
    c = p["c"]
    peak = buy
    peak_momentum = 0.
    threshold = buy*max(1.06, np.exp(3*sd))
    for j in range(e, min(due, end-1)):
        if c[j] >= peak:
            peak = c[j]
            peak_momentum = np.log(c[j]/c[j-6])/sd
        if peak < threshold:
            continue
        impulse = np.log(c[j]/c[j-6])/sd
        accel = impulse-np.log(c[j-6]/c[j-12])/sd
        loc = (c[j]-p["l"][j])/max(1e-12, p["h"][j]-p["l"][j])
        up = p["v"][j-11:j+1]*(c[j-11:j+1] > p["o"][j-11:j+1])
        flow = np.log((1+up[6:].sum())/(1+up[:6].sum()))
        features = [accel, loc, flow, impulse-peak_momentum, np.log(peak/buy)/sd,
                    np.log(c[j]/peak)/sd, np.log1p(j-e)]
        yield j+1, peak, features


def train():
    OUT.mkdir(exist_ok=True)
    common, btc = inputs()
    rows = defaultdict(list)
    for order in s.proposals("external", "full"):
        rows[order[2]].append(order)
    starts, stops = [], []
    with (np.load(w.OUT/"bars.npz", allow_pickle=False) as b, np.load(m.OUT/"context.npz") as ctx,
          np.load(s.OUT/"volume.npz") as vol):
        for sym, group in rows.items():
            p = r.matrix(sym, b, ctx, vol)
            for t, _, _, _, x, bound, *_ in group:
                e = int(np.searchsorted(p["t"], t))
                end = e+bound-t
                assert p["t"][e] == t and p["t"][end-1] == bound-1
                _, features = entry(p, e, common, btc)
                starts.append([t, *targets(p, e, end), *features])
                for j, peak, feat in armed(p, e, e+x-t, end):
                    if j+12 <= end:
                        y = p["c"][j:j+12].max() >= peak*np.exp(.25*p["sd"][e-1])
                        stops.append([int(p["t"][j]), float(y), *feat])
    np.savez(OUT/"samples.npz", starts=starts, stops=stops)
    print("samples", len(starts), len(stops), flush=True)


def quality(model, rows, prior):
    test = rows[(rows[:, 0] >= m.BOUND[-1]) & np.isfinite(rows).all(1)]
    y = test[:, 1]
    pred = r.predict(model, test[:, 2:])
    return dict(n=len(y), hits=int(y.sum()), prior=prior, mean=pred.mean(),
                brier=np.mean((pred-y)**2), naive=np.mean((prior-y)**2))


def fit():
    with np.load(OUT/"samples.npz") as z:
        starts, stops = z["starts"], z["stops"]
    complete = starts[np.isfinite(starts).all(1)]
    models, log = [], {}
    for i, n in enumerate(HORIZONS):
        data = complete[:, [0, i+1, *range(4, complete.shape[1])]]
        fitted, stats = r.fit_samples(data, 60, 300)
        models.append(fitted)
        log[str(n//6)] = dict(train=stats, late=quality(fitted[2024][0], data, stats[2024]["prior"]))
    cutoffs = {}
    for year, boundary in zip(m.YEARS, m.BOUND):
        if all(year in model for model in models):
            x = complete[complete[:, 0]+60 <= boundary, 4:]
            cutoffs[year] = np.quantile(np.mean([r.predict(v[year][0], x) for v in models], axis=0), .75)
    exit_model, stats = r.fit_samples(stops, 12, 300)
    log["peak"] = dict(train=stats, late=quality(exit_model[2024][0], stops, stats[2024]["prior"]))
    log["cutoffs"] = cutoffs
    save("fit", log)
    print("fit", cutoffs, flush=True)
    return models, cutoffs, exit_model

def year_for(t):
    return 2017+int(np.searchsorted(m.BOUND, t, side="right"))


def admit(t, features, models, cutoffs):
    year = year_for(t)
    if year not in cutoffs or not np.isfinite(features).all():
        return False
    prob = np.mean([r.predict(model[year][0], features) for model in models])
    return bool(prob >= cutoffs[year])


def sell(p, e, due, end, models):
    for j, _, feat in armed(p, e, due, end):
        year = year_for(p["t"][j])
        if year in models and r.predict(models[year][0], np.array(feat)) < .35:
            return j
    return due


def requests(group, name, meta):
    if group == "external":
        for order in s.proposals(group, name):
            yield False, order
        return
    existing = set()
    for order in m.read("aw_"+name):
        existing.add((order[0], order[2]))
        yield True, order
    spans = [(lo, hi, {meta["syms"][j] for j in members})
             for lo, hi, members in meta["periods"][name]["spans"]]
    for t, rank, sym, _, x, end, *_ in s.proposals("design", name):
        if (t, sym) in existing:
            continue
        for lo, hi, members in spans:
            if lo <= t < hi and sym in members:
                limit = min(end, hi)
                assert limit == hi
                yield False, [t, 1000+rank, sym, min(x, limit), min(x, limit), limit, 0, 0, 0.]
                break


def prepare(group):
    models, cutoffs, exits = fit()
    common, btc = inputs()
    meta, limits = m.read("core"), m.read("limits")
    names = (*PERIODS, "full") if group == "external" else PERIODS
    results, jobs = {}, defaultdict(lambda: defaultdict(list))
    for name in names:
        results[name] = []
        for core, order in requests(group, name, meta):
            jobs[order[2]][order[0]].append((name, core, order))
    with (np.load(w.OUT/"bars.npz", allow_pickle=False) as b, np.load(m.OUT/"context.npz") as ctx,
          np.load(s.OUT/"volume.npz") as vol):
        for i, (sym, group_jobs) in enumerate(jobs.items()):
            p = r.matrix(sym, b, ctx, vol)
            gaps = np.r_[0, np.flatnonzero(np.diff(p["t"]) != 1)+1]
            cache = {}
            for t, items in group_jobs.items():
                e = int(np.searchsorted(p["t"], t))
                assert p["t"][e] == t
                start = gaps[np.searchsorted(gaps, e, side="right")-1]
                assert e >= start+43
                mask, features = entry(p, e, common, btc)
                keep = admit(t, features, models, cutoffs)
                sales = {}
                for name, core, order in items:
                    x, bound = order[4:6]
                    end = e+bound-t
                    assert p["t"][end-1] == bound-1
                    if (x, bound) not in sales:
                        sales[x, bound] = sell(p, e, e+x-t, end, exits)
                    lo = limits[group+"_"+name][0]
                    if group == "aw":
                        lo = next(l for l, h, _ in meta["periods"][name]["spans"] if l <= t < h)
                    left = max(start, int(np.searchsorted(p["t"], lo)))
                    if (left, end) not in cache:
                        warm = int(np.flatnonzero(np.isfinite(p["sd"][left:end]))[0])+left
                        cache[left, end] = m.labels(p, warm, end)
                    lookup, known = cache[left, end]
                    leg = lookup.get(e)
                    variants = []
                    for j in (e+x-t, sales[x, bound]):
                        at = j if j < end else None
                        grade = w.grade(p, e, at, at, leg, known)
                        peak = int(p["t"][leg[1]]) if grade > 0 else 0
                        variants.append([t, order[1], sym, t+j-e, t+j-e, bound, grade, peak, *order[8:]])
                    if group == "external":
                        assert variants[0] == order, (name, variants[0], order)
                    results[name].append([core, mask, keep, *variants])
            if i % 100 == 0:
                print(group, i, flush=True)
    for name, v in results.items():
        v.sort(key=lambda z: z[3][:3])
        save(group+"_"+name+"_inputs", v)

def select(rows, key, aw):
    required = sum(1 << i for i, ch in enumerate("ABC") if ch in key)
    return [row for row in rows if (row[0] or row[1] & required or (not aw and not required))
            and ("D" not in key or row[2])]


def strata(rows, months, idx):
    # Use one distinct cycle even if both strata have matching proposals.
    total, known, wins = Counter(), Counter(), Counter()
    for row in rows:
        e, _, sym, _, _, _, grade, peak = row[idx][:8]
        bucket = row[0], months[e]
        total[bucket] += 1
        known[bucket] += grade >= 0
        if grade == 3:
            wins[bucket, sym, peak] += 1
    return total, known, wins


def control(selected, months, counts):
    total, known, wins = counts
    draws = Counter((row[0], months[row[3][0]]) for row in selected)
    n = sum(d*known[k]/total[k] for k, d in draws.items())
    return s.expected_unique(total, draws, wins), n


def period(group, name, meta, panel, weights, curves, prices):
    aw = group == "aw"
    tag = group+"_"+name
    rows = read(tag+"_inputs")
    lo, hi = m.read("limits")[tag]
    reference = m.read("results")[group][name]
    months = (np.arange(hi+1)*a.STEP).astype("datetime64[ms]").astype("datetime64[M]").astype(int)
    controls = {j: strata(rows, months, j) for j in (3, 4)}
    arms = {}
    for key in r.KEYS:
        variant = key or "base"
        selected = select(rows, key, aw)
        idx = 4 if "E" in key else 3
        orders = [v[idx] for v in selected]
        expected, n = control(selected, months, controls[idx])
        if aw:
            port, fills, curve = m.adaptive(orders, meta, name, panel, weights)
            if name in ("discovery", "continuous"):
                curves[name, variant] = np.asarray(curve)
        else:
            port, fills, _ = m.fixed(orders, prices, lo, hi)
        port.update(w.score(fills))
        if not key:
            m.parity(port, reference["arms"]["E" if aw else "UP"]["portfolio"], False)
            baseline = fills
        if name == "continuous":
            save(tag+"_fills_"+variant, fills)
        arms[variant] = dict(w.score(orders), portfolio=port, random=a.ratio(expected, n),
                             expected=expected, expected_known=n, changed=sum(
                                 v[idx][4] < v[3][4] for v in selected), delta=r.compare(baseline, fills))
    mapping = {(v[3][0], v[3][2]): v[4][:8] for v in rows}
    assert len(mapping) == len(rows)
    alternative = [mapping[v[0], v[2]] for v in baseline]
    paired = dict(w.score(alternative), **r.compare(baseline, alternative),
                  changed=sum(v[4] < u[4] for v, u in zip(alternative, baseline)))
    out = {k: reference[k] for k in ("start", "end", "trends", "btc")}
    out.update(arms=arms, paired=paired)
    save(tag, out)
    print(tag, [(k, v["portfolio"]["full"]) for k, v in arms.items() if len(k) != 2], flush=True)
    return out


def verdict(results, key):
    if key == "base":
        return "reference"
    goal = economic = True
    for period_name in ("validation", "test"):
        window = results[period_name]
        row = window["arms"][key]
        base, p = window["arms"]["base"]["portfolio"], row["portfolio"]
        if min(p["known"], base["known"]) < 100 or row["random"] is None:
            return "unknown"
        goal &= p["full"] > base["full"] and p["precision"] > base["precision"]
        if key != "E":
            goal &= row["precision"] > row["random"]
        economic &= p["dd"] <= .25 and all(
            p[k] > max(0., base[k], window["btc"]) for k in ("net", "stress", "gap_loss"))
    return ("economic_shadow" if economic else "timing_only") if goal else "reject"


def replay(group):
    panel, weights, curves, prices = None, {}, {}, {}
    meta = m.read("core")
    if group == "aw":
        panel = m.aw_panel(meta)
    else:
        with np.load(w.OUT/"bars.npz", allow_pickle=False) as archive:
            for sym, row in s.read("manifest", w.OUT)["sources"].items():
                if row["design"]:
                    continue
                z = archive[sym]
                t = z[:, 0].astype(int)//a.STEP
                marks = np.full((2, t[-1]+1), np.nan)
                marks[:, t] = z[:, [1, 4]].T
                prices[sym] = marks[0], marks[1]
    names = PERIODS if group == "aw" else (*PERIODS, "full")
    data = {name: period(group, name, meta, panel, weights, curves, prices) for name in names}
    if group == "aw":
        full = m.chain(data, curves)
        for key, row in full["arms"].items():
            row["delta"] = dict(Counter(data["discovery"]["arms"][key]["delta"])+
                                Counter(data["continuous"]["arms"][key]["delta"]))
        data["full"] = full
    decisions = {k: verdict(data, k) for k in data["full"]["arms"]}
    save(group+"_results", data)
    save(group+"_decisions", decisions)
    save(group+"_code", {v.__name__: a.digest(Path(v.__file__)) for v in (a, r, s, w, m, sys.modules[__name__])})
    print(group, Counter(decisions.values()), flush=True)


def random_orders(rows, months, rng):
    # A diagnostic. Keep AW unchanged and sample extra UP proposals within month.
    fixed = []
    pool, counts = defaultdict(list), Counter()
    for core, flags, _, order, _ in rows:
        if core:
            fixed.append(order)
        else:
            mo = months[order[0]]
            pool[mo].append(order)
            counts[mo] += int(bool(flags & 1))
    for mo, values in pool.items():
        indices = rng.choice(len(values), counts[mo], replace=False)
        fixed.extend(values[j] for j in indices)
    return sorted(fixed, key=lambda v: v[:3])


def random_check():
    meta = m.read("core")
    panel = m.aw_panel(meta)
    hi = meta["periods"]["continuous"]["hi"]
    months = (np.arange(hi+1)*a.STEP).astype("datetime64[ms]").astype("datetime64[M]").astype(int)
    rng = np.random.default_rng(20261217)
    rows = read("aw_continuous_inputs")
    cache, outcomes = {}, []
    for iteration in range(60):
        orders = random_orders(rows, months, rng)
        port, fills, _ = m.adaptive(orders, meta, "continuous", panel, cache)
        outcomes.append(dict(w.score(fills), **port, proposals=len(orders)))
        if iteration % 15 == 0:
            print("control", iteration, flush=True)
    save("random", outcomes)


def supplemental(fills, quiet, turns):
    """Suppress new notices during higher-priority positions. No change to either clock."""
    result = {}
    for name, watches in (("turn", []), ("quiet", quiet), ("both", quiet)):
        prior = fills+watches
        extra = [] if name == "quiet" else r.notify(turns, prior)
        result[name] = dict(w.score(prior+extra), delta=r.compare(prior, prior+extra),
                            additional=w.score(extra))
    return result


def alert_check():
    # Post-replay diagnostic. Reuse the confirmed TRX stream from swing-refinement.
    meta = m.read("core")
    panel = m.aw_panel(meta)
    cache, out = {}, {}
    for name in PERIODS:
        rows = read("aw_"+name+"_inputs")
        core = [v[3] for v in rows if v[0]]
        turns = [v[3] for v in rows if not v[0] and v[1] & 1]
        _, fills, _ = m.adaptive(core, meta, name, panel, cache)
        quiet = r.notify([v[""] for _, v in r.read("priced_"+name)["quiet"]], fills)
        out[name] = supplemental(fills, quiet, turns)
        control = r.read(name)["arms"]["C"]["combined"]
        assert all(out[name]["quiet"][k] == v for k, v in control.items())
    save("alerts", out)


if __name__ == "__main__":
    train()
    for population in ("aw", "external"):
        prepare(population)
        replay(population)
    random_check()
    alert_check()
