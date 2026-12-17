"""Frozen UP clocks across the combined universe. See swing-lifecycle.md."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import sys

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_swing_transition as u
from audit_swing_transition import a, m, r, s, w

OUT = a.ROOT / ".runtime/swing_lifecycle_20261217"
PERIODS = ("full", "continuous", "validation", "test", "discovery")
DAYS = (1, 2, 3, 5)
PARAMS = ((5., .80), (4., .80), (3., .92), (3.5, .88))


def save(name, obj):
    (OUT/(name+".json")).write_text(json.dumps(obj, default=np.generic.item, allow_nan=False), encoding="utf8")


def read(name):
    return s.read(name, OUT)


def candidates(name):
    rows = defaultdict(list)
    for group in ("design", "external"):
        for v in s.proposals(group, name):
            rows[v[2]].append(v)
    return rows


def segments():
    with (np.load(w.OUT/"bars.npz", allow_pickle=False) as b, np.load(m.OUT/"context.npz") as ctx,
          np.load(s.OUT/"volume.npz") as volume):
        for sym in b.files:
            p = r.matrix(sym, b, ctx, volume)
            for ix in np.split(np.arange(len(p["t"])), np.flatnonzero(np.diff(p["t"]) != 1)+1):
                if len(ix) < 366:
                    continue
                valid = np.flatnonzero(np.isfinite(p["sd"][ix]))
                if len(valid) < 2:
                    continue
                seg = {k: v[ix] for k, v in p.items()}
                seg["state"] = m.state(seg["c"], seg["sd"])
                yield sym, seg, int(valid[0])


def resolution(c, sd):
    """First bar at which each entry is at or before the last reset low."""
    low = peak = 0
    resolved = np.full(len(c), -1, int)
    resolved[0] = 0
    log = np.log(c)
    for j in range(1, len(c)):
        if log[j] > log[peak]:
            peak = j
        if log[peak]-log[j] >= 2.5*sd[low] or log[j] <= log[low]:
            resolved[low+1:j+1] = j
            low = peak = j
    return resolved


def post_entry(p, e, features):
    move = np.log(p["c"][e:e+3]/p["o"][e])/p["sd"][e-1]
    return [*features, move[-1], move.max(), move.min()]


def sustained(p, e):
    days = p["c"][e+5:e+24:6]
    return int(days[-1] >= p["o"][e]*np.exp(p["sd"][e-1]) and np.sum(days > p["o"][e]) >= 3)


def count_states(p, warm, sums):
    for k, days in enumerate(DAYS):
        n = days*6
        if warm+n >= len(p["c"]):
            continue
        c = p["c"][warm:]
        future = a.windows(c[1:], n)
        positive = (c[n:] > c[:-n]) & (future.min(1) >= c[:-n]*np.exp(-p["sd"][warm:-n]))
        # Bucket by first boundary after the final outcome bar.
        y = np.searchsorted(m.BOUND, p["t"][warm+n:], side="right")
        bins = y*96+p["state"][warm:-n]
        for j, weights in enumerate((None, positive)):
            sums[k, :, j] += np.bincount(bins, weights=weights, minlength=8*96).reshape(8, 96)


def train():
    OUT.mkdir(exist_ok=True)
    info = s.read("inputs")
    assert a.digest(w.OUT/"bars.npz") == info["bars"] and a.digest(s.OUT/"volume.npz") == info["volume"]
    for name, digest in s.read("proposals").items():
        assert a.digest(w.OUT/(name+".json")) == digest
    rows = candidates("full")
    stats = defaultdict(list)
    samples, cycles = [], []
    sums = np.zeros((4, 8, 2, 96))
    for sym, p, warm in segments():
        t, c = p["t"], p["c"]
        origin, end = int(t[0]), int(t[-1])+1
        count_states(p, warm, sums)
        sd = p["sd"][warm:]
        legs, known = a.swings(c[warm:], sd)
        resolved = resolution(c[warm:], sd)
        assert np.flatnonzero(resolved >= 0)[-1] == known
        stats[sym].append([origin+warm, end, len(legs)])
        for stamp, rank, _, _, sale, bound, grade, _ in rows.get(sym, []):
            if not origin <= stamp < end:
                continue
            e = stamp-origin
            assert e > warm and bound == end
            features = r.entry_features(p, e)
            if e+24 <= len(c):
                samples.append([stamp, sustained(p, e), *post_entry(p, e, features)])
            if grade >= 0:
                j = resolved[e-warm]
                assert j >= 0 and sale < end
                ready = max(sale+1, origin+warm+j+1)
                cycles.append([ready, int(grade == 3), *features, int(rank == 0), stamp])
    assert len(stats) == 659 and sum(v[2] for z in stats.values() for v in z) == 15027
    assert len(cycles) == sum(v[6] >= 0 for z in rows.values() for v in z)
    save("coverage", stats)
    np.savez(OUT/"samples.npz", samples=samples, cycles=cycles, states=sums)
    print("training", len(stats), len(samples), len(cycles), flush=True)


def fit():
    with np.load(OUT/"samples.npz") as z:
        samples, cycles, sums = z["samples"], z["cycles"], z["states"]
    models, evidence = {}, {}
    for key, data, lead, late in (("A", samples, 24, samples[:, 0] >= m.BOUND[-1]),
                                  ("E", cycles[:, :-1], 0, cycles[:, -1] >= m.BOUND[-1])):
        fitted, stats = r.fit_samples(data, lead, 300)
        models[key] = {}
        for year, (model, _) in fitted.items():
            v = stats[year]
            x = data[data[:, 0]+lead <= v["cutoff"], 2:]
            cut = v["prior"] if key == "A" else np.quantile(r.predict(model, x), .75)
            models[key][year] = model, cut
            v["cut"] = cut
        evidence[key] = dict(train=stats, late=u.quality(fitted[2024][0], data[late], stats[2024]["prior"]))
    probs = np.zeros((8, 96), dtype=int)
    evidence["C"] = {}
    for k, days in enumerate(DAYS):
        for j, (count, hits) in enumerate(sums[k, :-1].cumsum(0), 1):
            if count.sum() < 10000:
                continue
            prior = hits.sum()/count.sum()
            pred = (hits+100*prior)/(count+100)
            probs[j] += pred <= prior-.05
            if j == 7:
                n, y = sums[k, -1]
                def brier(v):
                    return (y*(1-v)**2+(n-y)*v**2).sum()/n.sum()
                evidence["C"][days] = dict(n=int(n.sum()), hits=int(y.sum()), prior=prior,
                                           brier=brier(pred), naive=brier(prior))
    save("fit", evidence)
    return models, probs

def confirmed(p, e):
    c = p["c"][e:e+3]
    return bool(c[-1] > p["o"][e] and np.sum(c > p["o"][e]) >= 2 and p["l"][e+2] > p["l"][e])


def family(features):
    if features[0] <= .03:
        return 0
    if features[-1] <= -3:
        return 1
    return 2 if features[2] >= 1 else 3


def forecast(models, stamp, features):
    year = u.year_for(stamp)
    if year not in models:
        return -1., False
    model, cutoff = models[year]
    score = float(r.predict(model, np.asarray(features)))
    return score, score >= cutoff


def sales(p, e, features, models, weak):
    # Each offset is the first executable open. Length denotes an unresolved exit.
    end = len(p["c"])
    a_stop = c_stop = end
    if e+3 < end:
        score, keep = forecast(models, p["t"][e+3], post_entry(p, e, features))
        if score >= 0 and not keep:
            a_stop = e+3
    price, sd = p["o"][e], p["sd"][e-1]
    armed, trial = price*max(1.08, np.exp(4*sd)), price*np.exp(2*sd)
    peak = price
    params = ((4., .85), PARAMS[family(features)])
    floors = [price-k*p["atr"][e-1] for k, _ in params]
    due = [end, end]
    for j in range(e, end-1):
        c = p["c"][j]
        peak = max(peak, c)
        if c_stop == end and peak >= trial and weak[j]:
            c_stop = j+1
        for i, (k, fraction) in enumerate(params):
            if due[i] != end:
                continue
            floors[i] = max(floors[i], peak-k*p["atr"][j])
            if peak >= armed:
                floors[i] = max(floors[i], price+fraction*(peak-price))
            if c < floors[i]:
                due[i] = j+1
        if max(due) < end:
            break
    return [min(due[i >> 2], a_stop if i & 1 else end, c_stop if i & 2 else end)
            for i in range(8)]


def grade_paths(p, e, exits, limit, lookup, known):
    leg = lookup.get(e)
    outcomes = {}
    for j in set(exits):
        x = j if j < limit else None
        grade = w.grade(p, e, x, x, leg, known)
        peak = int(p["t"][leg[1]]) if grade > 0 else 0
        outcomes[j] = (min(j, limit)-e, grade, peak)
    return [outcomes[j] for j in exits]


def prepare():
    models, probabilities = fit()
    limits = m.read("limits")
    rows = defaultdict(lambda: defaultdict(list))
    result = {name: [] for name in PERIODS}
    for name in PERIODS:
        for sym, orders in candidates(name).items():
            for order in orders:
                rows[sym][order[0]].append((name, order))
    for i, (sym, p, warm) in enumerate(segments()):
        times = p["t"]
        origin = int(times[0])
        weak = probabilities[np.searchsorted(m.BOUND, times+1, side="right"), p["state"].astype(int)] >= 3
        cache = {}
        for t, items in rows[sym].items():
            if not origin <= t <= times[-1]:
                continue
            e = t-origin
            feat = r.entry_features(p, e)
            rank = items[0][1][1]
            score, keep = forecast(models["E"], t, [*feat, int(rank == 0)])
            paths = sales(p, e, feat, models["A"], weak)
            later = None
            if e+3 < len(times):
                later = sales(p, e+3, r.entry_features(p, e+3), models["A"], weak)
            for name, order in items:
                assert rank == order[1]
                end = order[5]-origin
                assert end <= len(times)
                if name not in cache:
                    left = max(warm, limits["design_"+name][0]-origin)
                    cache[name] = m.labels(p, left, end)
                lookup, known = cache[name]
                immediate = grade_paths(p, e, paths, end, lookup, known)
                assert immediate[0] == (order[4]-t, *order[6:]), (name, sym, order, immediate[0])
                delayed = None
                if later and e+3 < end:
                    delayed = grade_paths(p, e+3, later, end, lookup, known)
                result[name].append([t, rank, sym, order[5], score, keep,
                                     bool(delayed and confirmed(p, e)), immediate, delayed])
        if i % 100 == 0:
            print("priced", i, flush=True)
    for name, values in result.items():
        assert len(values) == sum(map(len, candidates(name).values()))
        values.sort(key=lambda v: v[:3])
        save("paths_"+name, values)
        print(name, len(values), flush=True)

def orders_for(rows, key):
    delay = 3 if "B" in key else 0
    path = sum(1 << j for j, k in enumerate("ACD") if k in key)
    pool, chosen = [], []
    for t, rank, sym, end, score, keep, ok, early, late in rows:
        if delay and late is None:
            continue
        elapsed, grade, peak = (late if delay else early)[path]
        e = t+delay
        ticket = (e, (-score, rank) if "E" in key else rank, sym, e+elapsed, e+elapsed, end, grade, peak)
        pool.append(ticket)
        if (not delay or ok) and ("E" not in key or keep):
            chosen.append(ticket)
    return pool, sorted(chosen, key=lambda v: v[:3])


def universe():
    all_pairs = read("coverage")
    prices = {}
    with np.load(w.OUT/"bars.npz", allow_pickle=False) as bars:
        for sym in all_pairs:
            z = bars[sym]
            t = z[:, 0].astype(int)//a.STEP
            marks = np.full((2, t[-1]+1), np.nan)
            marks[:, t] = z[:, [1, 4]].T
            prices[sym] = marks[0], marks[1]
    return prices


def window(name, prices):
    rows = read("paths_"+name)
    info = s.read("results", w.OUT)
    lo, hi = m.read("limits")["design_"+name]
    refs = [info[k][name] for k in ("design", "external")]
    trends, pairs = (sum(h[k] for h in refs) for k in ("trends", "pairs"))
    months = (np.arange(hi+1)*a.STEP).astype("datetime64[ms]").astype("datetime64[M]").astype(int)
    arms = {}
    for key in r.KEYS:
        variant = key or "base"
        pool, chosen = orders_for(rows, key)
        expected, n = r.control(pool, chosen, months)
        port, fills, _ = m.fixed(chosen, prices, lo, hi)
        port.update(w.score(fills))
        if not key:
            base = fills
            for field, value in w.score(chosen).items():
                if field != "precision":
                    assert value == sum(v["arms"]["UP"][field] for v in refs)
        row = dict(w.score(chosen), portfolio=port, random=a.ratio(expected, n),
                   expected=expected, expected_known=n, delta=r.compare(base, fills),
                   observed=len(pool), symbols=len({v[2] for v in chosen}),
                   funded=len({v[2] for v in fills}))
        arms[variant] = row
        save("fills_"+name+"_"+variant, fills)
        if len(key) <= 1 or key == "ABCDE":
            print(name, variant, port["known"], port["early"], port["full"], round(port["net"], 4), flush=True)
    out = dict(start=a.iso(lo*a.STEP), end=a.iso(hi*a.STEP), trends=trends, pairs=pairs,
               btc=refs[0]["btc"], arms=arms)
    save(name, out)
    return out


def verdict(results, key):
    if key == "base":
        return "reference"
    goal = economic = True
    for name in ("validation", "test"):
        window_data = results[name]
        row = window_data["arms"][key]
        p, base = row["portfolio"], window_data["arms"]["base"]["portfolio"]
        if min(p["known"], base["known"]) < 100 or row["random"] is None:
            return "unknown"
        goal &= p["full"] > base["full"] and p["precision"] > base["precision"]
        if "B" in key or "E" in key:
            goal &= row["precision"] > row["random"]
        economic &= p["dd"] <= .25 and all(
            p[k] > max(0., base[k], window_data["btc"]) for k in ("net", "stress", "gap_loss"))
    return ("economic_shadow" if economic else "timing_only") if goal else "reject"


def replay(names=PERIODS):
    prices = universe()
    for name in names:
        window(name, prices)


def summarize():
    results = {name: read(name) for name in PERIODS}
    decisions = {k: verdict(results, k) for k in results["full"]["arms"]}
    save("decisions", decisions)
    save("code", {v.__name__: a.digest(Path(v.__file__)) for v in (a, r, s, w, m, u, sys.modules[__name__])})
    print(Counter(decisions.values()))


if __name__ == "__main__":
    train()
    prepare()
    replay()
    summarize()
