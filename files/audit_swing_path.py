"""Offline swing-path factorial. See docs/specs/swing-path.md."""
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import json
import sys

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_swing_selection as s
from audit_swing_selection import w, a
from audit_swing_coverage import d, f

OUT = a.ROOT / ".runtime/swing_path_20261217"
KEYS = ["".join(v) for n in range(5) for v in combinations("ABCD", n)]
FILTERS = [k for k in KEYS if k and "D" not in k]
YEARS = range(2018, 2025)
BOUND = [a.ms(str(y)+"-01-01")//a.STEP for y in YEARS]


def save(name, data):
    (OUT/(name+".json")).write_text(json.dumps(data, allow_nan=False, default=np.generic.item), encoding="utf8")


def read(name):
    return s.read(name, OUT)


def prepare_core():
    OUT.mkdir(exist_ok=True)
    p, cohort, periods = d.c.load()
    inputs = s.read("inputs", d.OUT)
    assert inputs["sources"] == p["sources"]
    for name, digest in inputs["cache"].items():
        assert a.digest(d.c.OUT/name) == digest
    origin = int(p["t"][0])//a.STEP
    meta = {}
    for name, lo, hi in periods:
        spans = f.blocks(p, lo, hi, cohort)
        eligible = np.zeros_like(p["c"], bool)
        ends = {}
        for left, right, members in spans:
            eligible[left:right, sorted(members)] = True
            ends.update(dict.fromkeys(range(left, right), right))
        stream = d.core(p, name, eligible, hi)
        out = []
        for e in sorted(stream):
            end = ends[e]
            for rank, (col, x, margin) in enumerate(stream[e]):
                at = x if x is not None and x < end else end
                out.append([e+origin, rank, p["syms"][col], at+origin, at+origin,
                            end+origin, 0, 0, margin])
        meta[name] = dict(lo=lo+origin, hi=hi+origin,
                          spans=[[l+origin, h+origin, sorted(v)] for l, h, v in spans])
        save("aw_"+name, out)
        print(name, len(out), flush=True)
    save("core", dict(periods=meta, origin=origin, syms=p["syms"],
                      cohort=[p["syms"][v] for v in sorted(cohort)]))


def state(c, sd):
    # State t uses no observations after t.
    ret = np.log(c[18:]/c[12:-6])/sd[18:]
    slow = np.log(c[18:]/c[:-18])/sd[18:]
    high = a.windows(c, 12).max(axis=1)[7:]
    drop = np.log(c[18:]/high)/sd[18:]
    out = np.zeros(len(c), int)
    cuts = [-1., 0., 1.]
    out[18:] = (((np.searchsorted(cuts, ret)*4+np.searchsorted(cuts, slow))*3 +
                np.searchsorted([-1., -.25], drop))*2 + (c[18:] > c[17:-1]))
    return out


def stop(close, price, sd, entry, end, prob):
    peak = price
    upper, lower = price*np.exp(2*sd), price*np.exp(-sd)
    for j in range(entry, end-1):
        peak = max(peak, close[j])
        if prob[j] <= .45 and (peak >= upper or close[j] <= lower):
            return j+1
    return None


def fit_states():
    info = s.read("inputs")
    assert a.digest(w.OUT/"bars.npz") == info["bars"]
    assert a.digest(s.OUT/"volume.npz") == info["volume"]
    sources = s.read("manifest", w.OUT)["sources"]
    sums = np.zeros((len(YEARS), 2, 96))
    context = {}
    with np.load(w.OUT/"bars.npz", allow_pickle=False) as bars:
        for i, sym in enumerate(bars.files):
            raw = bars[sym]
            times = raw[:, 0].astype(int)//a.STEP
            arr = np.full((len(raw), 3), np.nan)
            for ix in np.split(np.arange(len(raw)), np.flatnonzero(np.diff(times) != 1)+1):
                if len(ix) < 366:
                    continue
                t, _, h, l, c = raw[ix].T
                p = a.indicators(t.astype(int), c, h, l)
                sd = p["sd"]
                bins = state(c, sd)
                arr[ix] = np.column_stack((sd, p["atr"], bins))
                if sources[sym]["design"]:
                    continue
                valid = np.isfinite(sd[:-6])
                for j, cutoff in enumerate(BOUND):
                    mask = valid & (times[ix[6:]] < cutoff)
                    if mask.any():
                        key = bins[:-6][mask]
                        sums[j, 0] += np.bincount(key, minlength=96)
                        sums[j, 1] += np.bincount(key, weights=(c[6:] > c[:-6])[mask], minlength=96)
            context[sym] = arr
            if i % 200 == 0:
                print("context", i, flush=True)
    np.savez(OUT/"context.npz", **context)
    save("states", dict(samples=sums[:, 0].sum(axis=1).tolist(),
                        probabilities=((sums[:, 1]+50)/(sums[:, 0]+100)).tolist()))


def advance(p, e):
    """Two days ending a full day before the execution clock."""
    v, c = p["v"], p["c"]
    j = e-6
    tr = p["tr"][j-42:j]
    squeeze = np.log((tr[:30].mean()+1e-10)/(tr[30:].mean()+1e-10))
    vol = v[j-12:j].reshape(2, 6)
    green = (np.diff(c[j-13:j]) > 0).reshape(2, 6)
    total = vol.sum(axis=1)
    if min(total) <= 0:
        return [squeeze, np.nan, np.nan]
    share = (vol*green).sum(axis=1)/total
    return [squeeze, np.log(total[1]/total[0]), share[1]-share[0]]


def targets(p, e):
    if e+42 > len(p["c"]):
        return [np.nan]*3
    z = np.log(p["c"][e:e+42]/p["o"][e])/p["sd"][e-1]
    sustained = (z[5:30:6] > 0).sum() >= 3 and z[29] >= 1 and z[:30].min() >= -1.5
    return [int(sustained), np.clip(z.max(), 0, 8), np.clip(-z.min(), 0, 8)]


def proposals(tag):
    if tag.startswith("aw_"):
        return read(tag)
    return s.proposals(*tag.split("_"))


def labels(p, lo, hi):
    left = max(int(np.argmax(np.isfinite(p["sd"]))), lo)
    legs, known = a.swings(p["c"][left:hi], p["sd"][left:hi])
    return {j: (left+b, left+top, left+third) for b, top, third in legs
            for j in range(left+b+1, left+third+1)}, known+left


def collect():
    core = read("core")
    result = s.read("results", w.OUT)
    limits = {"aw_"+k: (v["lo"], v["hi"]) for k, v in core["periods"].items()}
    for g in ("external", "design"):
        for key, v in result[g].items():
            limits[g+"_"+key] = (a.ms(v["start"])//a.STEP, a.ms(v["end"])//a.STEP)
    state_prob = np.array(read("states")["probabilities"])
    hashes = s.read("proposals")
    with (np.load(w.OUT/"bars.npz", allow_pickle=False) as bars,
          np.load(OUT/"context.npz", allow_pickle=False) as ctx,
          np.load(s.OUT/"volume.npz", allow_pickle=False) as vol):
        for group in ("aw", "external", "design"):
            tables, groups = {}, defaultdict(lambda: defaultdict(list))
            for tag in limits:
                if not tag.startswith(group+"_"):
                    continue
                if group != "aw":
                    assert a.digest(w.OUT/(tag+".json")) == hashes[tag]
                orders = proposals(tag)
                tables[tag] = np.full((len(orders), 27), np.nan)
                for ix, row in enumerate(orders):
                    groups[row[2]][row[0]].append((tag, ix, row))
            for num, (sym, points) in enumerate(groups.items()):
                raw, context, volume = bars[sym], ctx[sym], vol[sym]
                times = raw[:, 0].astype(int)//a.STEP
                for ids in np.split(np.arange(len(times)), np.flatnonzero(np.diff(times) != 1)+1):
                    first, last = int(times[ids[0]]), int(times[ids[-1]])
                    jobs = [(k-first, v) for k, v in points.items() if first <= k <= last]
                    if not jobs:
                        continue
                    _, o, h, l, c = raw[ids].T
                    sd, atr, cells = context[ids].T
                    prev = np.r_[c[0], c[:-1]]
                    p = dict(c=c, o=o, h=h, l=l, sd=sd, atr=atr, v=volume[ids],
                             tr=(np.maximum(h, prev)-np.minimum(l, prev))/prev)
                    yr = np.searchsorted(BOUND, times[ids]+1, side="right")-1
                    prob = state_prob[yr, cells.astype(int)]
                    prob[yr < 0] = .5
                    lab = {}
                    for e, items in jobs:
                        assert e >= 85 and np.isfinite(sd[e-1])
                        features = [*advance(p, e), *s.features(p, e, np.zeros(2))[3:], *targets(p, e)]
                        end = min(len(c), max(row[4] for _, _, row in items)-first+1)
                        dynamic = stop(c, o[e], sd[e-1], e, end, prob)
                        warn = s.warning(p, e, end) if group == "aw" else None
                        for tag, ix, row in items:
                            x, grade, peak = row[4], row[6], row[7]
                            out = []
                            for change in (None, dynamic, warn):
                                if (change is None or change+first >= x) and (group != "aw" or out):
                                    out.extend(out[:3] if out else [x, grade, peak])
                                    continue
                                if tag not in lab:
                                    lo, hi = limits[tag]
                                    lab[tag] = labels(p, max(0, lo-first), min(len(c), hi-first))
                                lookup, known = lab[tag]
                                leg = lookup.get(e)
                                due = min(change+first, x) if change is not None else x
                                at = due-first if due < row[5] else None
                                g = w.grade(p, e, at, at, leg, known)
                                out.extend([due, g, first+leg[1] if g > 0 else 0])
                            tables[tag][ix] = [*features, *out]
                if num % 150 == 0:
                    print(group, num, flush=True)
            for tag, table in tables.items():
                assert np.isfinite(table[:, 3:15]).all() and np.isfinite(table[:, 18:]).all(), tag
                np.save(OUT/(tag+".npy"), table)
    save("limits", limits)


def fit():
    from catboost import CatBoostRegressor
    limits = read("limits")
    tables, dates, parts = [], [], {}
    for tag in limits:
        arr = np.load(OUT/(tag+".npy"), allow_pickle=False)
        parts[tag] = slice(len(dates), len(dates)+len(arr))
        dates.extend(v[0] for v in proposals(tag))
        tables.append(arr)
    x, t = np.vstack(tables), np.asarray(dates)
    old = np.load(s.OUT/"external_full.npy", allow_pickle=False)
    with np.load(s.OUT/"external_full.npz", allow_pickle=False) as z:
        prev = z["scores"][:, s.SELECT.index("D")]
    tr = parts["external_full"]
    np.testing.assert_allclose(x[tr, 3:15], old[:, 3:15], atol=1e-10)
    scores = np.full((len(x), len(FILTERS)+1), np.nan)
    predictions = np.full((len(x), 6), np.nan)
    log = {}
    for i, year in enumerate(YEARS):
        cutoff = BOUND[i]
        local = np.flatnonzero(s.training(t[tr], old, cutoff))
        if len(local) < 500:
            continue
        train = local+tr.start
        assert np.isfinite(x[train, 15:18]).all()
        test = np.flatnonzero((t >= cutoff) & (t < (BOUND[i+1] if year < 2024 else t.max()+1)))
        both = np.r_[train, test]
        params = dict(iterations=100, learning_rate=.06, depth=4, random_seed=17,
                      thread_count=3, verbose=False, allow_writing_files=False, loss_function="MultiRMSE")
        model = CatBoostRegressor(**params).fit(x[train, :15], x[train, 15:18])
        pred = model.predict(x[both, :15], thread_count=3)
        pred[:, 0] = np.clip(pred[:, 0], 0, 1)
        pred[:, 1:] = np.clip(pred[:, 1:], 0, 8)
        n = len(train)
        predictions[test, :3] = pred[n:]
        predictions[test, 3:] = x[train, 15:18].mean(axis=0)
        inputs = x[both, :3]
        early = np.column_stack([s.percentile(v, v[:n]) for v in inputs.T]).mean(axis=1)
        values = np.column_stack((early, pred[:, 0], pred[:, 1]/(1+pred[:, 2])))
        ranks = np.column_stack([s.percentile(v, v[:n]) for v in values.T])
        cuts = {}
        for j, key in enumerate(FILTERS):
            avg = s.composite(ranks, key)
            cuts[key] = np.nanquantile(avg[:n], .70)
            scores[test, j] = avg[n:]-cuts[key]
        # Rebuild the earlier 4-horizon duration gate independently of A-C.
        duration = CatBoostRegressor(**params).fit(old[local, 3:15], old[local, 15:19])
        mean = np.clip(duration.predict(x[both, 3:15], thread_count=3), 0, 1).mean(axis=1)
        ranks = s.percentile(mean, mean[:n])
        scores[test, -1] = ranks[n:]-np.quantile(ranks[:n], .85)
        log[year] = dict(n=n, last=int(t[train].max()), cutoff=cutoff, cuts=cuts)
        print(year, n, flush=True)
    np.testing.assert_equal(scores[tr, -1] >= 0, prev >= 0)
    for tag, part in parts.items():
        np.savez(OUT/(tag+".npz"), scores=scores[part], predictions=predictions[part])
    save("training", log)


def choose(scores, key, duration=False):
    keep = np.ones(len(scores), bool)
    if key:
        keep &= scores[:, FILTERS.index(key)] >= 0
    if duration:
        keep &= scores[:, -1] >= 0
    return keep


def overlay(tickets, table, dynamic, warning):
    result = []
    for v, row in zip(tickets, table):
        candidates = [18]
        if dynamic:
            candidates.append(21)
        if warning:
            candidates.append(24)
        j = min(candidates, key=lambda i: row[i])
        x, grade, peak = map(int, row[j:j+3])
        assert v[0] < x <= v[4]
        result.append((v[0], v[1], v[2], x, x, v[5], grade, peak, *v[8:]))
    return result


def forecast(table, pred, orders, hi):
    ok = np.array([v[0]+42 <= hi for v in orders]) & np.isfinite(table[:, 15:18]).all(1)
    ok &= np.isfinite(pred).all(1)
    y = table[ok, 15:18]
    if not len(y):
        return {}
    return dict(n=len(y), positives=int(y[:, 0].sum()), mse=np.mean((y-pred[ok, :3])**2, axis=0).tolist(),
                naive=np.mean((y-pred[ok, 3:])**2, axis=0).tolist())


def aw_panel(meta):
    names, origin = meta["syms"], meta["origin"]
    size = meta["periods"]["continuous"]["hi"]-origin
    p = {k: np.full((size, len(names)), np.nan) for k in ("o", "c", "sd")}
    with (np.load(w.OUT/"bars.npz", allow_pickle=False) as bars,
          np.load(OUT/"context.npz", allow_pickle=False) as ctx):
        for j, sym in enumerate(names):
            z = bars[sym]
            ix = z[:, 0].astype(int)//a.STEP-origin
            p["o"][ix, j], p["c"][ix, j], p["sd"][ix, j] = z[:, 1], z[:, 4], ctx[sym][:, 0]
    return p


def adaptive(orders, meta, name, panel, weights):
    origin = meta["origin"]
    symbols = {v: k for k, v in enumerate(meta["syms"])}
    spans = [(l-origin, h-origin, set(m)) for l, h, m in meta["periods"][name]["spans"]]
    main, lookup = defaultdict(list), {}
    for row in orders:
        t, _, sym, _, x, end, _, _, margin = row
        col, e = symbols[sym], t-origin
        main[e].append((col, x-origin if x < end else None, margin))
        lookup[col, e] = row
    base = d.account(panel, spans, main, {}, "base", a.COST, cache=weights)
    stress = d.account(panel, spans, main, {}, "base", 2*a.COST, cache=weights)
    accepted = [lookup[col, e][:8] for col, e, *_ in base["tickets"]]
    return (dict(net=base["net"], dd=base["drawdown"], stress=stress["net"],
                 gap_loss=stress["net"], interrupted=0), accepted, base["curve"])


def fixed(orders, prices, lo, hi):
    port, fills = w.account(orders, prices, lo, hi, a.COST)
    ordered = sorted(orders)
    port["stress"] = s.stress(ordered, prices, hi)
    port["gap_loss"] = s.stress(ordered, prices, hi, True) if port["interrupted"] else port["stress"]
    return port, fills, None


def parity(row, old, aw):
    for k in ("net", "stress", "dd"):
        dest = "drawdown" if aw and k == "dd" else k
        assert abs(row[k]-old[dest]) < 1e-7, (k, row[k], old[dest])
    for k in ("entries", "known", "early", "timed", "full"):
        expected = old["score"]["signals" if k == "entries" else k] if aw else old[k]
        assert row[k] == expected, (k, row[k], expected)


def run(group, name, prices, meta, panel, cache, curves):
    tag = group+"_"+name
    aw = group == "aw"
    lo, hi = read("limits")[tag]
    tickets = proposals(tag)
    raw = np.load(OUT/(tag+".npy"), allow_pickle=False)
    with np.load(OUT/(tag+".npz"), allow_pickle=False) as z:
        scores, pred = z["scores"], z["predictions"]
    if aw:
        prior = s.read(name, d.c.OUT)
        expected = prior["arms"]["S"]
        info = prior["info"]
        trends, btc = info["eligible_trends"], info["btc"]
    else:
        prior = s.read("results", w.OUT)[group][name]
        expected = prior["arms"]["UP"]["portfolio"]
        trends, btc = prior["trends"], prior["btc"]
    months = (np.arange(hi+1)*a.STEP).astype("datetime64[ms]").astype("datetime64[M]").astype(int)
    variants = [(k+"E" if aw else k or "UP", k, False, False) for k in KEYS]
    if aw:
        variants.extend([("E+duration", "", True, False), ("E+warning", "", False, True),
                         ("E+both", "", True, True), ("ABCDE+both", "ABCD", True, True)])
    pool, arms = {}, {}
    for variant, code, duration, warning in variants:
        key = "D" in code, warning
        if key not in pool:
            stream = overlay(tickets, raw, *key)
            pool[key] = stream, s.controls([v[:8] for v in stream], months)
        stream, (totals, resolved, wins) = pool[key]
        keep = choose(scores, code.replace("D", ""), duration)
        orders = [stream[i] for i in np.flatnonzero(keep)]
        counts = Counter(months[v[0]] for v in orders)
        rn = sum(n*resolved[k]/totals[k] for k, n in counts.items())
        rh = s.expected_unique(totals, counts, wins)
        if aw:
            port, fills, curve = adaptive(orders, meta, name, panel, cache)
            if name in ("discovery", "continuous"):
                curves[name, variant] = np.array(curve)
        else:
            port, fills, _ = fixed(orders, prices, lo, hi)
        port.update(w.score(fills))
        if not code and not duration and not warning:
            parity(port, expected, aw)
        arms[variant] = dict(w.score(orders), portfolio=port, random=a.ratio(rh, rn),
                             expected=rh, expected_known=rn, changed=sum(stream[j][4] < tickets[j][4]
                                                                     for j in np.flatnonzero(keep)))
        if name == "continuous":
            save("fills_"+group+"_"+variant, fills)
    stats = forecast(raw, pred, tickets, hi)
    out = dict(start=a.iso(lo*a.STEP), end=a.iso(hi*a.STEP), trends=trends, btc=btc,
               arms=arms, forecast=stats)
    save(tag+"_results", out)
    print(tag, [(k, r["portfolio"]["full"], round(r["portfolio"]["net"], 3))
                for k, r in arms.items() if k in ("E", "ABCDE", "UP", "ABCD", "DE", "E+both")], flush=True)
    return out


def chain(rows, curves):
    old, late = rows["discovery"], rows["continuous"]
    def combine(a1, a2):
        v = {k: a1[k]+a2[k] for k in ("entries", "known", "early", "timed", "full")}
        v["precision"] = a.ratio(v["full"], v["known"])
        return v

    out = {}
    for key, r in old["arms"].items():
        u = late["arms"][key]
        p, q = r["portfolio"], u["portfolio"]
        port = combine(p, q)
        for k in ("net", "stress", "gap_loss"):
            port[k] = (1+p[k])*(1+q[k])-1
        curve = np.r_[10000., curves["discovery", key], curves["continuous", key]*(1+p["net"])]
        port["dd"] = float(np.max(1-curve/np.maximum.accumulate(curve)))
        assert abs(curve[-1]/10000-1-port["net"]) < 1e-8
        hits, n = r["expected"]+u["expected"], r["expected_known"]+u["expected_known"]
        out[key] = dict(combine(r, u), portfolio=port, changed=r["changed"]+u["changed"],
                        expected=hits, expected_known=n, random=a.ratio(hits, n))
    return dict(start=old["start"], end=late["end"], trends=old["trends"]+late["trends"],
                btc=(1+old["btc"])*(1+late["btc"])-1, arms=out, forecast={})


def verdict(rows, key, ref):
    if key == ref:
        return "reference"
    passed = money = True
    for window in ("validation", "test"):
        z = rows[window]
        r, base = z["arms"][key], z["arms"][ref]["portfolio"]
        p = r["portfolio"]
        if p["known"] < 100 or r["random"] is None:
            return "unknown"
        passed &= p["full"] > base["full"] and p["precision"] > base["precision"]
        if r["entries"] < z["arms"][ref]["entries"]:
            passed &= r["precision"] > r["random"]
        money &= p["dd"] <= .25 and all(p[k] > max(0, base[k], z["btc"]) for k in ("net", "stress"))
    return ("economic_shadow" if money else "shadow_only") if passed else "reject"


def replay():
    meta = read("core")
    cache, curves, data = {}, {}, {}
    periods = ("validation", "test", "continuous", "discovery")
    panel = aw_panel(meta)
    data["aw"] = {k: run("aw", k, None, meta, panel, cache, curves) for k in periods}
    data["aw"]["full"] = chain(data["aw"], curves)
    sources = s.read("manifest", w.OUT)["sources"]
    with np.load(w.OUT/"bars.npz", allow_pickle=False) as archive:
        for group in ("design", "external"):
            prices = {}
            for sym, row in sources.items():
                if row["design"] != (group == "design"):
                    continue
                z = archive[sym]
                times = z[:, 0].astype(int)//a.STEP
                marks = np.full((2, times[-1]+1), np.nan)
                marks[:, times] = z[:, [1, 4]].T
                prices[sym] = marks[0], marks[1]
            data[group] = {k: run(group, k, prices, meta, None, None, None) for k in (*periods, "full")}
            if group == "design":
                matched = {}
                for name in periods[:3]:
                    lo, hi = read("limits")["design_"+name]
                    orders = [v for v in proposals("design_"+name) if v[2] in meta["cohort"]]
                    port, fills, _ = fixed(orders, prices, lo, hi)
                    matched[name] = dict(port, **w.score(fills))
                save("matched", matched)
    decisions = {group: {k: verdict(rows, k, "E" if group == "aw" else "UP")
                         for k in rows["continuous"]["arms"]} for group, rows in data.items()}
    save("results", data)
    save("decisions", decisions)
    save("code", {v.__name__: a.digest(Path(v.__file__)) for v in (a, d, s, w, sys.modules[__name__])})
    for group, outcomes in decisions.items():
        print(group, Counter(outcomes.values()), flush=True)


if __name__ == "__main__":
    prepare_core()
    fit_states()
    collect()
    fit()
    replay()
