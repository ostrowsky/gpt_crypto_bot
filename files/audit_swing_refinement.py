"""AW + S attribution and paired offline replay. See swing-refinement.md."""
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import json
import sys

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_swing_path as m
from audit_swing_path import s, w, a, d

OUT = a.ROOT / ".runtime/swing_refinement_20261217"
KEYS = ["".join(v) for n in range(6) for v in combinations("ABCDE", n)]
ORDER = ["price", "setup", "regime", "utility", "risk", "smooth", "portfolio", "unknown", "early"]
FEE = (1-a.COST)/(1+a.COST)


def save(name, value):
    (OUT/(name+".json")).write_text(json.dumps(value, default=np.generic.item, allow_nan=False), encoding="utf8")


def read(name):
    return s.read(name, OUT)


def stage(smooth, probability, gate, utility, margin):
    if smooth:
        return ("smooth", probability >= -.05) if probability < 0 else ("portfolio", False)
    if not gate:
        return "regime", False
    if utility < 0:
        return "utility", utility >= -.005 and margin >= 0
    if margin < 0:
        return "risk", False
    return "portfolio", False


def source(p, meta, name, eligible, right):
    origin = meta["origin"]
    pool = d.c.read("pool_"+name)
    orig = sum(v[3] not in ("smooth", "accumulation") for v in pool)
    gate, state = d.c.o.gate(p, pool[:orig])
    with np.load(d.c.OUT/(name+".npz"), allow_pickle=False) as z:
        margin = d.ext.risk_margin(z["risk"][:orig], state, True)
        score, prob = z["utility"], z["prob"]
    stages, extra = defaultdict(list), {}
    accepted = {(v[2], v[0]) for v in m.read("aw_"+name)}
    for j, (col, e, x, kind, _) in enumerate(pool):
        if kind == "accumulation" or not eligible[e, col]:
            continue
        sym = p["syms"][col]
        if j < orig:
            reason, rescue = stage(False, 0., gate[j], score[j], margin[j])
            priority, weight = (0, -score[j]), margin[j]
        else:
            reason, rescue = stage(True, prob[j], False, 0., 0.)
            priority, weight = (1, -prob[j]), 0.
        stages[col, e].append(reason)
        if rescue and (sym, e+origin) not in accepted:
            end = right[e]
            due = x if x is not None and x < end else end
            extra.setdefault((col, e), (priority, [e+origin, 0, sym, due+origin, due+origin,
                                                    end+origin, 0, 0, weight]))
    for col, e in stages:
        assert (("portfolio" in stages[col, e]) == ((p["syms"][col], e+origin) in accepted))
    rows = sorted(extra.values(), key=lambda v: (v[1][0], v[0], v[1][2]))
    for j, (_, row) in enumerate(rows):
        row[1] = 1000+j
    return stages, [v for _, v in rows]


def trace(p, spans, reasons, fills, origin):
    legs = []
    actual = {(col, e): x for col, e, x, *_ in fills}
    for left, right, members in spans:
        for col in sorted(members):
            c = p["c"][:, col]
            sd = p["sd"][:, col]
            for start, end in a.runs(np.isfinite(sd[left:right])):
                start, end = start+left, end+left
                for b, k, third in a.swings(c[start:end], sd[start:end])[0]:
                    b, k, third = b+start, k+start, third+start
                    passed = set()
                    for e in range(b+1, third+1):
                        price = p["o"][e, col]
                        if not c[b] <= price <= c[b]*(c[k]/c[b])**(1/3):
                            continue
                        passed.add("setup")
                        passed.update(reasons.get((col, e), []))
                        if (col, e) in actual:
                            passed.add("unknown" if actual[col, e] is None else "early")
                    last = max(passed or {"price"}, key=ORDER.index)
                    legs.append([p["syms"][col], b+origin, k+origin, third+origin, last, sorted(passed)])
    return legs


def prepare():
    OUT.mkdir(exist_ok=True)
    info = s.read("inputs")
    assert a.digest(w.OUT/"bars.npz") == info["bars"] and a.digest(s.OUT/"volume.npz") == info["volume"]
    meta = m.read("core")
    p, _, periods = d.c.load()
    archived = s.read("inputs", d.OUT)
    assert p["sources"] == archived["sources"]
    for file, digest in archived["cache"].items():
        assert a.digest(d.c.OUT/file) == digest
    flags = {"C": d.signals(p)[1]}
    origin = meta["origin"]
    for name, lo, hi in periods:
        spans = [(l-origin, h-origin, set(q)) for l, h, q in meta["periods"][name]["spans"]]
        eligible = np.zeros_like(p["c"], bool)
        right = {}
        for l, h, members in spans:
            eligible[l:h, sorted(members)] = True
            right.update(dict.fromkeys(range(l, h), h))
        reasons, extra = source(p, meta, name, eligible, right)
        original = m.read("aw_"+name)
        main = defaultdict(list)
        for e, _, sym, _, x, bound, _, _, weight in original:
            main[e-origin].append((p["syms"].index(sym), x-origin if x < bound else None, weight))
        funded = d.account(p, spans, main, {}, "base", a.COST)
        ref = d.c.read(name)
        assert abs(funded["net"]-ref["arms"]["S"]["net"]) < 1e-7
        legs = trace(p, spans, reasons, funded["tickets"], origin)
        assert len(legs) == ref["info"]["eligible_trends"]
        save("legs_"+name, legs)
        save("baseline_"+name, [[p["syms"][col], e+origin, x+origin if x else None, paid]
                                for col, e, x, _, paid in funded["tickets"]])
        raw = d.r.simulate(p, flags, [("C", "patient")], lo, hi)["C", "patient"]
        quiet = [[e+origin, 0, p["syms"][col], x+origin if x else right[e]+origin,
                  x+origin if x else right[e]+origin, right[e]+origin, 0, 0, 0.]
                 for e, group in sorted(d.proposals(p, raw, eligible, spans).items()) for col, x, _ in group]
        save("stream_"+name, dict(core=original, extra=extra, quiet=quiet))
        print(name, len(original), len(extra), len(quiet), Counter(v[4] for v in legs), flush=True)


def matrix(sym, bars, context, volume):
    z = bars[sym]
    t = z[:, 0].astype(int)//a.STEP
    sd, atr, _ = context[sym].T
    return dict(t=t, o=z[:, 1], h=z[:, 2], l=z[:, 3], c=z[:, 4], v=volume[sym], sd=sd, atr=atr)


def entry_features(p, e):
    c = p["c"]
    z = c[e-13:e]
    sd = p["sd"][e-1]
    return np.array([sd, p["atr"][e-1]/z[-1], np.log(z[-1]/z[-7])/sd,
                     np.log(z[-1]/c[e-43])/sd, np.log((1+p["v"][e-6:e].sum())/(1+p["v"][e-12:e-6].sum())),
                     (z[-1]-z[0])/max(1e-15, abs(np.diff(z)).sum()),
                     np.log(z[-1]/c[e-42:e].max())/sd])


def correction_features(p, e, x):
    # x is the proposed sale open. No inputs from x or later.
    c, buy = p["c"], p["o"][e]
    feat = entry_features(p, x)
    high = max(buy, c[e:x].max())
    return np.r_[feat[[0, 2, 4, 5]], np.log(c[x-1]/high)/feat[0],
                 np.log(c[x-1]/buy)/feat[0], np.log1p(x-e)]


def recovery(p, e, x, end):
    if x+12 > end:
        return np.nan
    return float(p["c"][x:x+12].max() >= p["c"][e:x].max())


def fit_logit(x, y):
    mu, scale = x.mean(0), np.maximum(x.std(0), 1e-10)
    z = np.column_stack([np.ones(len(y)), np.clip((x-mu)/scale, -4., 4.)])
    beta = np.zeros(z.shape[1])
    penalty = np.diag([0.]+[10.]*(len(beta)-1))
    for _ in range(25):
        prob = 1/(1+np.exp(-z@beta))
        h = z.T@(z*(prob*(1-prob))[:, None])+penalty
        step = np.linalg.solve(h, z.T@(prob-y)+penalty@beta)
        beta -= step
        if abs(step).max() < 1e-8:
            break
    return mu, scale, beta


def predict(model, x):
    mu, scale, beta = model
    return 1/(1+np.exp(-(beta[0]+np.clip((x-mu)/scale, -4., 4.)@beta[1:])))


def fit_samples(rows, lead, count):
    data = np.array(rows)
    models, stats = {}, {}
    for year, boundary in zip(m.YEARS, m.BOUND):
        use = (data[:, 0]+lead <= boundary) & np.isfinite(data).all(1)
        x, y = data[use, 2:], data[use, 1]
        if len(y) < count or min(y.sum(), len(y)-y.sum()) < 10:
            continue
        model = fit_logit(x, y)
        median = np.median(predict(model, x))
        models[year] = model, median
        stats[year] = dict(n=len(y), positive=int(y.sum()), last=data[use, 0].max(),
                           cutoff=boundary, median=median, prior=y.mean(), coefficients=model[2].tolist())
    return models, stats


def correction_training():
    rows = defaultdict(list)
    for v in s.proposals("external", "full"):
        if v[4] < v[5]:
            rows[v[2]].append(v)
    samples = []
    with (np.load(w.OUT/"bars.npz", allow_pickle=False) as b, np.load(m.OUT/"context.npz") as c,
          np.load(s.OUT/"volume.npz") as volume):
        for sym, group in rows.items():
            p = matrix(sym, b, c, volume)
            for t, _, _, _, x, end, *_ in group:
                e = int(np.searchsorted(p["t"], t))
                j = e+x-t
                assert p["t"][j] == x
                if p["c"][j-1] > p["o"][e]:
                    y = recovery(p, e, j, e+end-t)
                    samples.append([x, y, *correction_features(p, e, j)])
    np.save(OUT/"corrections.npy", np.array(samples))


def learn():
    samples, attributes = [], []
    with (np.load(w.OUT/"bars.npz", allow_pickle=False) as b, np.load(m.OUT/"context.npz") as c,
          np.load(s.OUT/"volume.npz") as volume):
        for name in ("discovery", "continuous"):
            rows = defaultdict(list)
            for sym, entry, due, paid in read("baseline_"+name):
                if due:
                    rows[sym].append((entry, due, paid))
            for sym, group in rows.items():
                p = matrix(sym, b, c, volume)
                for t, x, paid in group:
                    e = int(np.searchsorted(p["t"], t))
                    assert p["t"][e+x-t] == x
                    net = p["o"][e+x-t]/p["o"][e]*FEE-1
                    features = entry_features(p, e)
                    if name == "discovery" and x-t <= 180:
                        samples.append([t, int(net >= .10), *features])
                    if name == "continuous":
                        attributes.append((net*paid, sym, t, net, features, x-t))
    winners, train_a = fit_samples(samples, 180, 150)
    corr = np.load(OUT/"corrections.npy", allow_pickle=False)
    correction, train_d = fit_samples(corr, 12, 300)
    attributes.sort(key=lambda v: -v[0])
    fitted, cut = winners[2024]
    y = np.array([v[3] >= .1 for v in attributes if v[-1] <= 180])
    scores = predict(fitted, np.array([v[4] for v in attributes if v[-1] <= 180]))
    test = corr[(corr[:, 0] >= m.BOUND[-1]) & np.isfinite(corr).all(1)]
    actual = test[:, 1]
    forecast = predict(correction[2024][0], test[:, 2:])
    stats = dict(A=train_a, D=train_d, profit=sum(v[0] for v in attributes), n=len(attributes),
                 top=[dict(pnl=v, symbol=sym, entry=a.iso(t*a.STEP), ret=g,
                           selected=bool(predict(fitted, f) >= cut)) for v, sym, t, g, f, _ in attributes[:10]],
                 median_top=np.median([v[4] for v in attributes[:10]], axis=0).tolist(),
                 median_rest=np.median([v[4] for v in attributes[10:]], axis=0).tolist(),
                 score_a=dict(n=len(y), positive=int(y.sum()), error=np.mean((scores-y)**2),
                              naive=np.mean((train_a[2024]["prior"]-y)**2)),
                 score_d=dict(n=len(actual), positive=int(actual.sum()), error=np.mean((forecast-actual)**2),
                              naive=np.mean((train_d[2024]["prior"]-actual)**2)))
    save("diagnostics", stats)
    return winners, correction


def structure(p, btc):
    # Bar j uses j-5..j-3 vs j-2..j. Positive volume is a candle proxy.
    high = a.windows(p["h"], 3).max(1)
    low = a.windows(p["l"], 3).min(1)
    up = a.windows(p["v"]*(p["c"] > p["o"]), 3).sum(1)
    rel = p["c"][5:]/p["c"][2:-3] < btc[5:]/btc[2:-3]
    flags = ((high[3:] < high[:-3]) & (low[3:] < low[:-3]) & ((up[3:] < up[:-3]) | rel))
    return np.flatnonzero(flags)+5


def defer(p, e, x, end, models):
    if x >= end or p["c"][x-1] <= p["o"][e]:
        return x
    year = np.searchsorted(m.BOUND, p["t"][x], side="right")+2017
    if year not in models or predict(models[year][0], correction_features(p, e, x)) < .5:
        return x
    threshold = max(p["o"][e], p["c"][x-1]*np.exp(-p["sd"][e-1]))
    high = p["c"][e:x].max()
    for j in range(x, min(end-1, x+6)):
        if p["c"][j] >= high or p["c"][j] <= threshold:
            return j+1
    return min(end, x+6)


def exit_paths(p, e, x, end, models, breaks):
    extended = defer(p, e, x, end, models)
    early = extended
    arm = p["o"][e]*max(1.06, np.exp(3*p["sd"][e-1]))
    for j in breaks[np.searchsorted(breaks, e):]:
        if j >= extended-1:
            break
        if p["c"][e:j+1].max() >= arm:
            early = int(j+1)
            break
    return {"": x, "D": extended, "E": min(x, early), "DE": early}


def enrich(orders, p, breaks, learn_a, learn_d, lo, hi, include_a):
    by_segment = defaultdict(list)
    gaps = np.r_[0, np.flatnonzero(np.diff(p["t"]) != 1)+1, len(p["t"])]
    for v in orders:
        e = int(np.searchsorted(p["t"], v[0]))
        assert v[0] == p["t"][e]
        by_segment[np.searchsorted(gaps, e, side="right")-1].append((v, e))
    for segment, group in by_segment.items():
        left = max(int(gaps[segment]), int(np.searchsorted(p["t"], lo)))
        right = min(int(gaps[segment+1]), int(np.searchsorted(p["t"], hi)))
        valid = np.flatnonzero(np.isfinite(p["sd"][left:right]))
        left += int(valid[0])
        lookup, known = m.labels(p, left, right)
        for v, e in group:
            t, rank, sym, _, x, end, *_ = v
            year = np.searchsorted(m.BOUND, t, side="right")+2017
            admit = False
            if include_a and year in learn_a:
                model, median = learn_a[year]
                admit = bool(predict(model, entry_features(p, e)) >= median)
            paths = exit_paths(p, e, e+x-t, e+end-t, learn_d, breaks)
            leg = lookup.get(e)
            options = {}
            for key, j in paths.items():
                at = j if j < e+end-t else None
                g = w.grade(p, e, at, at, leg, known)
                sale = t+j-e
                options[key] = (t, rank, sym, sale, sale, end, g,
                                int(p["t"][leg[1]]) if g > 0 else 0, *v[8:])
            yield admit, options


def assemble(learn_a, learn_d, external=False):
    meta = m.read("core")
    jobs = defaultdict(lambda: defaultdict(list))
    result = {}
    if external:
        limits = {k: v for k, v in m.read("limits").items() if k.startswith("external_")}
        for tag in limits:
            z = s.read(tag, w.OUT)
            result[tag] = {"quiet": [], "wide": []}
            for key, stream in (("quiet", z["RP"]), ("wide", z["UP"])):
                for order in stream:
                    jobs[order[2]][tag, key].append(order)
    else:
        limits = {k: (v["lo"], v["hi"]) for k, v in meta["periods"].items()}
        for name in limits:
            result[name] = {"core": [], "extra": [], "quiet": []}
            for key, stream in read("stream_"+name).items():
                for order in stream:
                    jobs[order[2]][name, key].append(order)
    with (np.load(w.OUT/"bars.npz", allow_pickle=False) as b, np.load(m.OUT/"context.npz") as c,
          np.load(s.OUT/"volume.npz") as volume):
        coin = b["BTCUSDT"]
        btc = np.full(int(coin[-1, 0])//a.STEP+1, np.nan)
        btc[coin[:, 0].astype(int)//a.STEP] = coin[:, 4]
        for i, (sym, batches) in enumerate(jobs.items()):
            p = matrix(sym, b, c, volume)
            breaks = structure(p, btc[p["t"]])
            for (tag, key), orders in batches.items():
                records = enrich(orders, p, breaks, learn_a, learn_d, *limits[tag], not external)
                result[tag][key].extend(records)
            if i % 150 == 0:
                print("priced", i, flush=True)
    for tag, streams in result.items():
        for entries in streams.values():
            entries.sort(key=lambda v: v[1][""][:3])
        save("priced_"+tag, streams)


def independent(rows):
    free = {}
    accepted = []
    for v in rows:
        e, _, sym, _, x, *_ = v
        if e >= free.get(sym, 0):
            accepted.append(v[:8])
            free[sym] = max(e+6, x+1)
    return accepted


def notify(rows, filled):
    held = defaultdict(set)
    for e, _, sym, _, x, *_ in filled:
        for i in range(e, x):
            held[i].add(sym)
    return [v for v in independent(rows) if v[2] not in held[v[0]]]


def control(pool, selected, months):
    total, resolved, wins = s.controls([v[:8] for v in pool], months)
    counts = Counter(months[v[0]] for v in selected)
    n = sum(count*resolved[k]/total[k] for k, count in counts.items())
    return s.expected_unique(total, counts, wins), n


def compare(base, rows):
    def hits(tickets, level):
        return {(v[2], v[7]) for v in tickets if v[6] >= level}

    a1, a2 = hits(base, 3), hits(rows, 3)
    return dict(new_full=len(a2-a1), lost_full=len(a1-a2), new_early=len(hits(rows, 1)-hits(base, 1)))


def run(name, meta, panel, weights, curves):
    groups = read("priced_"+name)
    ref = m.read("aw_"+name+"_results")
    months = (np.arange(meta["periods"][name]["hi"]+1)*a.STEP).astype("datetime64[ms]").astype("datetime64[M]").astype(int)
    arms = {}
    for k in KEYS:
        if "C" in k:
            continue
        exit_type = "".join(ch for ch in k if ch in "DE")
        entries = groups["core"]+(groups["extra"] if "B" in k else [])
        pool = [v[exit_type] for _, v in entries]
        chosen = [v[exit_type] for ok, v in entries if ok or "A" not in k]
        selected = sorted(chosen)
        expected, n = control(pool, selected, months)
        port, fills, curve = m.adaptive(selected, meta, name, panel, weights)
        port.update(w.score(fills))
        if not k:
            base = fills
            m.parity(port, ref["arms"]["E"]["portfolio"], False)
        alerts = notify([v[exit_type] for _, v in groups["quiet"]], fills)
        for flag in (False, True):
            variant = "".join(sorted(k+("C" if flag else ""))) or "base"
            if name in ("discovery", "continuous"):
                curves[name, variant] = np.asarray(curve)
            notes = alerts if flag else []
            union = fills+notes
            arms[variant] = dict(w.score(selected), portfolio=port, random=a.ratio(expected, n),
                                 expected=expected, expected_known=n, changed=sum(
                                     v[exit_type][4] != v[""][4] for ok, v in entries if ok or "A" not in k),
                                 alerts=w.score(notes), combined=w.score(union), delta=compare(base, union))
            if name == "continuous":
                save("ledger_"+variant, dict(fills=fills, alerts=notes))
        if not k:
            control_c = s.read(name, d.OUT)["alerts"]["confirmed"]["combined"]
            assert all(arms["C"]["combined"][j] == control_c[j] for j in ("early", "timed", "full", "known"))
    result = {k: ref[k] for k in ("start", "end", "trends", "btc")}
    result.update(arms=arms, attribution=Counter(v[4] for v in read("legs_"+name)))
    save(name, result)
    print(name, [(k, arms[k]["combined"]["full"], round(arms[k]["portfolio"]["net"], 4))
                 for k in ("base", "A", "B", "C", "D", "E", "ABCDE")], flush=True)
    return result


def chain(results, curves):
    out = m.chain(results, curves)
    old, late = results["discovery"], results["continuous"]
    out["attribution"] = Counter(old["attribution"])+Counter(late["attribution"])
    for k, v in out["arms"].items():
        for key in ("alerts", "combined", "delta"):
            x, y = old["arms"][k][key], late["arms"][k][key]
            both = {f: x[f]+y[f] for f in x if f != "precision"}
            if key != "delta":
                both["precision"] = a.ratio(both["full"], both["known"])
            v[key] = both
    return out


def verdict(results, key):
    if key == "base":
        return "reference"
    notices = account = True
    for name in ("validation", "test"):
        r = results[name]
        row = r["arms"][key]
        base = r["arms"]["base"]["portfolio"]
        n, p = row["combined"], row["portfolio"]
        if min(p["known"], n["known"]) < 100:
            return "unknown"
        notices &= n["full"] > base["full"] and n["precision"] > base["precision"]
        account &= p["full"] > base["full"] and p["precision"] > base["precision"] and p["dd"] <= .25
        account &= all(p[k] > max(0, r["btc"], base[k]) for k in ("net", "stress"))
    return "economic_shadow" if account else "alert_shadow" if notices else "reject"


def replay():
    meta = m.read("core")
    panel = m.aw_panel(meta)
    weights, curves = {}, {}
    results = {k: run(k, meta, panel, weights, curves) for k in ("continuous", "validation", "test", "discovery")}
    results["full"] = chain(results, curves)
    decisions = {k: verdict(results, k) for k in results["full"]["arms"]}
    save("results", results)
    save("decisions", decisions)
    print(Counter(decisions.values()))


def external_check():
    results = {}
    for name in ("full", "discovery", "validation", "test", "continuous"):
        tag = "external_"+name
        streams = read("priced_"+tag)
        out = {}
        for k, source in (("C", "quiet"), ("UP", "wide")):
            for mode in ("", "D", "E", "DE"):
                tickets = independent([v[mode] for _, v in streams[source]])
                row = w.score(tickets)
                if not mode:
                    base = tickets
                    previous = s.read("results", w.OUT)["external"][name]["arms"]["RP" if k == "C" else "UP"]
                    assert all(row[v] == previous[v] for v in row), (name, k, row)
                out[k+mode] = dict(row, **compare(base, tickets))
        results[name] = out
        print(name, [(k, v["full"]) for k, v in out.items()], flush=True)
    save("external", results)
    save("code", {v.__name__: a.digest(Path(v.__file__)) for v in (a, d, s, w, m, sys.modules[__name__])})


if __name__ == "__main__":
    prepare()
    correction_training()
    winners, correction = learn()
    assemble(winners, correction)
    replay()
    assemble(winners, correction, True)
    external_check()
