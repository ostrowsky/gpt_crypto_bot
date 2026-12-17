"""Offline factorial replay, see docs/specs/swing-selection.md."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path
import json
import sys

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_swing_coverage as w
from audit_swing_coverage import a

OUT = a.ROOT / ".runtime/swing_selection_20261217"
ARMS = ["".join(v) for n in range(6) for v in combinations("ABCDE", n)]
DAYS = (3, 5, 7, 14)


def save(name, data):
    (OUT/(name+".json")).write_text(json.dumps(data, allow_nan=False), encoding="utf8")


def read(name, folder=OUT):
    return json.loads((folder/(name+".json")).read_bytes())


def quarters(t, volume, times):
    rows = np.searchsorted(t, times)
    sub = rows[:, None]+np.arange(16)
    if (np.any(sub >= len(t)) or not np.array_equal(t[sub], times[:, None]+np.arange(16)*900000)):
        raise ValueError("incomplete volume")
    return volume[sub].sum(axis=1)


def volume(sym, times, info):
    src = info["files"]
    if info["design"]:
        path = a.CACHE/sym/"4h.npz"
        tail = w.d.c.OUT/"binance_tail"/(sym+".json")
        assert a.digest(path) == src["archive"] and a.digest(tail) == src["tail"]
        with np.load(path, allow_pickle=False) as z:
            data = dict(zip(z["t"], z["v"]))
        data.update({int(v[0]): float(v[5]) for v in json.loads(tail.read_bytes())})
        return np.array([data[t] for t in times], float)
    parts = []
    for folder, digest in src.items():
        path = w.ROOT/folder/(sym+"_15m.npz")
        assert a.digest(path) == digest, sym
        with np.load(path, allow_pickle=False) as z:
            parts.append((z["t"], z["v"]))
    t, v = (np.concatenate(group) for group in zip(*parts))
    return quarters(t, v, times)


def prepare():
    OUT.mkdir(exist_ok=True)
    manifest = read("manifest", w.OUT)
    assert a.digest(w.OUT/"bars.npz") == manifest["digest"]
    with np.load(w.OUT/"bars.npz", allow_pickle=False) as archive:
        keys = archive.files
        times = {k: archive[k][:, 0].astype(np.int64) for k in keys}

    def load(k):
        v = volume(k, times[k], manifest["sources"][k])
        assert len(v) == len(times[k]) and np.isfinite(v).all() and v.min() >= 0
        return v

    volumes = {}
    with ThreadPoolExecutor(max_workers=5) as pool:
        for i, (k, v) in enumerate(zip(keys, pool.map(load, keys))):
            volumes[k] = v
            if i % 150 == 0:
                print(i, ascii(k), flush=True)
    np.savez(OUT/"volume.npz", **volumes)
    save("inputs", dict(bars=manifest["digest"], volume=a.digest(OUT/"volume.npz"),
                        pairs=len(keys), candles=sum(map(len, volumes.values()))))


def market(bars):
    first = min(int(v[0, 0]) for v in bars.values())//a.STEP
    last = max(int(v[-1, 0]) for v in bars.values())//a.STEP
    c = np.full((last-first+1, len(bars)), np.nan)
    for j, v in enumerate(bars.values()):
        c[v[:, 0].astype(int)//a.STEP-first, j] = v[:, 4]
    btc = list(bars).index("BTCUSDT")
    common = np.full((last+1, 2), np.nan)
    for i, n in enumerate((6, 18)):
        ret = np.log(c[n:]/c[:-n])
        ok = (np.isfinite(ret).sum(1) >= 10) & np.isfinite(ret[:, btc])
        common[first+n:, i][ok] = .5*(ret[ok, btc]+np.nanmedian(ret[ok], axis=1))
    return common


def features(p, e, common):
    """e is the fill, so slices exclude e. Forecast inputs are price-only."""
    c, l, h = p["c"], p["l"], p["h"]
    sd = p["sd"][e-1]
    v = p["v"][e-6:e]
    up = np.diff(c[e-7:e]) > 0
    demand = ((v[up].sum()/v.sum()+up.mean()+1-v.max()/v.sum())/3 if v.sum() > 0 else np.nan)
    ret = np.log(c[e-1]/c[e-1-np.array([6, 18, 42, 84])])
    relative = (ret[:2]-common).mean()/sd
    low, high = l[e-12:e].min(), h[e-12:e].max()
    location = (c[e-1]-low)/max(high-low, 1e-15)
    pullback = np.log(c[e-1]/c[e-12:e].max())/sd
    structure = (np.diff(l[e-7:e]) > 0).mean()+location+pullback
    changes = np.diff(np.log(c[e-13:e]))
    efficiency = changes.sum()/max(abs(changes).sum(), 1e-15)
    return [demand, relative, structure, sd, *ret, location, pullback, efficiency,
            p["atr"][e-1]/c[e-1], np.log(c[e-1]/c[e-42:e].mean()),
            np.log(high/low)/sd, changes.std()/sd]


def targets(p, e):
    if e+84 > len(p["c"]):
        return [np.nan]*4
    daily = np.log(p["c"][e+5:e+84:6]/p["o"][e])
    return [int(daily[n-1] >= .5*p["sd"][e-1] and (daily[:n] > 0).sum()*3 >= 2*n) for n in DAYS]


def warning(p, e, end):
    c, h, l, v, o = (p[k] for k in ("c", "h", "l", "v", "o"))
    arm = o[e]*max(1.06, np.exp(3*p["sd"][e-1]))
    peak = o[e]
    for j in range(e, end-1):
        peak = max(peak, c[j])
        if j-e+1 < 24 or peak < arm or peak-c[j] > p["atr"][j]:
            continue
        wick = h[j] > l[j] and h[j]-max(c[j], o[j]) >= .4*(h[j]-l[j])
        avg = v[j-6:j].mean()
        if sum([c[j] < c[j-1], wick, avg > 0 and v[j] <= .7*avg]) >= 2:
            return j+1
    return None


def proposals(group, name):
    return read(group+"_"+name, w.OUT)["UP"]


def extract():
    info = read("inputs")
    assert a.digest(OUT/"volume.npz") == info["volume"]
    assert a.digest(w.OUT/"bars.npz") == info["bars"]
    with np.load(w.OUT/"bars.npz", allow_pickle=False) as z:
        all_bars = {k: z[k] for k in z.files}
    common = market(all_bars)
    sources = read("manifest", w.OUT)["sources"]
    hashes = {}
    with np.load(OUT/"volume.npz", allow_pickle=False) as volume:
        for group in ("external", "design"):
            bars = {k: v for k, v in all_bars.items() if sources[k]["design"] == (group == "design")}
            periods = w.windows(bars)
            requests = defaultdict(lambda: defaultdict(list))
            tables = {}
            for name in periods:
                tickets = proposals(group, name)
                hashes[group+"_"+name] = a.digest(w.OUT/(group+"_"+name+".json"))
                tables[name] = np.full((len(tickets), 22), np.nan)
                for j, (t, _, sym, _, x, cutoff, grade, peak) in enumerate(tickets):
                    requests[sym][t].append((name, j, x, cutoff, grade, peak))
            for index, (sym, rows) in enumerate(requests.items()):
                raw = bars[sym]
                t = raw[:, 0].astype(int)//a.STEP
                vs = volume[sym]
                for ix in np.split(np.arange(len(t)), np.flatnonzero(np.diff(t) != 1)+1):
                    if len(ix) < 366:
                        continue
                    offset = int(t[ix[0]])
                    active = [(e-offset, v) for e, v in rows.items() if offset <= e <= t[ix[-1]]]
                    if not active:
                        continue
                    stamp, o, h, l, c = raw[ix].T
                    p = a.indicators(stamp.astype(int), c, h, l)
                    p.update(o=o, c=c, l=l, h=h, v=vs[ix])
                    warm = int(np.argmax(np.isfinite(p["sd"])))
                    labels = {}
                    for e, items in active:
                        f = features(p, e, common[e+offset-1])
                        y = targets(p, e)
                        alert = warning(p, e, min(len(c), max(v[2] for v in items)-offset+1))
                        for name, j, x, cutoff, grade, peak in items:
                            if alert is not None and alert+offset < x:
                                if name not in labels:
                                    lo = max(warm, periods[name][0]-offset)
                                    legs, known = a.swings(c[lo:cutoff-offset], p["sd"][lo:cutoff-offset])
                                    lookup = {k: (b+lo, top+lo, third+lo) for b, top, third in legs
                                              for k in range(b+lo+1, third+lo+1)}
                                    labels[name] = lookup, known+lo
                                lookup, known = labels[name]
                                leg = lookup.get(e)
                                grade = w.grade(p, e, alert, alert, leg, known)
                                peak = leg[1]+offset if grade > 0 else 0
                                x = alert+offset
                            tables[name][j] = [*f, *y, x, grade, peak]
                if index % 100 == 0:
                    print(group, index, flush=True)
            for name, arr in tables.items():
                assert np.isfinite(arr[:, 2:15]).all() and np.isfinite(arr[:, -3:]).all()
                np.save(OUT/(group+"_"+name+".npy"), arr)
    save("proposals", hashes)


def training(t, data, boundary):
    return (t+84 <= boundary) & np.isfinite(data[:, 15:19]).all(axis=1)


def percentile(values, ref):
    ref = np.sort(ref[np.isfinite(ref)])
    if not len(ref):
        return np.full(len(values), np.nan)
    return np.where(np.isfinite(values), np.searchsorted(ref, values, side="right")/len(ref), np.nan)


def composite(ranks, arm):
    return ranks[:, ["ABCD".index(k) for k in arm]].mean(axis=1)


def fit():
    from catboost import CatBoostRegressor
    hashes = read("proposals")
    arrays, clocks, parts = [], [], {}
    total = 0
    for tag, digest in hashes.items():
        assert a.digest(w.OUT/(tag+".json")) == digest
        arr = np.load(OUT/(tag+".npy"), allow_pickle=False)
        arrays.append(arr)
        clocks.extend(v[0] for v in proposals(*tag.split("_")))
        parts[tag] = slice(total, total+len(arr))
        total += len(arr)
    data, t = np.vstack(arrays), np.array(clocks)
    train = parts["external_full"]
    scores = np.full((len(t), 15), np.nan)
    diagnostics = {}
    forecast = np.full((len(t), 8), np.nan)
    for year in range(2018, 2025):
        start = a.ms(str(year)+"-01-01")//a.STEP
        end = a.ms(str(year+1)+"-01-01")//a.STEP if year < 2024 else t.max()+1
        rows = np.flatnonzero(training(t[train], data[train], start))+train.start
        use = np.flatnonzero((t >= start) & (t < end))
        if len(rows) < 500 or not len(use):
            continue
        model = CatBoostRegressor(iterations=100, depth=4, learning_rate=.06, loss_function="MultiRMSE",
                                  random_seed=17, verbose=False, allow_writing_files=False, thread_count=3)
        model.fit(data[rows, 3:15], data[rows, 15:19])
        both = np.r_[rows, use]
        pred = np.clip(model.predict(data[both, 3:15], thread_count=3), 0., 1.)
        forecast[use, :4] = pred[len(rows):]
        forecast[use, 4:] = data[rows, 15:19].mean(axis=0)
        inputs = np.column_stack((data[both, :3], pred.mean(axis=1)))
        ranks = np.column_stack([percentile(v, v[:len(rows)]) for v in inputs.T])
        thresholds = {}
        for j, arm in enumerate(SELECT):
            value = composite(ranks, arm)
            cut = np.nanquantile(value[:len(rows)], .85)
            scores[use, j] = value[len(rows):]-cut
            thresholds[arm] = float(cut)
        diagnostics[year] = dict(n=len(rows), last=int(t[rows].max()), cutoff=int(start), cuts=thresholds)
        print(year, len(rows), len(use), flush=True)
    for tag, sl in parts.items():
        np.savez(OUT/(tag+".npz"), scores=scores[sl], forecast=forecast[sl])
    save("training", diagnostics)


SELECT = [v for v in ARMS if v and "E" not in v]


def expected_unique(totals, counts, wins):
    """Exact probability of missing each cycle under monthly sampling without replacement."""
    missed = defaultdict(lambda: 1.)
    for (month, sym, peak), m in wins.items():
        pop, draw = totals[month], counts[month]
        for i in range(m):
            missed[sym, peak] *= max(0, 1-draw/(pop-i))
    return sum(1-prob for prob in missed.values())


def controls(tickets, months):
    totals, resolved, wins = Counter(), Counter(), Counter()
    for e, _, sym, _, _, _, grade, peak in tickets:
        mo = months[e]
        totals[mo] += 1
        resolved[mo] += int(grade >= 0)
        if grade == 3:
            wins[mo, sym, peak] += 1
    return totals, resolved, wins


def selected(tickets, scores, arm):
    if not arm:
        return tickets
    v = scores[:, SELECT.index(arm)]
    return [(tickets[i][0], (-float(v[i]), tickets[i][1]), *tickets[i][2:]) for i in np.flatnonzero(v >= 0)]


def stress(orders, prices, hi, writeoff=False):
    """Same account as w.account for full exits. Settle outstanding sales by the next entry."""
    cash, cost = 10000., 2*a.COST
    active = {}
    last = None
    for t, _, s, y, x, cutoff, *_ in orders:
        assert y == x
        if t != last:
            for sym, (qty, due, bound) in list(active.items()):
                if due <= t:
                    if due == bound:
                        price = 0. if writeoff and due < hi else prices[sym][1][due-1]
                    else:
                        price = prices[sym][0][due]
                    cash += qty*price*(1-cost)
                    del active[sym]
            equity = cash+sum(v[0]*prices[k][0][t]*(1-cost) for k, v in active.items())
            last = t
        if len(active) < 10 and cash > 1e-9 and s not in active:
            paid = min(cash, .1*equity)
            active[s] = paid/(prices[s][0][t]*(1+cost)), x, cutoff
            cash -= paid
    for sym, (qty, due, bound) in active.items():
        if due == bound:
            price = 0. if writeoff and due < hi else prices[sym][1][due-1]
        else:
            price = prices[sym][0][due]
        cash += qty*price*(1-cost)
    return cash/10000-1


def forecast_metrics(raw, forecast, times, hi):
    ok = training(times, raw, hi) & np.isfinite(forecast[:, 0])
    if not ok.any():
        return {}
    metrics = {}
    for j, horizon in enumerate(DAYS):
        y = raw[ok, 15+j]
        v, ref = forecast[ok, j], forecast[ok, 4+j]
        metrics[horizon] = dict(n=len(y), positive=int(y.sum()), brier=np.mean((y-v)**2),
                                reference=np.mean((y-ref)**2))
    return metrics


def run(group, name, prices, lo, hi, previous, months):
    tag = group+"_"+name
    stream = proposals(group, name)
    raw = np.load(OUT/(tag+".npy"), allow_pickle=False)
    with np.load(OUT/(tag+".npz"), allow_pickle=False) as z:
        scores, forecast = z["scores"], z["forecast"]
    times = np.array([v[0] for v in stream])
    metrics = forecast_metrics(raw, forecast, times, hi)
    advanced = [(v[0], v[1], v[2], int(x), int(x), v[5], int(g), int(k))
                for v, (x, g, k) in zip(stream, raw[:, -3:])]
    assert all(v[0] < v[4] <= u[4] for u, v in zip(stream, advanced))
    refs = [controls(t, months) for t in (stream, advanced)]
    arms = {}
    for key in ARMS:
        warning_on = "E" in key
        selector = key.replace("E", "")
        orders = selected(advanced if warning_on else stream, scores, selector)
        totals, resolved, wins = refs[warning_on]
        counts = Counter(months[v[0]] for v in orders)
        expected = expected_unique(totals, counts, wins)
        den = sum(n*resolved[k]/totals[k] for k, n in counts.items())
        summary = w.score(orders)
        port, fills = w.account(orders, prices, lo, hi, a.COST)
        port.update(w.score(fills))
        ordered = sorted(orders)
        port["stress"] = stress(ordered, prices, hi)
        port["gap_loss"] = stress(ordered, prices, hi, True) if port["interrupted"] else port["stress"]
        if not key:
            old = previous["arms"]["UP"]
            assert all(old[k] == v for k, v in summary.items())
            assert all(abs(old["portfolio"][k]-v) < 1e-7 for k, v in port.items()), tag
        n_advanced = sum(advanced[i][4] < stream[i][4] for i in (
            np.flatnonzero(scores[:, SELECT.index(selector)] >= 0) if selector else range(len(stream)))) if warning_on else 0
        arms[key or "UP"] = dict(summary, portfolio=port, expected=expected, expected_known=den,
                                 random=a.ratio(expected, den), changed=n_advanced)
        if name == "continuous":
            save("fills_"+group+"_"+(key or "UP"), fills)
    result = dict(arms=arms, forecast=metrics, available={k: int(np.isfinite(scores[:, j]).sum())
                                                         for j, k in enumerate(SELECT)})
    result.update({k: previous[k] for k in ("pairs", "start", "end", "trends", "btc")})
    save(tag, result)
    print(tag, [(key, v["portfolio"]["full"]) for key, v in arms.items() if key in
                ("UP", "A", "B", "C", "D", "E", "ABCDE")], flush=True)
    return result


def verdict(data, key):
    if key == "UP":
        return "reference"
    economic = True
    for name in ("validation", "test"):
        window = data["external"][name]
        row, base = window["arms"][key], window["arms"]["UP"]["portfolio"]
        p = row["portfolio"]
        if p["known"] < 100 or row["random"] is None:
            return "unknown"
        if (p["full"] <= base["full"] or p["precision"] <= base["precision"]
                or row["precision"] <= row["random"]):
            return "reject"
        economic &= p["dd"] <= .25
        economic &= all(p[k] > max(0, base[k], window["btc"]) for k in ("net", "stress"))
    return "economic_shadow" if economic else "shadow_only"


def replay():
    previous = read("results", w.OUT)
    sources = read("manifest", w.OUT)["sources"]
    data = {}
    with np.load(w.OUT/"bars.npz", allow_pickle=False) as cache:
        for group in ("external", "design"):
            bars = {s: cache[s] for s in sources if sources[s]["design"] == (group == "design")}
            limits = w.windows(bars)
            prices = {}
            for sym, z in bars.items():
                times = (z[:, 0]/a.STEP).astype(int)
                marks = np.full((2, times[-1]+1), np.nan)
                marks[:, times] = z[:, [1, 4]].T
                prices[sym] = marks[0], marks[1]
            del bars
            months = (np.arange(limits["full"][1]+1)*a.STEP).astype("datetime64[ms]").astype("datetime64[M]").astype(int)
            data[group] = {k: run(group, k, prices, *limits[k], previous[group][k], months)
                           for k in ("validation", "test", "continuous", "discovery", "full")}
            del prices
    data["verdict"] = {k: verdict(data, k) for k in data["external"]["full"]["arms"]}
    save("results", data)
    save("code", {v.__name__: a.digest(Path(v.__file__)) for v in (a, w, sys.modules[__name__])})
    print(Counter(data["verdict"].values()))


if __name__ == "__main__":
    prepare()
    extract()
    fit()
    replay()
