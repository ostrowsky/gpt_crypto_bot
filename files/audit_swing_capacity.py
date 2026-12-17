"""Offline ranking, rotation and notices. See docs/specs/swing-capacity.md."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import sys

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_swing_lifecycle as life
from audit_swing_lifecycle import a, r, w, m, s, u

OUT = a.ROOT / ".runtime/swing_capacity_20261217"
CLOCKS = ("direct", "confirmed")


def save(name, obj):
    (OUT/(name+".json")).write_text(json.dumps(obj, default=np.generic.item, allow_nan=False), encoding="utf8")


def read(name):
    return s.read(name, OUT)


def rolling(x, n):
    return np.r_[np.zeros(n-1), a.windows(x, n).sum(1)]


def lag(x, n):
    return np.r_[np.zeros(n), x[:-n]]


def indicators(p):
    """Index j holds the decision inputs after j has closed."""
    o, h, l, c, v = (p[k] for k in ("o", "h", "l", "c", "v"))
    span = np.maximum(h-l, 1e-15)
    loc = (c-l)/span
    up = v*(c > o)
    move = np.abs(np.diff(c, prepend=c[0]))
    efficiency = [(c-lag(c, n))/np.maximum(1e-15, rolling(move, n)) for n in (6, 12)]
    momentum = np.log(c)-lag(np.log(c), 3)
    flow = rolling(up, 3)
    votes = np.sum([flow < lag(flow, 3), efficiency[0] < lag(efficiency[0], 6),
                    h-np.maximum(c, o) >= .4*span, momentum < lag(momentum, 3)], axis=0)
    mean_loc = rolling(loc, 3)/3
    strength = (np.log(c)-lag(np.log(c), 6))/p["sd"]+.5*efficiency[1]+mean_loc-.5
    share = rolling(up, 6)/np.maximum(1e-15, rolling(v, 6))
    return np.column_stack((strength, mean_loc, share)), np.flatnonzero(votes >= 3)


def features(p, e, rank, metrics):
    return np.r_[r.entry_features(p, e), float(rank == 0), metrics[e-1]]


def train():
    OUT.mkdir(exist_ok=True)
    info = s.read("inputs")
    assert a.digest(w.OUT/"bars.npz") == info["bars"] and a.digest(s.OUT/"volume.npz") == info["volume"]
    for key, digest in s.read("proposals").items():
        assert a.digest(w.OUT/(key+".json")) == digest
    for mod in (life, a, w, m, s, u, r):
        assert a.digest(Path(mod.__file__)) == life.read("code")[mod.__name__]
    orders = life.candidates("full")
    samples = []
    legs = set()
    for sym, p, warm in life.segments():
        metrics, _ = indicators(p)
        origin = int(p["t"][0])
        reset = life.resolution(p["c"][warm:], p["sd"][warm:])
        for stamp, rank, _, _, x, end, grade, peak in orders.get(sym, []):
            e = stamp-origin
            if not warm < e < len(metrics) or grade < 0:
                continue
            known = reset[e-warm]
            assert known >= 0 and x < end
            if grade > 0:
                legs.add((sym, peak))
            ready = max(x+1, origin+warm+int(known)+1)
            samples.append([ready, int(grade > 0), *features(p, e, rank, metrics), stamp])
    assert len(legs) == 7909 and len(samples) == 70092
    np.save(OUT/"training.npy", np.asarray(samples))
    print("training", len(samples), len(legs), flush=True)


def fit():
    raw = np.load(OUT/"training.npy", allow_pickle=False)
    data = raw[:, :-1]
    assert np.isfinite(data).all()
    fitted, stats = r.fit_samples(data, 0, 300)
    models = {}
    for year, (model, _) in fitted.items():
        v = stats[year]
        x = data[data[:, 0] <= v["cutoff"], 2:]
        cut = np.quantile(r.predict(model, x), .75)
        v["cut"] = cut
        models[year] = model, cut
    late = data[raw[:, -1] >= m.BOUND[-1]]
    prob = r.predict(models[2024][0], late[:, 2:])
    keep = prob >= models[2024][1]
    forecast = u.quality(models[2024][0], late, stats[2024]["prior"])
    save("forecast", dict(train=stats, late=forecast, selected=int(keep.sum()),
                          selected_hits=int(late[keep, 1].sum()), positives=int(data[:, 1].sum())))
    return models


def exhaustion(p, e, due, votes):
    buy, sd = p["o"][e], p["sd"][e-1]
    threshold = buy*max(1.06, np.exp(3*sd))
    for j in votes[np.searchsorted(votes, e):]:
        if j >= due-1:
            break
        peak = p["c"][e:j+1].max()
        if peak >= threshold and p["c"][j] >= peak*np.exp(-sd):
            return int(j+1)
    return due


def label(p, e, lookup, known, origin):
    # Historical scoring descriptor. No live decision consumes this field.
    if e > known:
        return None
    leg = lookup.get(e)
    if not leg:
        return []
    b, k, _ = leg
    bottom, top = p["c"][b], p["c"][k]
    if not bottom <= p["o"][e] <= bottom*(top/bottom)**(1/3):
        return []
    return [k+origin, bottom+.8*(top-bottom)]


def grade(truth, x, bound, buy, sale):
    if x >= bound or truth is None:
        return -1, 0
    if not truth:
        return 0, 0
    peak, floor = truth
    if abs(x-peak-1) > 6:
        return 1, peak
    return 2+int(sale >= floor and sale*(1-a.COST) > buy*(1+a.COST)), peak


def prepare():
    models = fit()
    limits = m.read("limits")
    jobs = defaultdict(lambda: defaultdict(list))
    results = {n: [] for n in life.PERIODS}
    for name in life.PERIODS:
        for t, rank, sym, end, _, _, ok, fast, slow in life.read("paths_"+name):
            jobs[sym][t].append((name, rank, end, fast[0], slow[0] if ok else None))
    prices = {}
    coverage = defaultdict(list)
    for i, (sym, p, warm) in enumerate(life.segments()):
        times = p["t"]
        origin = int(times[0])
        metrics, votes = indicators(p)
        coverage[sym].append([origin+warm, int(times[-1])+1])
        prices.setdefault(sym, []).append(np.column_stack((times, p["o"], p["c"], metrics[:, 0])))
        labels = {}
        for t, items in jobs[sym].items():
            if t < origin or t > times[-1]:
                continue
            rank = items[0][1]
            _, keep = life.forecast(models, t, features(p, t-origin, rank, metrics))
            cache = {}
            for name, priority, end, fast, slow in items:
                assert rank == priority
                if name not in labels:
                    left = max(warm, limits["design_"+name][0]-origin)
                    labels[name] = m.labels(p, left, end-origin)
                variants = []
                for delay, event in ((0, fast), (3, slow)):
                    if event is None:
                        continue
                    e = t-origin+delay
                    x = e+event[0]
                    assert x <= end-origin
                    if (e, x) not in cache:
                        cache[e, x] = exhaustion(p, e, x, votes)
                    truth = label(p, e, *labels[name], origin)
                    prices_at_exit = p["o"][x] if x < end-origin else None
                    observed = grade(truth, origin+x, end, p["o"][e], prices_at_exit)
                    assert observed == tuple(event[1:]), (sym, t, observed, event)
                    variants.append([float(metrics[e-1, 0]), x+origin, cache[e, x]+origin, truth])
                results[name].append([t, rank, sym, end, keep, *variants])
        if i % 250 == 0:
            print("prepared", i, flush=True)
    assert dict(coverage) == {k: [v[:2] for v in z] for k, z in life.read("coverage").items()}
    np.savez(OUT/"prices.npz", **{k: np.vstack(v) for k, v in prices.items()})
    for name, rows in results.items():
        rows.sort(key=lambda v: v[:3])
        assert len(rows) == life.read(name)["arms"]["base"]["entries"]
        save("inputs_"+name, rows)

def market():
    # Local columns are open, close, and strength at the preceding close.
    prices = {}
    with np.load(OUT/"prices.npz", allow_pickle=False) as z:
        for sym in z.files:
            data = z[sym]
            first = int(data[0, 0])
            indices = data[:, 0].astype(int)-first
            grid = np.full((3, indices[-1]+1), np.nan)
            grid[:2, indices] = data[:, 1:3].T
            grid[2, indices[1:]] = data[:-1, 3]
            prices[sym] = first, *grid
    return prices


def proposals(rows, prices, delay, warning):
    stream = []
    for v in rows:
        if delay and len(v) < 7:
            continue
        t, rank, sym, end, keep = v[:5]
        t += delay
        strength, due, early, truth = v[6 if delay else 5]
        x = early if warning else due
        origin, o, _, _ = prices[sym]
        sale = o[x-origin] if x < end else None
        g, peak = grade(truth, x, end, o[t-origin], sale)
        stream.append((t, rank, sym, x, x, end, g, peak, strength, truth, keep))
    return stream


def select(stream, key):
    allowed = [v for v in stream if "E" not in key or v[10]]
    if "A" not in key:
        return allowed, allowed
    selected = []
    counts = Counter()
    for v in sorted(allowed, key=lambda item: (item[0], -item[8], item[1], item[2])):
        if counts[v[0]] < 2:
            selected.append(v)
            counts[v[0]] += 1
    return allowed, selected


def victim(active, prices, t, challenger):
    weak = []
    for sym, (_, v, _) in active.items():
        if t-v[0] < 6:
            continue
        origin, o, c, strength = prices[sym]
        j = t-origin
        value = strength[j]
        if value < 0 and c[j-1] < o[v[0]-origin] and challenger >= value+1:
            weak.append((value, sym))
    return min(weak)[1] if weak else None


def account(orders, prices, lo, hi, rotate, cost, writeoff=False, ledger=True):
    cash = peak = 10000.
    active, fills = {}, []
    swaps = interrupted = 0
    dd = 0.
    by_time = defaultdict(list)
    for v in orders:
        by_time[v[0]].append(v)
    # Stress accounts only require valuation on decision and settlement bars.
    ticks = range(lo, hi+1) if ledger else sorted(set(by_time) | {v[4] for v in orders})
    for t in ticks:
        for sym, (qty, v, _) in list(active.items()):
            if t == v[4]:
                start, o, c, _ = prices[sym]
                if t == v[5]:
                    interrupted += int(t < hi)
                    price = 0. if writeoff and t < hi else c[t-start-1]
                else:
                    price = o[t-start]
                cash += qty*price*(1-cost)
                del active[sym]
        initial = cash+sum(qty*prices[sym][1][t-prices[sym][0]]*(1-cost)
                           for sym, (qty, _, _) in active.items())
        equity = initial
        swapped = False
        for v in by_time.get(t, ()):
            sym = v[2]
            if sym in active:
                continue
            if len(active) == 10:
                if not rotate or swapped:
                    break
                old = victim(active, prices, t, v[8])
                if old is None:
                    continue
                qty, previous, ix = active.pop(old)
                start, o, _, _ = prices[old]
                sale = o[t-start]
                cash += qty*sale*(1-cost)
                if ledger:
                    g, peak_id = grade(previous[9], t, previous[5], o[previous[0]-start], sale)
                    fills[ix] = (*previous[:3], t, t, previous[5], g, peak_id)
                swaps += 1
                swapped = True
            if cash <= 1e-9:
                continue
            paid = min(.10*initial, cash)
            start, o, _, _ = prices[sym]
            qty = paid/(o[t-start]*(1+cost))
            cash -= paid
            equity -= paid*(1-(1-cost)/(1+cost))
            active[sym] = qty, v, len(fills)
            if ledger:
                fills.append(v[:8])
        assert 0 <= cash and len(active) <= 10 and np.isfinite(equity)
        peak = max(peak, equity)
        dd = max(dd, 1-equity/peak)
    assert not active
    return dict(net=cash/10000-1, dd=dd, interrupted=interrupted, swaps=swaps), fills


def random_control(pool, selected, bucket):
    total, resolved, wins = s.controls([v[:8] for v in pool], bucket)
    counts = Counter(bucket[v[0]] for v in selected)
    n = sum(draw*resolved[k]/total[k] for k, draw in counts.items())
    hits = s.expected_unique(total, counts, wins)
    return dict(full=hits, known=n, precision=a.ratio(hits, n))


def screen(data, key):
    if key == "base":
        return "reference"
    timing = funded = money = True
    for name in ("validation", "test"):
        z = data[name]
        row = z["arms"][key]
        base = z["arms"]["base"]["portfolio"]
        p, n = row["portfolio"], row["visible"]
        if min(base["known"], p["known"], n["known"]) < 100:
            return "unknown"
        select_ok = True
        if "A" in key or "E" in key:
            if row["random"]["precision"] is None:
                return "unknown"
            select_ok = row["signals"]["precision"] > row["random"]["precision"]
        timing &= select_ok and n["full"] > base["full"] and n["precision"] > base["precision"]
        funded &= select_ok and p["full"] > base["full"] and p["precision"] > base["precision"]
        money &= p["dd"] <= .25 and all(p[k] > max(0, base[k], z["btc"])
                                        for k in ("net", "stress", "gap_loss"))
    return dict(timing=bool(timing), funded=bool(funded), economic=bool(funded and money))

def period(name, clock, prices, rows):
    delay = 3 if clock == "confirmed" else 0
    lo, hi = m.read("limits")["design_"+name]
    previous = life.read(name)
    ref = previous["arms"]["B" if delay else "base"]
    months = (np.arange(hi+1)*a.STEP).astype("datetime64[ms]").astype("datetime64[M]").astype(int)
    ticks = np.arange(hi+1)
    arms = {}
    tag = clock+"_"+name
    for warning in (False, True):
        pool = proposals(rows, prices, delay, warning)
        if not warning:
            check = w.score(pool)
            assert all(check[k] == ref[k] for k in ("entries", "known", "early", "timed", "full"))
        else:
            mapping = {(v[0], v[2]): v[:8] for v in pool}
            paired = [mapping[v[0], v[2]] for v in base]
            effect = dict(w.score(paired), **r.compare(base, paired),
                          sooner=sum(v[4] < y[4] for v, y in zip(paired, base)))
        for filters in ("", "A", "E", "AE"):
            allowed, selected = select(pool, filters)
            random = random_control(pool, selected, months)
            scan = random_control(allowed, selected, ticks)
            signals = w.score(selected)
            for rotate in (False, True):
                key = "".join(sorted(filters+("D" if warning else "")+("B" if rotate else "")))
                port, fills = account(selected, prices, lo, hi, rotate, a.COST)
                for k in ("stress", "gap_loss"):
                    if k == "gap_loss" and not port["interrupted"]:
                        port[k] = port["stress"]
                    else:
                        port[k] = account(selected, prices, lo, hi, rotate, 2*a.COST,
                                          writeoff=k == "gap_loss", ledger=False)[0]["net"]
                port.update(w.score(fills))
                if not key:
                    base = fills
                    m.parity(port, ref["portfolio"], False)
                    assert abs(port["gap_loss"]-ref["portfolio"]["gap_loss"]) < 1e-7
                save("fills_"+tag+"_"+(key or "base"), fills)
                for separate in (False, True):
                    variant = "".join(sorted(key+("C" if separate else ""))) or "base"
                    visible = selected if separate else fills
                    arms[variant] = dict(portfolio=port, signals=signals, visible=w.score(visible),
                                         random=random, scan=scan, symbols=len({v[2] for v in visible}),
                                         funded=len({v[2] for v in fills}), delta=r.compare(base, visible),
                                         versus_fills=r.compare(fills, visible))
    assert len(arms) == 32
    out = {k: previous[k] for k in ("start", "end", "btc", "trends", "pairs")}
    out.update(arms=arms, watches=len(rows) if delay else 0, paired=effect)
    save(tag, out)
    print(tag, [(k, arms[k]["visible"]["full"], round(arms[k]["portfolio"]["net"], 4))
                for k in ("base", "A", "B", "C", "D", "E", "ABCDE")], flush=True)
    return out


def replay(clocks=CLOCKS):
    prices = market()
    for name in life.PERIODS:
        rows = read("inputs_"+name)
        for clock in clocks:
            period(name, clock, prices, rows)


def missed_exits(rows, confirmed):
    # One disposition per early leg. Prefer a complete, then timely,
    # then closest sale if multiple independent entries share a peak.
    best = {}
    for row in rows:
        if confirmed and not row[6]:
            continue
        elapsed, g, peak = row[8 if confirmed else 7][0]
        if g <= 0:
            continue
        offset = row[0]+(3 if confirmed else 0)+elapsed-peak-1
        key = row[2], peak
        if key not in best or (g, -abs(offset)) > (best[key][0], -abs(best[key][1])):
            best[key] = g, offset
    return Counter("captured" if g == 3 else "insufficient" if g == 2
                   else "before" if offset < -6 else "after" for g, offset in best.values())


def breakdown():
    details = {}
    for name in ("full", "continuous"):
        rows = life.read("paths_"+name)
        for clock in CLOCKS:
            tag = clock+"_"+name
            counts = missed_exits(rows, clock == "confirmed")
            signals = read(tag)["arms"]["C"]["signals"]
            assert sum(counts.values()) == signals["early"] and counts["captured"] == signals["full"]
            details[tag] = counts
    save("misses", details)


def summarize():
    breakdown()
    results = {clock: {name: read(clock+"_"+name) for name in life.PERIODS} for clock in CLOCKS}
    decisions = {clock: {k: screen(z, k) for k in z["full"]["arms"]} for clock, z in results.items()}
    save("decisions", decisions)
    save("code", {v.__name__: a.digest(Path(v.__file__)) for v in (a, r, s, w, m, u, life, sys.modules[__name__])})
    for clock, values in decisions.items():
        print(clock, Counter(str(v) for v in values.values()))


if __name__ == "__main__":
    train()
    prepare()
    replay()
    summarize()
