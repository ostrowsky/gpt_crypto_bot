"""Uncapped P6 sale timing only. See docs/specs/p6-crest.md."""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_swing_progression as p6
from audit_swing_progression import a, cap, life, m, r, s, u, w

OUT = a.ROOT / ".runtime/p6_crest_20261218"
FEATURES = ("days", "size_sd", "sd", "age_of_high", "drop_atr", "retention",
            "return_4h", "return_12h", "return_24h", "return_72h", "acceleration",
            "wick", "location", "volume", "range_atr", "distance_early", "new_high")


def save(name, obj):
    (OUT/(name+".json")).write_text(json.dumps(obj, default=np.generic.item, allow_nan=False), encoding="utf8")


def read(name):
    return s.read(name, OUT)


def origins(c, sd, warm, reversal=2.5):
    """Running low at each CLOSED candle, with no backward revision."""
    low = high = warm
    log = np.log(c)
    out = np.full(len(c), warm, dtype=int)
    for j in range(warm+1, len(c)):
        if log[j] > log[high]:
            high = j
        if log[high]-log[j] >= reversal*sd[low] or log[j] <= log[low]:
            low = high = j
        out[j] = low
    return out


def observed(bottom, sd, age, high, before, buy):
    third = bottom*(high/bottom)**(1/3)
    return (age >= 24 and high >= bottom*max(1.08, np.exp(4*sd))
            and before < third and bottom <= buy <= third)


def cues(p, j, low, k, before, buy):
    o, c, h, l, sd, atr, vol = (p[key] for key in ("o", "c", "h", "l", "sd", "atr", "v"))
    peak, last, bottom = c[k], c[j], c[low]
    size = np.log(peak/bottom)/sd[low]
    drop = (peak-last)/atr[j]
    span = max(1e-15, h[j]-l[j])
    wick = (h[j]-max(o[j], last))/span
    volume = vol[j]/max(1e-15, vol[j-6:j].mean())
    day = np.log(c[j-5:j+1]/c[j-11:j-5])/sd[j-5:j+1]
    fast = day[-1] >= 1 or day.max() >= 2
    weak = last < c[j-1] and (drop >= .5 or c[j-1] < c[j-2])
    surge = size >= 6 and day[-1] >= 2 and volume >= 2
    style = (j == k and wick >= .4 and volume >= 2 if fast
             else (p["t"][j]+1) % 3 == 0 and last < c[j-3])
    speed = [np.log(last/c[j-n])/sd[j] for n in (1, 3, 6, 18)]
    f = [(j-low)/6, size, sd[j], j-k, drop, (last-bottom)/(peak-bottom), *speed,
         speed[2]-np.log(c[j-6]/c[j-12])/sd[j], wick, (last-l[j])/span,
         np.log1p(volume), span/atr[j], np.log(peak/bottom)/3-np.log(max(before, buy)/bottom),
         float(j == k)]
    return bool(weak), bool(surge), bool(style), f


def trace(p, origin, e, stop):
    """Return potential actions. A P6 trigger is consumed only when it fires."""
    c, sd, o = p["c"], p["sd"], p["o"]
    low = origin[e-1]
    buy, bottom = o[e], c[low]
    if buy < bottom:
        return stop, stop, []
    k = low+int(np.argmax(c[low:e]))
    before = c[k]
    guard = buy*np.exp(-sd[e-1])
    delayed = timeout = stop
    zones = []
    for j in range(e, len(c)-1):
        x = j+1
        if origin[j] != low:
            if x > stop:
                timeout = x
                delayed = min(delayed, x)
            break
        if c[j] > c[k]:
            k = j
        mature = observed(bottom, sd[low], k-low, c[k], before, buy)
        if mature and c[j] >= bottom+.8*(c[k]-bottom) and c[j]*(1-a.COST) > buy*(1+a.COST):
            zones.append((x, *cues(p, j, low, k, before, buy)))
        if x == stop:
            if mature or c[j] <= guard:
                break
            guard = max(guard, c[j]*np.exp(-sd[e-1]))
            delayed = timeout = min(stop+42, len(c))
        elif x > stop:
            if x >= timeout or c[j] <= guard:
                timeout = x
                delayed = min(delayed, x)
                break
            if mature and c[j] < bottom+.90*(c[k]-bottom):
                delayed = min(delayed, x)
    return delayed, timeout, zones


def labels(name):
    return {(t+3, sym): v[0][3] for t, _, sym, _, _, _, *v in cap.read("inputs_"+name) if v}


def prepare():
    OUT.mkdir(exist_ok=True)
    for mod in (p6, a, cap, life, m, r, s, u, w):
        assert a.digest(Path(mod.__file__)) == p6.read("code")[mod.__name__]
    info = s.read("inputs")
    assert a.digest(w.OUT/"bars.npz") == info["bars"] and a.digest(s.OUT/"volume.npz") == info["volume"]
    jobs = defaultdict(lambda: defaultdict(list))
    streams = {n: [] for n in p6.WINDOWS}
    for name in streams:
        truth = labels(name)
        for t, rank, sym, _, x, limit, g, peak in p6.read("P6_"+name):
            jobs[sym][t].append((name, rank, x, limit, truth[t, sym], g, peak))
    data, coverage = [], defaultdict(list)
    for i, (sym, p, warm) in enumerate(life.segments()):
        start = int(p["t"][0])
        end = start+len(p["c"])
        coverage[sym].append([start+warm, end])
        origin = origins(p["c"], p["sd"], warm)
        # Resolution and grades are for training/evaluation only.
        reset = life.resolution(p["c"][warm:], p["sd"][warm:])
        for t, items in jobs[sym].items():
            if not start+warm < t < end:
                continue
            e = t-start
            longest = max(items, key=lambda z: z[3])
            stop = longest[2]
            delayed, timeout, zones = trace(p, origin, e, stop-start)
            decisions = []
            for x, weak, surge, style, f in zones:
                at = x+start
                idx = len(data)
                y, ready = -1, -1
                if longest[0] == "full" and reset[e-warm] >= 0:
                    g, _ = cap.grade(longest[4], at, end, p["o"][e], p["o"][x])
                    assert g >= 0
                    y = int(g == 3)
                    ready = max(at+1, start+warm+int(reset[e-warm])+1)
                data.append([ready, y, *f, at])
                decisions.append([at, weak, surge, style, idx])
            for name, rank, sale, limit, truth, g, peak in items:
                assert sale == min(limit, stop) and limit <= end
                paths = [sale, min(limit, start+delayed), min(limit, start+timeout)]
                stream = [z for z in decisions if z[0] < limit]
                streams[name].append([t, rank, sym, limit, paths, stream, truth, g, peak])
        if i % 250 == 0:
            print("segments", i, len(data), flush=True)
    assert coverage == {k: [v[:2] for v in z] for k, z in life.read("coverage").items()}
    assert len(coverage) == 659
    for name, rows in streams.items():
        rows.sort(key=lambda v: v[:3])
        assert len(rows) == len(p6.read("P6_"+name))
        save("inputs_"+name, rows)
    np.save(OUT/"bars.npy", np.asarray(data))
    print("prepared", len(data), flush=True)

def train():
    data = np.load(OUT/"bars.npy", allow_pickle=False)
    assert np.isfinite(data).all() and data.shape[1] == len(FEATURES)+3
    ready = data[:, 0] >= 0
    assert np.all(data[ready, 0] > data[ready, -1])
    models, evidence = r.fit_samples(data[ready, :-1], 0, 300)
    forecasts = np.full(len(data), -1.)
    years = 2017+np.searchsorted(m.BOUND, data[:, -1], side="right")
    for year, (model, _) in models.items():
        assert evidence[year]["last"] <= evidence[year]["cutoff"]
        idx = years == year
        forecasts[idx] = r.predict(model, data[idx, 2:-1])
    late = (data[:, -1] >= m.BOUND[-1]) & ready
    assert np.all(forecasts[late] >= 0)
    y, pred = data[late, 1], forecasts[late]
    pri = evidence[2024]["prior"]
    contrasts = {}
    for j, key in enumerate(FEATURES):
        feature = data[late, j+2]
        contrasts[key] = dict(positive=float(np.median(feature[y == 1])),
                              negative=float(np.median(feature[y == 0])))
    selected = pred >= .5
    save("fit", dict(features=FEATURES, training=evidence, n=len(y), hits=int(y.sum()),
                     brier=np.mean((pred-y)**2), naive=np.mean((pri-y)**2), prior=pri,
                     selected=int(selected.sum()), selected_hits=int(y[selected].sum()),
                     medians=contrasts))
    return forecasts


def decide(row, forecasts, key):
    base, delayed, _ = row[4]
    target = delayed if "A" in key else base
    for at, weak, surge, style, idx in row[5]:
        if at >= target:
            break
        if (("B" in key and weak) or ("C" in key and surge)
                or ("D" in key and forecasts[idx] >= .5) or ("E" in key and style)):
            return at
    return target


def ticket(row, at, prices, lag=0):
    t, rank, sym, end = row[:4]
    x = min(end, at+lag)
    start, o, _, _ = prices[sym]
    g, peak = cap.grade(row[6], x, end, o[t-start], o[x-start] if x < end else None)
    return (t, rank, sym, x, x, end, g, peak)


def measure(tickets, base, prices):
    q = w.score(tickets)
    tags = Counter(p6.disposition(tickets).values())
    assert sum(tags.values()) == q["early"]
    signed = [(v[4]-v[7]-1)*4 for v in tickets if v[6] == 3]
    returns, times = [], []
    for t, _, sym, _, x, end, _, _ in tickets:
        if x < end:
            start, o, _, _ = prices[sym]
            returns.append(o[x-start]*(1-a.COST)/(o[t-start]*(1+a.COST))-1)
            times.append((x-t)*4)
    q.update(misses=tags, paired=p6.paired(base, tickets), hours=np.median(times),
             executed=len(times), median_net=np.median(returns), losing=sum(v < 0 for v in returns),
             hit_hours=np.median(np.abs(signed)) if signed else None,
             conversion=a.ratio(q["full"], q["early"]))
    return q


def named(key):
    return key or "P6"


def eligible(data, parent, key):
    for name in ("full", *p6.LATE):
        b, q = (data[name]["arms"][k] for k in (parent, key))
        if (min(b["known"], q["known"]) < 100 or q["full"] <= b["full"]
                or q["precision"] <= b["precision"] or q["vs_parent"]["net"] <= 0):
            return False
    return True


def matched(rows, old, new, prices, extension):
    # Expected unique successes for independent uniform times per entry.
    # This is an intentionally non-tradable timing control.
    miss = defaultdict(lambda: 1.)
    change = removed = added = n = 0
    for row, prev, cur in zip(rows, old, new):
        if prev[4] == cur[4]:
            draws = [prev]
        else:
            change += 1
            if extension:
                draws = [ticket(row, row[4][2], prices)]
            else:
                draws = [ticket(row, z[0], prices) for z in row[5] if z[0] <= prev[4]]
                assert draws
            removed += int(prev[6] == 3)
            added += int(cur[6] == 3)
        n += sum(v[6] >= 0 for v in draws)/len(draws)
        for k, count in Counter((v[2], v[7]) for v in draws if v[6] == 3).items():
            miss[k] *= 1-count/len(draws)
    expected = sum(1-p for p in miss.values())
    return dict(changed=change, before_hits=removed, after_hits=added, expected=expected,
                expected_known=n, expected_precision=a.ratio(expected, n))


def simulate(rows, pred, key, prices):
    return [ticket(row, decide(row, pred, key), prices) for row in rows]


def replay():
    forecasts, prices = train(), cap.market()
    source = {name: read("inputs_"+name) for name in p6.WINDOWS}
    data = {}
    for name, rows in source.items():
        ref = p6.read("checkpoint")["windows"][name]
        baseline = simulate(rows, forecasts, "", prices)
        assert [list(v) for v in baseline] == p6.read("P6_"+name)
        assert w.score(baseline) == ref["signals"]
        arms = {}
        for key in r.KEYS:
            trades = simulate(rows, forecasts, key, prices)
            arms[named(key)] = measure(trades, baseline, prices)
        data[name] = dict(arms=arms, trends=ref["trends"])
        print(name, [(k, q["full"]) for k, q in arms.items() if len(k) <= 2], flush=True)
    steps, parent = [], ""
    for step in "ABCDE":
        key = parent+step
        for name, rows in source.items():
            old, new = [simulate(rows, forecasts, k, prices) for k in (parent, key)]
            q = data[name]["arms"][key]
            q["vs_parent"] = p6.paired(old, new)
            q["control"] = matched(rows, old, new, prices, step == "A")
        keep = eligible(data, named(parent), key)
        steps.append(dict(step=step, parent=named(parent), key=key, keep=keep))
        if keep:
            parent = key
    for name, out in data.items():
        save(name, out)
    save("sequence", dict(steps=steps, retained=named(parent)))
    print(steps, flush=True)
    return parent

def sensitivity():
    data = np.load(OUT/"bars.npy", allow_pickle=False)
    models, _ = r.fit_samples(data[data[:, 0] >= 0, :-1], 0, 300)
    prices = cap.market()
    jobs = defaultdict(lambda: defaultdict(list))
    for name in p6.WINDOWS:
        for row in read("inputs_"+name):
            jobs[row[2]][row[0]].append((name, row))
    results = {}
    for sym, p, warm in life.segments():
        start = int(p["t"][0])
        end = start+len(p["c"])
        if not jobs[sym]:
            continue
        for reversal in (2., 3.):
            origin = origins(p["c"], p["sd"], warm, reversal)
            for t, batch in jobs[sym].items():
                if not start+warm < t < end:
                    continue
                stop = max(row[4][0] for _, row in batch)
                delayed, _, zones = trace(p, origin, t-start, stop-start)
                sale = delayed+start
                for x, weak, surge, _, f in zones:
                    if x+start >= sale:
                        break
                    if weak or surge or life.forecast(models, x+start, f)[0] >= .5:
                        sale = x+start
                        break
                for name, row in batch:
                    results.setdefault(name, defaultdict(list))[str(reversal)].append(ticket(row, sale, prices))
    out = {}
    for name, variants in results.items():
        base = list(map(tuple, p6.read("P6_"+name)))
        out[name] = {k: measure(sorted(rows), base, prices) for k, rows in variants.items()}
        print(name, [v["full"] for v in out[name].values()], flush=True)
    save("sensitivity", out)

def hazard_calibration(rows, active):
    # Same expected number of early closes in discovery as retained vs A.
    counts = np.array([sum(z[0] < row[4][1] for z in row[5]) for row in rows])
    target = sum(v[4] < row[4][1] for row, v in zip(rows, active))
    assert 0 <= target <= np.sum(counts > 0)
    lo, hi = 0., 1.
    for _ in range(48):
        prob = (lo+hi)/2
        if (1-(1-prob)**counts).sum() < target:
            lo = prob
        else:
            hi = prob
    return dict(probability=hi, count=target, available=int(np.sum(counts > 0)))


def hazard_control(rows, prices, probability):
    expected = known = 0.
    missed = defaultdict(lambda: 1.)
    for row in rows:
        base = row[4][1]
        pending = 1.
        hit = 0.
        for x, *_ in row[5]:
            if x >= base:
                break
            v = ticket(row, x, prices)
            weight = pending*probability
            hit += weight*(v[6] == 3)
            known += weight*(v[6] >= 0)
            pending *= 1-probability
        v = ticket(row, base, prices)
        known += pending*(v[6] >= 0)
        hit += pending*(v[6] == 3)
        if hit > 0:
            missed[row[2], row[6][0]] *= 1-hit
        expected += 1-pending
    total = sum(1-v for v in missed.values())
    return dict(expected=total, known=known, accelerated=expected, precision=a.ratio(total, known))


def immediate(row, extension):
    stop = row[4][int(extension)]
    return min(stop, row[5][0][0]) if row[5] else stop


def compare_sets(before, after):
    return dict(n=len(before), early=w.score(before)["early"], base=w.score(before)["full"],
                candidate=w.score(after)["full"], **p6.paired(before, after))


def partition(before, after, key):
    parts = defaultdict(lambda: ([], []))
    for x, y in zip(before, after):
        left, right = parts[key(x)]
        left.append(x)
        right.append(y)
    return {name: compare_sets(*sides) for name, sides in parts.items()}


def guarded(row, sale, prices):
    t, _, sym, end, paths = row[:5]
    stop = paths[0]
    if sale <= stop or stop >= end:
        return sale
    start, o, c, _ = prices[sym]
    if c[stop-start-1]*(1-a.COST) <= o[t-start]*(1+a.COST):
        return stop
    return sale


def loss_effect(base, final, prices):
    group = defaultdict(list)
    for before, after in zip(base, final):
        t, _, sym, _, x, end, g, _ = before
        y = after[4]
        if max(x, y) >= end or min(g, after[6]) < 0:
            continue
        start, o, _, _ = prices[sym]
        pair = [(o[j-start]/o[t-start])*(1-a.COST)/(1+a.COST)-1 for j in (x, y)]
        group["non_early" if g == 0 else "early"].append(pair)
        if x < y:
            group["delayed"].append(pair)
    result = {}
    for key, rows in group.items():
        old, new = np.array(rows).T
        result[key] = dict(n=len(old), old_median=np.median(old), new_median=np.median(new),
                           worse=int(np.sum(new < old)), better=int(np.sum(new > old)),
                           losses_before=int(np.sum(old < 0)), losses_after=int(np.sum(new < 0)))
    return result


def inspect_results():
    pred, prices = train(), cap.market()
    keep = read("sequence")["retained"]
    discovery = read("inputs_discovery")
    config = hazard_calibration(discovery, simulate(discovery, pred, keep, prices))
    diagnostics = {}
    design = {k for k, v in s.read("manifest", w.OUT)["sources"].items() if v["design"]}
    assert len(design) == 105
    coins = {}
    for name in p6.WINDOWS:
        rows = read("inputs_"+name)
        base, final = [simulate(rows, pred, key, prices) for key in ("", keep)]
        assert w.score(final)["full"] == read(name)["arms"][keep]["full"]
        quick, plain = [[ticket(row, immediate(row, extend), prices) for row in rows]
                        for extend in (True, False)]
        delay = [[ticket(row, v[4], prices, 1) for row, v in zip(rows, trades)] for trades in (base, final)]
        restricted = [ticket(row, guarded(row, v[4], prices), prices) for row, v in zip(rows, final)]
        diagnostics[name] = dict(
            guard=measure(restricted, base, prices), loss=loss_effect(base, final, prices),
            lag=compare_sets(*delay), change=p6.change(base, final),
            split=partition(base, final, lambda v: "design" if v[2] in design else "external"),
            years=partition(base, final, lambda v: a.iso(v[0]*a.STEP)[:4]),
            hazard=hazard_control(rows, prices, config["probability"]),
            first=measure(quick, base, prices), plain=measure(plain, base, prices),
            vs_first=p6.change(quick, final))
        if name == "full":
            coins = partition(base, final, lambda v: v[2])
            with (OUT/"signals.csv").open("w", newline="", encoding="utf-8-sig") as f:
                writer = csv.writer(f)
                writer.writerow(["symbol", "entry_utc", "P6_exit_utc", "candidate_exit_utc", "P6_grade",
                                 "candidate_grade", "peak_utc", "first_zone_utc", "trigger"])
                for row, first, last in zip(rows, base, final):
                    def stamp(x):
                        return a.iso(x*a.STEP) if x and x < row[3] else ""
                    why = "P6" if last[4] == first[4] else "A"
                    for x, b, c, e, i in row[5]:
                        if x == last[4] and x < row[4][1]:
                            why = "".join(k for k, ok in zip("BCDE", (b, c, pred[i] >= .5, e)) if ok and k in keep)
                            break
                    writer.writerow([row[2], stamp(row[0]), stamp(first[4]), stamp(last[4]),
                                     first[6], last[6], stamp(last[7] or first[7]),
                                     stamp(row[5][0][0]) if row[5] else "", why])
    save("checks", dict(hazard=config, windows=diagnostics))
    coverage = life.read("coverage")
    with (OUT/"pairs.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        keys = list(next(iter(coins.values())))
        writer.writerow(["symbol", "group", "first_eligible", "end_exclusive", *keys])
        for symbol, parts in sorted(coverage.items()):
            writer.writerow([symbol, "design" if symbol in design else "external",
                             a.iso(parts[0][0]*a.STEP), a.iso(parts[-1][1]*a.STEP),
                             *(coins.get(symbol, {}).get(k, 0) for k in keys)])
    with (OUT/"matrix.csv").open("w", newline="", encoding="utf-8-sig") as f:
        for i, name in enumerate(p6.WINDOWS):
            report = read(name)
            for k, q in report["arms"].items():
                record = dict(window=name, variant=k, trends=report["trends"],
                              **{u: v for u, v in q.items() if not isinstance(v, dict)},
                              **{"exit_"+u: v for u, v in q["misses"].items()}, **q["paired"])
                if i == 0 and k == "P6":
                    writer = csv.DictWriter(f, list(record))
                    writer.writeheader()
                writer.writerow(record)
    save("code", {v.__name__: a.digest(Path(v.__file__)) for v in
                  (a, r, s, w, m, u, life, cap, p6, sys.modules[__name__])})


if __name__ == "__main__":
    prepare()
    replay()
    sensitivity()
    inspect_results()
