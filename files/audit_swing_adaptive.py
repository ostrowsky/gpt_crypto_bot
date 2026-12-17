"""P6 factorial and portfolio capacity test. See swing-adaptive.md."""
from collections import Counter, defaultdict
from pathlib import Path
from math import ceil, sqrt, isfinite
import json
import sys

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_swing_progression as p6
from audit_swing_progression import a, cap, life, m, r, s, u, w

OUT = a.ROOT / ".runtime/swing_adaptive_20261217"
MODES = ("fixed10", "adaptive", "fixed40", "reserve")


def save(name, value):
    (OUT/(name+".json")).write_text(json.dumps(value, default=np.generic.item, allow_nan=False), encoding="utf8")


def read(name):
    return s.read(name, OUT)


def first_pullback(p, e, x):
    high = p["o"][e]
    scale = np.exp(-p["sd"][e-1])
    dipped = False
    for value in p["c"][e:x]:
        if value >= high:
            if dipped:
                return False
            high = value
        elif value <= high*scale:
            dipped = True
    return bool(p["l"][x-6:x].min() > p["l"][x-12:x-6].min())


def protections(p, e, limit):
    buy, c = p["o"][e], p["c"]
    low = e-42+int(np.argmin(c[e-42:e]))
    bottom = c[low]
    mature = bottom*max(1.08, np.exp(4*p["sd"][low]))
    armed = p6.activation(p, e)
    peak, floor = buy, 0.
    b = d = limit
    for j in range(e, limit-1):
        if c[j] > peak:
            if peak >= armed:
                floor = max(floor, buy+.90*(c[j]-buy), c[j]-p["atr"][j])
            peak = c[j]
        if b == limit and j-low >= 24 and peak >= mature and peak > buy and buy < c[j] < bottom+.85*(peak-bottom):
            b = j+1
        if d == limit and c[j] < floor:
            d = j+1
        if b < limit and d < limit:
            break
    return b, d


def encounters(p, e, x, end):
    high = p["c"][e:x].max()
    buy, sd = p["o"][e], p["sd"][e-1]
    ok = x < end and p["c"][x-1] > buy and high >= buy*np.exp(2*sd)
    extra, features, first = x, None, False
    if ok:
        extra = p6.wait(p, e, x, end, high, "recovery")
        features = p6.features(p, e, x, high)
        first = first_pullback(p, e, x)
    b, d = protections(p, e, extra)
    return first, features, (x, extra, b, d)


def excursions(p, e, x):
    if x+18 > len(p["c"]):
        return None
    y = np.log(p["c"][x:x+18]/p["c"][x-1])/p["sd"][e-1]
    return np.clip([y.max(), -y.min()], 0, 6)


def assemble():
    OUT.mkdir(exist_ok=True)
    assert p6.read("checkpoint")["retained"] == "P6"
    for module in (p6, cap, life, a, m, r, w, s, u):
        assert a.digest(Path(module.__file__)) == p6.read("code")[module.__name__]
    info = s.read("inputs")
    assert a.digest(w.OUT/"bars.npz") == info["bars"] and a.digest(s.OUT/"volume.npz") == info["volume"]
    jobs = defaultdict(lambda: defaultdict(list))
    batches = {name: [] for name in p6.WINDOWS}
    for name in batches:
        truth = {(t+3, sym): k[0][3] for t, _, sym, _, _, _, *k in cap.read("inputs_"+name) if k}
        for t, rank, sym, _, sale, limit, g, peak in p6.read("P6_"+name):
            jobs[sym][t].append((name, rank, sale, limit, truth[t, sym], g, peak))
    starts, stops, coverage = [], [], defaultdict(list)
    for i, (sym, p, warm) in enumerate(life.segments()):
        origin, end = int(p["t"][0]), len(p["t"])
        coverage[sym].append([origin+warm, origin+end])
        metrics, _ = cap.indicators(p)
        reset = life.resolution(p["c"][warm:], p["sd"][warm:])
        for t, items in jobs[sym].items():
            e = t-origin
            if not warm < e < end:
                continue
            f = cap.features(p, e, items[0][1], metrics)
            cache = {}
            for name, rank, sale, limit, truth, g, peak in items:
                x = sale-origin
                assert e < x <= limit-origin <= end
                if (x, limit) not in cache:
                    cache[x, limit] = encounters(p, e, x, limit-origin)
                first, feat, paths = cache[x, limit]
                if name == "full":
                    if g >= 0:
                        assert reset[e-warm] >= 0 and sale < limit
                        ready = max(sale+1, origin+warm+int(reset[e-warm])+1)
                        starts.append([ready, int(g == 3), *f, t])
                    if feat is not None:
                        y = excursions(p, e, x)
                        if y is not None:
                            stops.append([sale+18, *y, *feat, sale])
                variants = []
                for j in paths:
                    at = min(j+origin, limit)
                    price = p["o"][j] if at < limit else None
                    variants.append([at, *cap.grade(truth, at, limit, p["o"][e], price)])
                assert variants[0] == [sale, g, peak]
                batches[name].append([t, rank, sym, limit, first, list(f), None if feat is None else list(feat), variants])
        if i % 400 == 0:
            print("segments", i, flush=True)
    assert coverage == {k: [v[:2] for v in z] for k, z in life.read("coverage").items()}
    assert len(starts) == 24244
    np.savez(OUT/"samples.npz", starts=starts, stops=stops)
    for name, rows in batches.items():
        rows.sort(key=lambda v: v[:3])
        assert len(rows) == p6.read("checkpoint")["windows"][name]["signals"]["entries"]
        save("inputs_"+name, rows)
    print("samples", len(starts), len(stops), flush=True)


def ridge(x, y):
    mu, sd = x.mean(0), np.maximum(x.std(0), 1e-10)
    z = np.clip((x-mu)/sd, -4, 4)
    mean = y.mean(0)
    beta = np.linalg.solve(z.T@z+100*np.eye(z.shape[1]), z.T@(y-mean))
    return mu, sd, mean, beta


def estimate(model, features):
    mu, scale, mean, beta = model
    return np.clip(mean+np.clip((features-mu)/scale, -4, 4)@beta, 0., 6.)


def fit():
    with np.load(OUT/"samples.npz", allow_pickle=False) as z:
        starts, stops = z["starts"], z["stops"]
    for arr in (starts, stops):
        assert np.isfinite(arr).all() and np.all(arr[:, 0] > arr[:, -1])
    trained, evidence = r.fit_samples(starts[:, :-1], 0, 300)
    entry, hold, counts = {}, {}, {}
    for year, cutoff in zip(m.YEARS, m.BOUND):
        if year in trained:
            model = trained[year][0]
            x = starts[starts[:, 0] <= cutoff, 2:-1]
            threshold = np.quantile(r.predict(model, x), .75)
            evidence[year]["cut"] = threshold
            entry[year] = model, threshold
        sample = stops[stops[:, 0] <= cutoff]
        if len(sample) >= 300:
            hold[year] = ridge(sample[:, 3:-1], sample[:, 1:3])
            counts[year] = dict(n=len(sample), last=sample[:, 0].max(), cutoff=cutoff)
    test = starts[starts[:, -1] >= m.BOUND[-1], :-1]
    quality = u.quality(entry[2024][0], test, evidence[2024]["prior"])
    late = stops[stops[:, -1] >= m.BOUND[-1]]
    pred, actual = estimate(hold[2024], late[:, 3:-1]), late[:, 1:3]
    save("fit", dict(E=evidence, C=counts, probability=quality, excursions=dict(
        n=len(late), mse=((pred-actual)**2).mean(0).tolist(),
        naive=((hold[2024][2]-actual)**2).mean(0).tolist())))
    return entry, hold

def decide(rows, entry, hold):
    for t, rank, sym, end, first, f, feat, paths in rows:
        score, keep = life.forecast(entry, t, f)
        year = u.year_for(paths[0][0])
        extend = False
        if feat is not None and year in hold:
            up, down = estimate(hold[year], np.asarray(feat))
            extend = up >= 1.25*down
        yield t, rank, sym, end, first, extend, score, keep, paths


def tickets(events, rules):
    selected = []
    for t, rank, sym, end, first, model, score, keep, paths in events:
        if "E" in rules and not keep:
            continue
        delay = ("A" in rules or "C" in rules) and ("A" not in rules or first) and ("C" not in rules or model)
        choice = paths[int(delay)]
        for i, key in enumerate("BD", 2):
            if key in rules and paths[i][0] < choice[0]:
                choice = paths[i]
        x, g, peak = choice
        priority = (-score, rank) if "E" in rules else rank
        selected.append((t, priority, sym, x, x, end, g, peak))
    return sorted(selected)


def slots(n):
    return min(40, max(10, ceil(sqrt(10*n))))


def schedule(rows, prices, lo, hi):
    # Union of overlapping intervals per pair. Prefix sum is the number
    # live at the open, identical to processing BUY and SELL online.
    demand = np.zeros(hi-lo+1, dtype=int)
    through = {}
    orders = [[] for _ in demand]
    for v in rows:
        t, _, sym, _, x, end = v[:6]
        assert lo <= t < x <= min(hi, end)
        left = max(through.get(sym, t), t)
        if left < x:
            demand[left-lo] += 1
            demand[x-lo] -= 1
            through[sym] = x
        start, o, c, _ = prices[sym]
        path = o[t-start:x-start]
        price = c[x-start-1] if x == end else o[x-start]
        orders[t-lo].append((v, path, price, x == end and x < hi))
    demand = demand.cumsum()
    assert demand[-1] == 0
    return orders, [slots(n) for n in demand]


def book(plan, lo, mode, cost, writeoff=False):
    orders, limits = plan
    # Only past purchases contribute at each index. No future marks,
    # release dates or grades are read when sizing or admitting a BUY.
    marked = np.zeros(len(orders))
    due = [0.] * len(orders)
    leaving = [0] * len(orders)
    held_until, fills = {}, []
    cash = peak = 10000.
    dd = fees = 0.
    active = occupied = maximum = interrupted = clipped = 0
    blocked = Counter()
    fixed = {"fixed10": 10, "adaptive": None, "fixed40": 40, "reserve": None}[mode]
    for j, batch in enumerate(orders):
        cash += due[j]
        active -= leaving[j]
        limit = fixed or limits[j]
        initial = cash+marked[j]
        for v, path, sale, gap in batch:
            sym = v[2]
            if held_until.get(sym, -1) > j:
                blocked["duplicate"] += 1
            elif active >= limit:
                blocked["slots"] += 1
            elif cash <= 1e-9:
                blocked["cash"] += 1
            else:
                target = (1./(40 if mode == "reserve" else limit))*initial
                paid = min(cash, target)
                clipped += int(paid < target-1e-9)
                qty = paid/(path[0]*(1+cost))
                cash -= paid
                k = held_until[sym] = v[4]-lo
                marked[j:k] += path*qty*(1-cost)
                value = 0. if gap and writeoff else qty*sale
                due[k] += value*(1-cost)
                fees += (qty*path[0]+value)*cost
                interrupted += int(gap)
                leaving[k] += 1
                active += 1
                fills.append(v)
        occupied += active
        maximum = max(active, maximum)
        equity = cash+marked[j]
        peak = max(peak, equity)
        dd = max(dd, 1-equity/peak)
        assert cash >= 0 and active <= (fixed or 40) and isfinite(equity)
    assert active == 0
    return dict(net=cash/10000-1, dd=dd, interrupted=interrupted, fees=fees, clipped=clipped,
                peak_slots=maximum, mean_slots=occupied/(len(orders)-1), blocked=blocked), fills


def simulate(rows, plan, lo, mode):
    q, fills = book(plan, lo, mode, a.COST)
    q.update(w.score(fills))
    q["stress"] = book(plan, lo, mode, 2*a.COST)[0]["net"]
    q["gap_loss"] = (book(plan, lo, mode, 2*a.COST, True)[0]["net"]
                     if q["interrupted"] else q["stress"])
    assert len(fills)+sum(q["blocked"].values()) == len(rows)
    q.update(pairs=len({v[2] for v in fills}))
    return q, fills


def period(name, prices, models):
    lo, hi = m.read("limits")["design_"+name]
    months = (np.arange(hi+1)*a.STEP).astype("datetime64[ms]").astype("datetime64[M]").astype(int)
    events = list(decide(read("inputs_"+name), *models))
    ref = p6.read("checkpoint")["windows"][name]
    old = p6.read(name)
    out = {k: old[k] for k in ("start", "end", "pairs", "trends", "btc")}
    arms, funded = {}, {}
    for key in r.KEYS:
        rows = tickets(events, key)
        if not key:
            base = rows
            assert w.score(base) == ref["signals"]
        pool = tickets(events, key[:-1]) if "E" in key else rows
        plan = schedule(rows, prices, lo, hi)
        modes, ledgers = {}, {}
        for mode in MODES:
            q, fills = simulate(rows, plan, lo, mode)
            if not key:
                funded[mode] = fills
                if mode == "fixed10":
                    m.parity(q, ref["portfolio"], False)
                    assert abs(q["gap_loss"]-ref["portfolio"]["gap_loss"]) < 1e-7
                    assert [list(v) for v in fills] == p6.read("ledger_"+name+"_P6")["fills"]
            if mode == "fixed10":
                fixed = fills
            q.update(vs_p6=r.compare(funded[mode], fills), vs_ten=r.compare(fixed, fills))
            modes[mode], ledgers[mode] = q, fills
        tag = key or "P6"
        arms[tag] = dict(signals=w.score(rows), modes=modes, misses=Counter(p6.disposition(rows).values()),
                         random=cap.random_control(pool, rows, months), delta=r.compare(base, rows))
        save("ledger_"+name+"_"+tag, ledgers)
        print(name, tag, arms[tag]["signals"]["full"], [v["full"] for v in modes.values()], flush=True)
    save(name, dict(out, arms=arms))


def replay(windows=p6.WINDOWS):
    prices, models = cap.market(), fit()
    for name in windows:
        period(name, prices, models)

def better(q, b):
    return (min(q["known"], b["known"]) >= 100 and q["full"] > b["full"]
            and q["precision"] > b["precision"])


def advance(data, key, parent):
    if data["full"]["arms"][key]["signals"]["full"] <= data["full"]["arms"][parent]["signals"]["full"]:
        return False
    for name in p6.LATE:
        arms = data[name]["arms"]
        candidate = arms[key]
        if not better(candidate["signals"], arms[parent]["signals"]):
            return False
        if "E" in key and candidate["signals"]["precision"] <= candidate["random"]["precision"]:
            return False
    return True


def gate(data, key, mode, ref_key, ref_mode):
    timing = money = True
    for name in p6.LATE:
        z = data[name]
        q = z["arms"][key]["modes"][mode]
        b = z["arms"][ref_key]["modes"][ref_mode]
        timing &= better(q, b)
        money &= q["dd"] <= .25 and all(q[k] > max(0., b[k], z["btc"]) for k in ("net", "stress", "gap_loss"))
    return dict(timing=timing, economic=timing and money)


def turnover(baseline, rows):
    ids = lambda group: {(v[0], v[2]) for v in group}
    old, new = ids(baseline), ids(rows)
    return dict(added=len(new-old), displaced=len(old-new), common=len(old & new),
                **r.compare(baseline, rows))


def admission(rows, ledger, identity):
    """Reconstruct a P6 decision from live demand and prior admissions."""
    t, _, sym = identity
    assert any(list(v[:3]) == identity for v in rows)
    n = len({v[2] for v in rows if v[0] <= t < v[4]})
    result = {}
    for mode, fills in ledger.items():
        active = {v[2] for v in fills if list(v[:3]) < identity and t < v[4]}
        limit = {"fixed10": 10, "fixed40": 40}.get(mode, slots(n))
        accepted = any(list(v[:3]) == identity for v in fills)
        reason = ("fill" if accepted else "duplicate" if sym in active
                  else "slots" if len(active) >= limit else "cash")
        result[mode] = dict(limit=limit, occupied=len(active), reason=reason)
    return dict(time=a.iso(t*a.STEP), symbol=sym, demand=n, modes=result)


def attribute(base, actual, by_buy):
    same = [by_buy[v[0], v[2]] for v in base]
    before, after, final = map(p6.hits, (base, same, actual))
    return dict(original=len(before), unchanged_buys=len(after), actual=len(final),
                exit_delta=len(after)-len(before), composition_delta=len(final)-len(after),
                turnover=turnover(base, actual), paired=p6.change(base, actual))


def summarize():
    import csv
    data = {n: read(n) for n in p6.WINDOWS}
    parent, steps = "P6", []
    for step in "ABCDE":
        key = ("" if parent == "P6" else parent)+step
        keep = advance(data, key, parent)
        steps.append(dict(key=key, parent=parent, keep=keep))
        if keep:
            parent = key
    screen, matrix = {}, []
    for key in data["full"]["arms"]:
        screen[key] = dict(signal=advance(data, key, "P6"),
                           elastic=gate(data, key, "adaptive", key, "fixed10"),
                           **{mode: gate(data, key, mode, "P6", mode) for mode in MODES})
        for name, z in data.items():
            row = z["arms"][key]
            for mode, q in row["modes"].items():
                cols = {k: v for k, v in q.items() if not isinstance(v, dict)}
                matrix.append(dict(window=name, rule=key, mode=mode, trends=z["trends"], btc=z["btc"],
                                   **{"signal_"+k: v for k, v in row["signals"].items()},
                                   random_precision=row["random"]["precision"], **cols,
                                   **{"blocked_"+k: q["blocked"].get(k, 0) for k in ("cash", "slots", "duplicate")},
                                   **{"vs10_"+k: v for k, v in q["vs_ten"].items()},
                                   **{"vsP6_"+k: v for k, v in q["vs_p6"].items()}))
    assert len(matrix) == 640
    with (OUT/"matrix.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, list(matrix[0]))
        writer.writeheader()
        writer.writerows(matrix)
    diagnostics = {}
    for name in data:
        ledger = read("ledger_"+name+"_P6")
        combined = read("ledger_"+name+"_AD")
        by_buy = {(v[0], v[2]): v for v in tickets(decide(read("inputs_"+name), {}, {}), "AD")}
        diagnostics[name] = {mode: dict(**turnover(ledger["fixed10"], rows),
                                       ad=attribute(rows, combined[mode], by_buy),
                                       paired=p6.change(ledger["fixed10"], rows),
                                       trx=[v for v in rows if v[2] == "TRXUSDT" and v[0] >= 124762])
                             for mode, rows in ledger.items()}
    coverage = life.read("coverage")
    counts = Counter(v[2] for v in read("inputs_full"))
    assert len(coverage) == 659
    with (OUT/"pairs.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["pair", "first_eligible_utc", "end_exclusive_utc", "segments", "buys", *MODES])
        positions = [Counter(v[2] for v in rows) for rows in read("ledger_full_P6").values()]
        for sym, segments in sorted(coverage.items()):
            writer.writerow([sym, a.iso(segments[0][0]*a.STEP), a.iso(segments[-1][1]*a.STEP),
                             len(segments), counts[sym], *(col[sym] for col in positions)])
    trx = admission(p6.read("P6_full"), read("ledger_full_P6"), [124762, 1, "TRXUSDT"])
    lo, hi = m.read("limits")["design_full"]
    p0 = p6.read("ledger_full_P0")["fills"]
    save("verdict", dict(retained=parent, steps=steps, screen=screen, diagnostics=diagnostics,
                         trx=trx, p0_mean_slots=sum(v[4]-v[0] for v in p0)/(hi-lo)))
    save("code", {v.__name__: a.digest(Path(v.__file__)) for v in (a, r, s, w, m, u, life, cap, p6, sys.modules[__name__])})
    print(steps, flush=True)


if __name__ == "__main__":
    assemble()
    replay()
    summarize()
