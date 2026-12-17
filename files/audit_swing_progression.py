"""Paired, ordered development of exits for confirmed buys, offline only."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import sys

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_swing_capacity as cap
from audit_swing_capacity import a, life, m, r, s, u, w

OUT = a.ROOT / ".runtime/swing_progression_20261217"
WINDOWS = life.PERIODS
LATE = ("validation", "test")


def save(name, obj):
    (OUT/(name+".json")).write_text(json.dumps(obj, default=np.generic.item, allow_nan=False), encoding="utf8")


def read(name):
    return s.read(name, OUT)


def orders(name):
    rows = defaultdict(list)
    for t, rank, sym, end, _, fast, *late in cap.read("inputs_"+name):
        if late:
            _, x, _, truth = late[0]
            rows[sym].append((t+3, rank, sym, end, x, truth))
    return rows


def activation(p, e):
    return p["o"][e]*max(1.08, np.exp(4*p["sd"][e-1]))


def reason(p, e, x, end):
    if x >= end:
        return "open", 0., 0.
    buy = p["o"][e]
    closes = p["c"][e:x]
    highs = np.maximum.accumulate(np.maximum(closes, buy))
    peak = highs[-1]
    floor = max(buy-4*p["atr"][e-1], np.max(highs-4*p["atr"][e:x]))
    lock = buy+.85*(peak-buy)
    armed = peak >= activation(p, e)
    assert closes[-1] < (max(floor, lock) if armed else floor)
    if armed and lock >= floor:
        return "lock", peak, (closes[-1]-buy)/(peak-buy)
    if armed:
        return "armed_atr", peak, 0.
    return ("atr_profit" if closes[-1] > buy else "atr_loss"), peak, 0.


def features(p, e, j, peak):
    # j is the decision open. No access to its candle, including the open.
    x = r.entry_features(p, j)
    c, buy = p["c"], p["o"][e]
    return np.r_[x, np.log1p(j-e), np.log(peak/buy)/x[0],
                 np.log(c[j-1]/peak)/x[0], (c[j-1]-buy)/(peak-buy)]


def crest_bars(p, e, x):
    buy, arm = p["o"][e], activation(p, e)
    peak = buy
    for j in range(e+1, x):
        value = p["c"][j-1]
        peak = max(peak, value)
        if peak >= arm and value >= buy+.90*(peak-buy):
            yield j, peak


def train():
    OUT.mkdir(exist_ok=True)
    info = s.read("inputs")
    assert a.digest(w.OUT/"bars.npz") == info["bars"] and a.digest(s.OUT/"volume.npz") == info["volume"]
    for mod in (cap, life, m, r, s, u, w, a):
        assert a.digest(Path(mod.__file__)) == cap.read("code")[mod.__name__]
    source = orders("full")
    samples = dict(return72=[], high72=[], sale=[])
    totals, best, coverage = Counter(), {}, defaultdict(list)
    for sym, p, warm in life.segments():
        start, end = int(p["t"][0]), len(p["c"])
        coverage[sym].append([start+warm, start+end])
        reset = life.resolution(p["c"][warm:], p["sd"][warm:])
        for stamp, _, _, limit, due, truth in source.get(sym, []):
            e, x = stamp-start, due-start
            if not warm < e < end:
                continue
            assert start+end == limit
            kind, peak, share = reason(p, e, x, end)
            totals[kind] += 1
            c, o = p["c"], p["o"]
            if truth and x < end:
                grade, k = cap.grade(truth, due, limit, o[e], o[x])
                offset = due-k-1
                key = sym, k
                if key not in best or (grade, -abs(offset)) > best[key][:2]:
                    best[key] = (grade, -abs(offset), offset, kind, share, stamp, due,
                                 bool(c[x:x+18].max() >= peak))
            if kind == "lock" and share > 0 and x+18 <= end:
                y = int(c[x:x+18].max() >= peak)
                samples["return72"].append([due+18, y, *features(p, e, x, peak), due])
            for j, high in crest_bars(p, e, x):
                f = features(p, e, j, high)
                now = j+start
                if j+18 <= end:
                    y = int(c[j:j+18].max() >= high)
                    samples["high72"].append([now+18, y, *f, now])
                if truth is not None:
                    assert reset[e-warm] >= 0
                    ready = max(start+warm+reset[e-warm]+1, now+1)
                    grade, _ = cap.grade(truth, now, limit, o[e], o[j])
                    samples["sale"].append([ready, int(grade == 3), *f, now])
    assert coverage == {k: [v[:2] for v in z] for k, z in life.read("coverage").items()}
    early = Counter(v[3] for v in best.values() if v[2] < -6)
    wins = Counter(v[3] for v in best.values() if v[0] == 3)
    assert len(best) == 3655 and sum(early.values()) == 1886 and wins == {"lock": 586}
    save("attribution", dict(all=totals, early=early, wins=wins,
                             rows=[[s1, k, *v] for (s1, k), v in best.items()]))
    np.savez(OUT/"train.npz", **samples)
    print(totals, early, {k: len(v) for k, v in samples.items()}, flush=True)


def fit():
    models, log = {}, {}
    with np.load(OUT/"train.npz", allow_pickle=False) as z:
        for key in z.files:
            raw = z[key]
            rows = raw[:, :-1]
            assert np.isfinite(rows).all() and np.all(rows[:, 0] > raw[:, -1])
            fitted, stats = r.fit_samples(rows, 0, 300)
            models[key] = {}
            for year, (model, _) in fitted.items():
                v = stats[year]
                scores = r.predict(model, rows[rows[:, 0] <= v["cutoff"], 2:])
                cut = np.quantile(scores, .9) if key == "sale" else (.60 if key == "return72" else .50)
                models[key][year] = model, cut
                v["cut"] = cut
            late = rows[raw[:, -1] >= m.BOUND[-1]]
            log[key] = dict(train=stats, late=u.quality(fitted[2024][0], late, stats[2024]["prior"]))
    save("fit", log)
    return models

def resume(p, e, j, end, peak):
    """Re-arm the unchanged profit lock and ATR trail after confirmation."""
    buy = p["o"][e]
    floor = buy+.85*(peak-buy)
    for k in range(j, end-1):
        peak = max(peak, p["c"][k])
        floor = max(floor, buy+.85*(peak-buy), peak-4*p["atr"][k])
        if p["c"][k] < floor:
            return k+1
    return end


def wait(p, e, x, end, peak, mode, fraction=.90):
    buy = p["o"][e]
    guard = max(buy, p["c"][x-1]*np.exp(-p["sd"][e-1]))
    arm = activation(p, e)
    deadline = end if mode == "structure" else min(end, x+18)
    for j in range(x, min(deadline, end-1)):
        value = p["c"][j]
        if value <= guard:
            return j+1
        if mode == "bounce" and value >= buy+fraction*(peak-buy):
            return j+1
        if mode == "recovery" and value >= peak:
            return resume(p, e, j, end, value)
        if mode == "structure":
            if value >= arm:
                return resume(p, e, j, end, value)
            if (p["t"][j]+1) % 3 == 0 and value < p["c"][j-8:j-2].min():
                return j+1
    return deadline


def alternatives(p, e, x, end, models):
    kind, peak, share = reason(p, e, x, end)
    exits = [x]*5
    if kind == "lock" and share > 0:
        if share < .75:
            exits[1] = wait(p, e, x, end, peak, "bounce")
        else:
            f = features(p, e, x, peak)
            if life.forecast(models["return72"], p["t"][x], f)[1]:
                exits[2] = wait(p, e, x, end, peak, "recovery")
    if kind == "atr_profit":
        exits[3] = wait(p, e, x, end, peak, "structure")
    for j, high in crest_bars(p, e, x):
        stamp = p["t"][j]
        f = features(p, e, j, high)
        if life.forecast(models["sale"], stamp, f)[1]:
            prob, _ = life.forecast(models["high72"], stamp, f)
            if 0 <= prob <= .50:
                exits[4] = j
                break
    return exits


def reentry(p, e, x, end):
    if x+1 >= end or p["o"][x]*(1-a.COST) <= p["o"][e]*(1+a.COST):
        return None
    peak = p["c"][e:x].max()
    for j in range(x, min(x+18, end-1)):
        if p["c"][j] > peak and p["l"][j] > p["l"][j-1]:
            buy = j+1
            due = w.exits(p, buy, end)[0]
            return buy, due if due is not None else end
    return None


def prepare():
    models = fit()
    jobs = defaultdict(lambda: defaultdict(list))
    for name in WINDOWS:
        for sym, group in orders(name).items():
            for stamp, rank, _, limit, due, truth in group:
                jobs[sym][stamp].append((name, rank, limit, due, truth))
    result = {name: [] for name in WINDOWS}
    for i, (sym, p, warm) in enumerate(life.segments()):
        start, end = int(p["t"][0]), len(p["t"])
        for stamp, batch in jobs[sym].items():
            e = stamp-start
            if not warm < e < end:
                continue
            # Same decision stream across windows, truncate each independently.
            due = w.exits(p, e, end)[0]
            paths = alternatives(p, e, due if due is not None else end, end, models)
            extras = {x: reentry(p, e, x, end) for x in set(paths)}
            for name, rank, limit, x0, truth in batch:
                assert min(start+paths[0], limit) == x0
                trials = []
                for x in paths:
                    due_at = min(start+x, limit)
                    sale = p["o"][x] if due_at < limit else None
                    grade, leg = cap.grade(truth, due_at, limit, p["o"][e], sale)
                    extra = extras[x]
                    again = None
                    if extra is not None and start+extra[0] < limit:
                        again = start+extra[0], min(start+extra[1], limit)
                    trials.append([due_at, grade, leg, again])
                result[name].append([stamp, rank, sym, limit, trials])
        if i % 400 == 0:
            print("paths", i, flush=True)
    for name, rows in result.items():
        rows.sort(key=lambda v: v[:3])
        ref = cap.read("confirmed_"+name)["arms"]["C"]["signals"]
        assert w.score([ticket(v, ()) for v in rows]) == ref
        save("trials_"+name, rows)


def choice(row, rules):
    paths = row[4]
    for i in reversed(rules):
        if paths[i][0] != paths[0][0]:
            return paths[i]
    return paths[0]


def ticket(row, rules):
    t, rank, sym, end = row[:4]
    x, grade, peak, _ = choice(row, rules)
    return (t, rank, sym, x, x, end, grade, peak)


def hits(rows):
    return {(v[2], v[7]) for v in rows if v[6] == 3}


def paired(old, new):
    assert len(old) == len(new)
    common_a, common_b = [], []
    for first, last in zip(old, new):
        assert tuple(first[:3]) == tuple(last[:3])
        if min(first[6], last[6]) >= 0:
            common_a.append(first)
            common_b.append(last)
    prev, now = hits(common_a), hits(common_b)
    return dict(common=len(common_a), gained=len(now-prev), lost=len(prev-now),
                net=len(now)-len(prev), changed=sum(v[4] != u[4] for v, u in zip(old, new)),
                new_unknown=sum(v[6] >= 0 > u[6] for v, u in zip(old, new)))


def improves(results, parent, child):
    for name in (*LATE, "full"):
        old, new = (results[name][k]["signals"] for k in (parent, child))
        if new["full"] <= old["full"]:
            return False
        if name in LATE and (min(new["known"], old["known"]) < 100 or
                             new["precision"] <= old["precision"] or
                             results[name][child]["compare"]["net"] <= 0):
            return False
    return True


def progress():
    rows = {k: read("trials_"+k) for k in WINDOWS}
    results = {k: {} for k in WINDOWS}
    chain, rules = [], {"P0": []}
    parent = "P0"
    for step in range(5):
        key = "P"+str(step)
        if step:
            rules[key] = [*rules[parent], step]
        for name, stream in rows.items():
            previous = [ticket(v, rules[parent]) for v in stream]
            entries = [ticket(v, rules[key]) for v in stream]
            results[name][key] = dict(signals=w.score(entries), compare=paired(previous, entries))
        keep = step == 0 or improves(results, parent, key)
        chain.append(dict(key=key, parent=parent, rules=rules[key], keep=keep))
        if keep:
            parent = key
        print(key, keep, [(n, results[n][key]["signals"]["full"]) for n in WINDOWS], flush=True)
    save("steps", dict(chain=chain, retained=parent, results=results))

def book(rows, rules, prices, lo, hi, cost, reenter=False, writeoff=False):
    # Original entries have priority. An extra opportunity only becomes
    # eligible after an executed parent sale and cannot spawn another.
    queue = defaultdict(list)
    for row in rows:
        v = ticket(row, rules)
        queue[v[0]].append((v, False, choice(row, rules)[3] if reenter else None))
    active, fills, extra_fills = {}, [], []
    cash = peak = 10000.
    dd = extra_pnl = 0.
    interrupted = 0
    for t in range(lo, hi+1):
        for sym, (qty, v, extra, again, paid) in list(active.items()):
            if t != v[4]:
                continue
            start, o, c, _ = prices[sym]
            if t == v[5]:
                interrupted += int(t < hi)
                price = 0. if writeoff and t < hi else c[t-start-1]
            else:
                price = o[t-start]
            proceeds = qty*price*(1-cost)
            cash += proceeds
            del active[sym]
            if extra:
                extra_pnl += proceeds-paid
            elif again is not None and proceeds > paid:
                e, x = again
                assert t < e < x <= v[5]
                queue[e].append(((e, v[1], sym, x, x, v[5], -1, 0), True, None))
        initial = cash+sum(qty*prices[sym][1][t-prices[sym][0]]*(1-cost)
                           for sym, (qty, *_) in active.items())
        equity = initial
        for v, extra, again in queue.get(t, ()):
            sym = v[2]
            if sym in active or len(active) >= 10 or cash <= 1e-9:
                continue
            start, o, _, _ = prices[sym]
            paid = min(.1*initial, cash)
            qty = paid/(o[t-start]*(1+cost))
            cash -= paid
            equity -= paid*(1-(1-cost)/(1+cost))
            active[sym] = qty, v, extra, again, paid
            (extra_fills if extra else fills).append(v)
        assert cash >= 0 and len(active) <= 10 and np.isfinite(equity)
        peak = max(peak, equity)
        dd = max(dd, 1-equity/peak)
    assert not active
    return dict(net=cash/10000-1, dd=dd, interrupted=interrupted,
                extra_pnl=extra_pnl, reentries=len(extra_fills)), fills, extra_fills


def disposition(tickets):
    best = {}
    for t, _, sym, _, x, _, g, k in tickets:
        if g > 0:
            d = x-k-1
            key = sym, k
            if key not in best or (g, -abs(d)) > best[key][:2]:
                best[key] = g, -abs(d), d, t, x
    return {key: ("full" if g == 3 else "insufficient" if g == 2 else
                  "early" if d < -6 else "late") for key, (g, _, d, *rest) in best.items()}


def change(old, new):
    # Resample calendar months of unique peaks. Not a forward confidence claim.
    old_tags, new_tags = disposition(old), disposition(new)
    won, lost = hits(new)-hits(old), hits(old)-hits(new)
    months = Counter()
    for group, sign in ((won, 1), (lost, -1)):
        for sym, k in group:
            months[a.iso(k*a.STEP)[:7]] += sign
    all_months = sorted({a.iso(k*a.STEP)[:7] for _, k in set(old_tags)|set(new_tags)})
    values = np.array([months[k] for k in all_months])
    if not len(values):
        return None
    sampled = np.random.default_rng(20261217).choice(values, (5000, len(values))).sum(1)
    return dict(gained=len(won), lost=len(lost), rescued=Counter(old_tags.get(k, "unknown") for k in won),
                spoiled=Counter(new_tags.get(k, "unknown") for k in lost), months=len(values),
                positive=int(np.sum(values > 0)), negative=int(np.sum(values < 0)),
                without_best=int(values.sum()-values.max()), interval=np.quantile(sampled, [.025, .975]).tolist())


def replay():
    progress_data = read("steps")
    prices = cap.market()
    chain = {v["key"]: v["rules"] for v in progress_data["chain"]}
    retained = progress_data["retained"]
    chain["P5"] = chain[retained]
    data = {}
    for name in WINDOWS:
        rows = read("trials_"+name)
        ref = cap.read("confirmed_"+name)
        lo, hi = m.read("limits")["design_"+name]
        out = {k: ref[k] for k in ("start", "end", "pairs", "trends", "btc")}
        arms = {}
        base = [ticket(row, []) for row in rows]
        for key, rules in chain.items():
            again = key == "P5"
            p, fills, extras = book(rows, rules, prices, lo, hi, a.COST, again)
            p.update(w.score(fills))
            for metric in ("stress", "gap_loss"):
                if metric == "gap_loss" and not p["interrupted"]:
                    p[metric] = p["stress"]
                else:
                    p[metric] = book(rows, rules, prices, lo, hi, 2*a.COST, again, metric == "gap_loss")[0]["net"]
            if key == "P0":
                old = ref["arms"]["base"]["portfolio"]
                m.parity(p, old, False)
                assert abs(old["gap_loss"]-p["gap_loss"]) < 1e-7
                funded = fills
            alerts = [ticket(row, rules) for row in rows]
            signals = w.score(alerts)
            if not again:
                assert signals == progress_data["results"][name][key]["signals"]
            arms[key] = dict(portfolio=p, signals=signals, misses=Counter(disposition(alerts).values()),
                             change=change(base, alerts), funded=r.compare(funded, fills))
            save("ledger_"+name+"_"+key, dict(fills=fills, reentries=extras))
        out["arms"] = arms
        data[name] = out
        save(name, out)
        print(name, [(k, v["portfolio"]["full"], round(v["portfolio"]["net"], 4)) for k, v in arms.items()],
              flush=True)
    decisions = {}
    for key in chain:
        if key in ("P0", "P5"):
            continue
        ok = True
        for name in LATE:
            z = data[name]
            q, b = [z["arms"][k]["portfolio"] for k in (key, "P0")]
            ok &= min(q["known"], b["known"]) >= 100 and q["full"] > b["full"] and q["precision"] > b["precision"]
            ok &= q["dd"] <= .25 and all(q[k] > max(0, b[k], z["btc"]) for k in ("net", "stress", "gap_loss"))
        decisions[key] = bool(ok)
    save("economic", decisions)
    save("code", {v.__name__: a.digest(Path(v.__file__)) for v in (a, r, s, w, m, u, life, cap, sys.modules[__name__])})


def refined(p, e, x, end, fraction):
    kind, peak, share = reason(p, e, x, end)
    if kind == "lock" and 0 < share < .75:
        return wait(p, e, x, end, peak, "bounce", fraction)
    if kind == "atr_profit":
        return wait(p, e, x, end, peak, "structure")
    return x


def transfer_inputs(clock, fraction):
    jobs = defaultdict(lambda: defaultdict(list))
    offset = 3 if clock == "confirmed" else 0
    for name in WINDOWS:
        for t, rank, sym, limit, _, fast, *slow in cap.read("inputs_"+name):
            if offset and not slow:
                continue
            _, x, _, truth = slow[0] if offset else fast
            jobs[sym][t+offset].append((name, rank, limit, x, truth))
    tables = {n: [] for n in WINDOWS}
    for sym, p, warm in life.segments():
        start = int(p["t"][0])
        for stamp, batch in jobs[sym].items():
            e = stamp-start
            if not warm < e < len(p["t"]):
                continue
            cache = {}
            for name, rank, bound, due, truth in batch:
                end, x = bound-start, due-start
                if x < end and x not in cache:
                    cache[x] = refined(p, e, x, len(p["t"]), fraction)
                later = min(end, cache[x]) if x < end else end
                trials = []
                for j in (x, later):
                    sale = p["o"][j] if j < end else None
                    g, k = cap.grade(truth, start+j, bound, p["o"][e], sale)
                    trials.append([start+j, g, k, None])
                tables[name].append([stamp, rank, sym, bound, trials])
    for name, rows in tables.items():
        rows.sort(key=lambda v: v[:3])
        assert w.score([ticket(v, []) for v in rows]) == cap.read(clock+"_"+name)["arms"]["C"]["signals"]
    return tables


def benchmark(rows, name, prices):
    lo, hi = m.read("limits")["design_"+name]
    q, fills, _ = book(rows, [1], prices, lo, hi, a.COST)
    q.update(w.score(fills))
    for k in ("stress", "gap_loss"):
        q[k] = book(rows, [1], prices, lo, hi, 2*a.COST, writeoff=k == "gap_loss")[0]["net"]
    return q, fills


def followup():
    steps = read("steps")
    assert steps["retained"] == "P3" and steps["chain"][3]["rules"] == [1, 3]
    prices = cap.market()
    results = steps["results"]
    details = {}
    tables = transfer_inputs("confirmed", .80)
    for name, rows in tables.items():
        past = read("trials_"+name)
        previous = [ticket(v, [1, 3]) for v in past]
        baseline = [ticket(v, []) for v in rows]
        assert baseline == [ticket(v, []) for v in past]
        new = [ticket(v, [1]) for v in rows]
        results[name]["P6"] = dict(signals=w.score(new), compare=paired(previous, new))
        details[name] = dict(**results[name]["P6"], misses=Counter(disposition(new).values()),
                             change=change(baseline, new))
        save("P6_"+name, new)
    keep = improves(results, "P3", "P6") and (
        details["full"]["misses"]["late"] < read("full")["arms"]["P3"]["misses"]["late"])
    print("P6", keep, [(n, v["signals"]["full"], v["misses"]["late"]) for n, v in details.items()], flush=True)
    for name, rows in tables.items():
        details[name]["portfolio"], fills = benchmark(rows, name, prices)
        save("ledger_"+name+"_P6", dict(fills=fills, reentries=[]))
    save("review", dict(retained="P6" if keep else "P3", P6=details))
    del tables
    transfer = {}
    for name, rows in transfer_inputs("direct", .80 if keep else .90).items():
        base = [ticket(v, []) for v in rows]
        new = [ticket(v, [1]) for v in rows]
        q, fills = benchmark(rows, name, prices)
        previous = cap.read("direct_"+name)["arms"]["base"]["portfolio"]
        transfer[name] = dict(base=w.score(base), signals=w.score(new), change=change(base, new),
                              previous=previous, portfolio=q)
        print("transfer", name, transfer[name]["base"]["full"], transfer[name]["signals"]["full"], flush=True)
    save("transfer", transfer)
    checkpoint()


def checkpoint():
    """Keep a reproducible comparison target for the next exit study."""
    review = read("review")
    retained = review["retained"]
    economic = read("economic")
    economic["P6"] = True
    summary = {}
    for name in WINDOWS:
        original = read(name)
        current = review["P6"][name]
        old = original["arms"]["P0"]
        rows = read("trials_"+name)
        baseline = [ticket(v, []) for v in rows]
        new = read("P6_"+name)
        assert w.score(new) == current["signals"]
        assert paired(baseline, new)["net"] == current["change"]["gained"]-current["change"]["lost"]
        q, b = current["portfolio"], old["portfolio"]
        if name in LATE:
            economic["P6"] &= min(q["known"], b["known"]) >= 100 and q["full"] > b["full"]
            economic["P6"] &= q["precision"] > b["precision"] and q["dd"] <= .25 and all(
                q[k] > max(0., b[k], original["btc"]) for k in ("net", "stress", "gap_loss"))
        record = current if retained == "P6" else original["arms"][retained]
        summary[name] = dict(signals=record["signals"], portfolio=record["portfolio"],
                             misses=record["misses"], trends=original["trends"])
    save("economic", economic)
    save("checkpoint", dict(retained=retained, windows=summary, economic=economic[retained]))
    save("code", {v.__name__: a.digest(Path(v.__file__)) for v in (a, r, s, w, m, u, life, cap, sys.modules[__name__])})


if __name__ == "__main__":
    train()
    prepare()
    progress()
    replay()
    followup()
