"""Offline eight-arm replay on frozen five-strategy candidates. See swing-factorial.md."""
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_swing_regimes as r
from audit_swing_regimes import a

OUT = a.ROOT / ".runtime/swing_factorial_20261216"
ARMS = ("base", "R", "E", "S", "RE", "RS", "ES", "RES")
CUTOFF = "2026-12-16T16:00"


def read(key):
    return json.loads((r.OUT / (key+".json")).read_bytes())


def save(key, obj):
    (OUT / (key+".json")).write_text(json.dumps(obj, allow_nan=False), encoding="utf8")


def prior(matrix, count, reduce):
    out = np.full_like(matrix, np.nan)
    out[count:] = reduce(a.windows(matrix[:-1], count, axis=0), axis=-1)
    return out


def features(p, pool):
    """Individual decision rows, never use the fill, trade lifetime or future candles."""
    s = np.array([t[0] for t in pool])
    i = np.array([t[1]-1 for t in pool])
    btc = p["syms"].index("BTCUSDT")
    c, vol, ma = p["c"], p["volume"], p["ma"]
    sd = p["sd"][i, s]
    breadth = (c > ma).sum(1)/np.maximum(1, np.isfinite(ma).sum(1))
    daily = p["ret"][:, btc]
    v = vol[i, s]/np.maximum(1e-10, prior(vol, 42, np.mean)[i, s])
    rows = [sd, p["atr"][i, s]/c[i, s], p["r2"][i, s], p["rise"][i, s]/sd,
            p["rise"][i-6, s]/sd, np.log(c[i, s]/p["floor"][i, s])/sd,
            np.log(c[i, s]/ma[i, s])/sd, np.log(ma[i, s]/ma[i-6, s])/sd,
            daily[i], daily[i-6], p["ret"][i, s]-daily[i], breadth[i],
            breadth[i]-breadth[i-6], np.log1p(v), [t[4] for t in pool]]
    rows.extend(np.log(c[i, s]/r.lag(c, k)[i, s])/sd for k in (1, 3, 6, 12, 42, 126))
    rows.extend([t[3] == mode for t in pool] for mode in r.MODES)
    return np.column_stack(rows)


def targets(p, pool, truth):
    known, lookup, legs = truth
    y = np.full((len(pool), 3), np.nan)
    for j, (s, e, *_rest) in enumerate(pool):
        if not known[e, s]:
            continue
        y[j, 0] = 0
        pos = lookup.get((s, e))
        if pos is not None:
            b, k, _ = legs[pos]
            low, peak = p["c"][b, s], p["c"][k, s]
            buy = p["o"][e, s]
            if low <= buy <= low*(peak/low)**(1/3):
                y[j] = 1, min(30., (k+1-e)/6), min(np.log(2), np.log(peak/buy))
    return y


def train(x, y):
    from catboost import CatBoostClassifier, CatBoostRegressor

    valid = np.isfinite(y[:, 0])
    pos = y[:, 0] == 1
    info = dict(n=int(valid.sum()), positives=int(pos.sum()))
    if valid.sum() < 1000 or pos.sum() < 100:
        return None, info
    opt = dict(iterations=80, depth=4, learning_rate=.06, random_seed=73, thread_count=3,
               verbose=False, allow_writing_files=False)
    classifier = CatBoostClassifier(**opt).fit(x[valid], y[valid, 0])
    regressors = [CatBoostRegressor(**opt).fit(x[pos], y[pos, i]) for i in (1, 2)]

    def predict(rows):
        prob = classifier.predict_proba(rows, thread_count=3)[:, 1]
        duration, gain = [m.predict(rows, thread_count=3) for m in regressors]
        return prob*np.sqrt(np.clip(duration, 1/6, 30)*np.clip(gain, .001, np.log(2)))

    cutoff = float(np.quantile(predict(x[valid]), .8))
    info["cutoff"] = cutoff
    return lambda rows: predict(rows)/cutoff, info


def rolling(p, pool, end):
    """Historical prefix labels are reconstructed at each yearly decision boundary."""
    x = features(p, pool)
    entries = np.array([t[1] for t in pool])
    relative = np.ones(len(pool))
    fits = {}
    model = None
    for year in range(2018, 2025):
        stop = int(np.searchsorted(p["t"], a.ms(f"{year}-01-01")))
        assert stop <= end
        size = int(np.searchsorted(entries, stop-180))
        if size < 1000:
            continue
        y = targets(p, pool[:size], a.labels(p, 0, stop))
        model, fits[year] = train(x[:size], y)
        print("Fit", year, fits[year], flush=True)
        mask = (entries >= stop) & (entries < np.searchsorted(p["t"], a.ms(f"{year+1}-01-01")))
        if model and mask.any():
            relative[mask] = model(x[mask])
    assert model is not None
    save("fits", fits)
    return relative, model


def exhaustion(p, pool, right):
    c, slope, vol = p["c"], p["rise"], p["volume"]
    broken = c < prior(p["low_bar"], 6, np.min)
    heavy = (c < r.lag(c, 1)) & (vol >= 1.5*prior(vol, 42, np.mean))
    votes = (slope < r.lag(slope, 6)).astype(int) + (p["ret"] < 0) + broken + heavy
    structural = broken & (slope < 0)
    out = []
    for s, e, *_ in pool:
        buy = p["o"][e, s]
        floor = buy-4*p["atr"][e-1, s]
        threshold = buy*max(1.04, np.exp(2*p["sd"][e-1, s]))
        armed = False
        exit_at = None
        for i in range(e, right-1):
            if not np.isfinite(c[i, s]) or not np.isfinite(p["o"][i+1, s]):
                break
            armed = armed or c[i, s] >= threshold
            if c[i, s] < floor or structural[i, s] or (armed and votes[i, s] >= 2):
                exit_at = i+1
                break
        out.append(exit_at)
    return out


def schedule(p, pool, exits, ranks, arm, cohort):
    orders = defaultdict(list)
    btc = p["syms"].index("BTCUSDT")
    for j, (s, e, x, *_rest) in enumerate(pool):
        if s not in cohort or ("R" in arm and ranks[j] < 1):
            continue
        challenger = False
        if "S" in arm:
            i = e-1
            challenger = (p["ret"][i, s] > 0 and p["ret"][i, s] > p["ret"][i, btc]
                          and p["rise"][i, s] > 0 and p["c"][i, s] > p["c"][e-6:e, s].mean())
        orders[e].append((s, exits[j] if "E" in arm else x, challenger, ranks[j]))
    if "R" in arm:
        for group in orders.values():
            group.sort(key=lambda ticket: -ticket[3])
    return orders


def account(p, orders, left, right, cost, replace, capacity=10):
    active, free = {}, {}
    tickets, curve, evictions, amounts = [], [], {}, []
    busy = missed = 0
    cash = 10000.
    for i in range(left, right+1):
        px = p["o"][i] if i < right else p["c"][right-1]
        for s, (qty, idx) in list(active.items()):
            if tickets[idx][2] == i or i == right:
                cash += qty*px[s]*(1-cost)
                del active[s]
        equity = cash + sum(q*px[s]*(1-cost) for s, (q, _) in active.items())
        slot = equity/capacity
        swapped = False
        for s, x, challenger, _ in orders.get(i, ()) if i < right else ():
            if s in active or i < free.get(s, 0):
                busy += 1
                continue
            if len(active) >= capacity or cash <= 1e-9:
                weak = []
                if replace and not swapped and challenger:
                    for old, (_, idx) in active.items():
                        entry = tickets[idx][1]
                        if (entry <= i-6 and p["c"][i-1, old] < p["o"][entry, old]
                                and p["ret"][i-1, old] < 0 and p["rise"][i-1, old] < 0):
                            weak.append((p["ret"][i-1, old], old))
                if not weak:
                    missed += 1
                    continue
                old = min(weak)[1]
                qty, idx = active.pop(old)
                cash += qty*px[old]*(1-cost)
                tickets[idx] = old, tickets[idx][1], i
                swapped = True
                evictions[idx] = len(tickets)
            paid = min(slot, cash)
            qty = paid/(px[s]*(1+cost))
            cash -= paid
            equity += qty*px[s]*(1-cost)-paid
            active[s] = qty, len(tickets)
            amounts.append(paid)
            tickets.append((s, i, x if x is not None and x < right else None))
            free[s] = i+6
        assert len(active) <= capacity and cash >= 0 and np.isfinite(equity)
        curve.append(equity)
    assert not active
    return dict(tickets=tickets, final=cash, curve=np.array(curve), busy=busy, missed=missed,
                swaps=len(evictions), evictions=evictions, amounts=amounts)


def blocks(p, lo, hi, cohort):
    if lo:
        return [(lo, hi, cohort)]
    btc = p["syms"].index("BTCUSDT")
    out = []
    for l, h in a.runs(np.isfinite(p["c"][:hi, btc])):
        alive = np.isfinite(p["c"][l:h])
        available = alive[-1] & ~(alive[:-1] & ~alive[1:]).any(axis=0)
        out.append((l, h, set(np.flatnonzero(available))))
    return out


def evaluate(p, orders, spans, arm, cost):
    tickets, evictions, curves, amounts = [], {}, [], []
    missed = busy = 0
    scale = 1.
    for left, right, cohort in spans:
        group = orders
        if len(spans) > 1:
            group = {i: [t for t in rows if t[0] in cohort]
                     for i, rows in orders.items() if left <= i < right}
        result = account(p, group, left, right, cost, "S" in arm)
        evictions.update({len(tickets)+j: len(tickets)+k for j, k in result["evictions"].items()})
        amounts.extend(scale*v for v in result["amounts"])
        tickets.extend(result["tickets"])
        missed += result["missed"]
        busy += result["busy"]
        curves.append(scale*result["curve"])
        scale *= result["final"]/10000
    curve = np.concatenate([[10000.]] + curves)
    dd = 1-curve/np.maximum.accumulate(curve)
    return tickets, curve[1:], dict(net=scale-1, final=scale*10000, drawdown=float(dd.max()),
                                     swaps=len(evictions), missed=missed, busy=busy), evictions, amounts


def diagnostics(p, truth, tickets):
    times = {}
    for s, e, x in tickets:
        if x is None or (s, e) not in truth[1]:
            continue
        leg_id = truth[1][s, e]
        leg = truth[2][leg_id]
        b, k, _ = leg
        ok, _, _ = a.hit(leg, p["c"][b, s], p["c"][k, s], e, x, p["o"][e, s], p["o"][x, s])
        if ok:
            times.setdefault(leg_id, (x-k-1)*4)
    return dict(first_too_soon=sum(t < -24 for t in times.values()),
                first_too_late=sum(t > 24 for t in times.values()))


def universe(p, spans):
    eligible = np.zeros_like(p["c"], bool)
    count = 0
    for left, right, cohort in spans:
        ids = sorted(cohort)
        eligible[left:right, ids] = True
        sub = {key: p[key][:, ids] for key in ("sd", "c")}
        sub["syms"] = ids
        count += len(a.labels(sub, left, right)[2])
    return eligible, count


def candidate_stats(p, pool, truth, eligible, ranks):
    y = targets(p, pool, truth)[:, 0]
    valid = np.array([eligible[e, s] for s, e, *_ in pool])
    result = {}
    for key, mask in (("all", valid), ("selected", valid & (ranks >= 1))):
        result[key] = dict(total=int(mask.sum()), known=int(np.isfinite(y[mask]).sum()),
                           early=int(np.nansum(y[mask])))
    return result


def run(p, flags, chosen, priority, lo, hi, cohort, name, model):
    print(name, flush=True)
    spans = blocks(p, lo, hi, cohort)
    eligible, available = universe(p, spans)
    truth = a.labels(p, lo, hi)
    raw = r.simulate(p, flags, list(chosen.values()), lo, hi)
    pool = r.merge(p, {k: raw[v] for k, v in chosen.items()}, priority)
    if not lo:
        ranks, model = rolling(p, pool, hi)
    else:
        ranks = model(features(p, pool))
    exits = exhaustion(p, pool, hi)
    old = read(name)["combined"]
    info = dict(trends=len(truth[2]), eligible_trends=available, btc=old["account"]["btc"],
                candidates=candidate_stats(p, pool, truth, eligible, ranks))
    result = {}
    chart = {}
    if name == "continuous":
        i = int(np.searchsorted(p["t"], a.ms("2026-12-06T04:00")))
        trx = p["syms"].index("TRXUSDT")
        info["trx"] = [dict(at=a.iso(p["t"][e]), owner=m, rank_ratio=float(ranks[j]))
                       for j, (s, e, x, m, _) in enumerate(pool) if s == trx and i <= e < i+6]
    for arm in ARMS:
        orders = schedule(p, pool, exits, ranks, arm, set.union(*(set(v) for _, _, v in spans)))
        tickets, curve, base, removed, amounts = evaluate(p, orders, spans, arm, a.COST)
        _, _, stress, _, _ = evaluate(p, orders, spans, arm, 2*a.COST)
        score = a.score(p, tickets, truth, (hi-lo)/6)
        if arm == "base":
            assert score == old["account"]["funded"]
            for row, key in ((base, "account"), (stress, "stress")):
                assert abs(row["net"]-old[key]["net"]) < 1e-9
        result[arm] = dict(**base, stress=stress["net"], score=score,
                           **diagnostics(p, truth, tickets))
        if name == "continuous":
            chart[arm] = np.round(np.r_[curve[:-1:6], curve[-1]], 2).tolist()
            save("ledger_"+arm, [dict(id=j, symbol=p["syms"][s], entry=a.iso(p["t"][e]),
                                      paid=amounts[j], replaced_by=removed.get(j),
                                      buy=p["o"][e, s], replaced=j in removed,
                                      exit=a.iso(p["t"][x]) if x else None,
                                      sell=p["o"][x, s] if x else None)
                                for j, (s, e, x) in enumerate(tickets)])
            result[arm]["trx"] = [dict(at=a.iso(p["t"][e]), exit=a.iso(p["t"][x]) if x else None)
                                  for s, e, x in tickets if s == trx and i <= e]
        print(arm, score["signals"], score["early"], score["full"], round(base["net"], 4),
              base["swaps"], flush=True)
    if chart:
        save("chart", chart)
    save(name, dict(info=info, arms=result))
    return result, model


def verdict(data, arm):
    outcomes = []
    for name in ("validation", "test"):
        row, ref = data[name][arm], data[name]["base"]
        if row["score"]["known"] < 100:
            return "unknown"
        outcomes.extend(row["score"][k] > ref["score"][k] for k in ("precision", "full"))
        bench = read(name)["combined"]
        outcomes.extend(row[key] > max(0, bench[account_key]["btc"])
                        for key, account_key in (("net", "account"), ("stress", "stress")))
    return "shortlist" if all(outcomes) else "reject"


def main():
    OUT.mkdir(exist_ok=True)
    inputs = read("inputs")
    assert a.digest(Path(r.__file__)) == inputs["runner"]
    assert a.digest(Path(a.__file__)) == inputs["engine"]
    p = a.load(with_activity=True, tail=r.OUT/"binance_tail", end=CUTOFF)
    assert p["sources"] == inputs["sources"]
    cohort = {p["syms"].index(k) for k in inputs["cohort"]}
    i, j = np.searchsorted(p["t"], [a.ms("2024-01-01"), a.ms("2026-01-01")]).tolist()
    assert len(cohort) == 81 and np.isfinite(p["c"][i:, sorted(cohort)]).all()
    frozen = read("frozen")
    chosen = {k: tuple(v) for k, v in frozen["chosen"].items()}
    save("inputs", dict(inputs=inputs, runner=a.digest(Path(__file__)), chosen=chosen,
                        priority=frozen["priority"], cutoff=CUTOFF))
    flags = r.detectors(p)
    data, model = {}, None
    for name, left, right in (("discovery", 0, i), ("validation", i, j), ("test", j, len(p["t"])),
                              ("continuous", i, len(p["t"]))):
        data[name], model = run(p, flags, chosen, frozen["priority"], left, right, cohort, name, model)
    save("verdict", {arm: dict(status=verdict(data, arm) if arm != "base" else "control",
                               mixed_net=(1+data["discovery"][arm]["net"]) *
                                         (1+data["continuous"][arm]["net"])-1)
                     for arm in ARMS})


if __name__ == "__main__":
    main()
