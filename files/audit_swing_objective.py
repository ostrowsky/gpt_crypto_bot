"""Offline 32-arm replay. See docs/specs/swing-objective.md."""
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_swing_hold as h
from audit_swing_hold import a, f, r

OUT = a.ROOT / ".runtime/swing_objective_20261216"
ARMS = ["".join(v) for k in range(6) for v in combinations("RFTIO", k)]
HORIZONS = (18, 30, 42, 84)


def save(key, obj):
    (OUT / (key+".json")).write_text(json.dumps(obj, allow_nan=False), encoding="utf8")


def regimes(btc_gap, week, breadth, count, daily, btc_day, rise, fit):
    valid = (count >= 20) & np.isfinite(btc_gap+week+btc_day)
    bull = (btc_gap > 0) & (week > 0) & (breadth >= .55)
    bear = (btc_gap < 0) & (week < 0) & (breadth < .45)
    state = np.select([~valid, bull, bear], [-2, 1, -1], default=0)
    strong = (daily > btc_day) & (rise > 0) & (fit >= .65)
    return (daily > 0) & ((state == 1) | ((state == 0) & strong)), state


def gate(p, pool):
    s = np.array([t[0] for t in pool])
    i = np.array([t[1]-1 for t in pool])
    btc = p["syms"].index("BTCUSDT")
    ma, c = p["ma"], p["c"]
    count = np.isfinite(ma).sum(1)
    breadth = (c > ma).sum(1)/np.maximum(1, count)
    return regimes(c[i, btc]-ma[i, btc], c[i, btc]-c[i-42, btc], breadth[i], count[i],
                   p["ret"][i, s], p["ret"][i, btc], p["rise"][i, s], p["r2"][i, s])


def outcomes(p, pool):
    """Four forward returns and four adverse returns. Censor the whole row on gaps."""
    y = np.full((len(pool), 8), np.nan)
    end = len(p["c"])
    for j, (s, e, *_) in enumerate(pool):
        if e+84 > end:
            continue
        c = p["c"][e:e+84, s]
        low = p["low_bar"][e:e+84, s]
        if np.isfinite(c+low).all():
            at = np.array(HORIZONS)-1
            path = np.r_[c[at], np.minimum.accumulate(low)[at]]/p["o"][e, s]-1
            y[j] = np.clip(path, -.5, 1.)
    return y


def utility(p, pool, truth, stop):
    known, lookup, legs = truth
    y = np.full(len(pool), np.nan)
    for j, (s, e, x, *_) in enumerate(pool):
        if x is None or x >= stop or not known[e, s]:
            continue
        y[j] = -.05
        idx = lookup.get((s, e))
        if idx is None:
            continue
        leg = legs[idx]
        b, k, _ = leg
        low, high = p["c"][b, s], p["c"][k, s]
        buy, sell = p["o"][e, s], p["o"][x, s]
        early, _, full = a.hit(leg, low, high, e, x, buy, sell)
        if early:
            y[j] = float(full)-.1*np.clip(1-(sell-buy)/(high-low), 0., 1.)
    return y


def peaks(p):
    c, vol, sd = p["c"], p["volume"], p["sd"]
    peak = np.full_like(c, np.nan)
    peak[41:] = a.windows(c, 42, axis=0).max(axis=-1)
    gap, gain = np.log(peak/c)/sd, np.log(c/p["floor"])/sd
    valid = (gap <= 1) & (gain >= 2)
    volume = vol/np.maximum(1e-10, f.prior(vol, 42, np.mean))
    spread = (p["high_bar"]-p["low_bar"])/p["atr"]
    impulse = ((c > p["don"]) & (gain >= 3) & (c > p["o"])
               & (spread >= 1.5) & (volume >= 2))
    x = np.stack([gap, gain, p["ret"]/sd, p["rise"]/sd, p["r2"], sd,
                  np.log(c/p["ma"])/sd, (c-p["o"])/p["atr"], spread,
                  (p["high_bar"]-c)/p["atr"], np.log1p(volume),
                  np.log(c/r.lag(c, 3))/sd, np.log(c/r.lag(c, 42))/sd], axis=-1)
    y = np.full_like(c, np.nan)
    future = a.windows(c[1:], 18, axis=0)
    hi, lo = future.max(axis=-1), future.min(axis=-1)
    top = (hi <= c[:-18]) & (lo <= c[:-18]*np.exp(-sd[:-18]))
    y[:-18] = np.where(valid[:-18] & np.isfinite(hi+lo), top, np.nan)
    return x.astype(np.float32), valid, impulse, y


def accelerate(p, pool, events, end):
    """First already-confirmed sell signal, capped by original exit or boundary."""
    marks = [np.flatnonzero(col) for col in events[:end-1].T]
    out = []
    for s, e, x, *_ in pool:
        threshold = p["o"][e, s]*max(1.04, np.exp(2*p["sd"][e-1, s]))
        limit = x-1 if x is not None else end-1
        times = marks[s]
        for i in times[np.searchsorted(times, e):]:
            if i >= limit:
                break
            if p["c"][i, s] >= threshold:
                if np.isfinite(p["c"][e:i+1, s]).all() and np.isfinite(p["o"][i+1, s]):
                    x = int(i)+1
                break
        out.append(x)
    return out


def schedule(pool, exits, regime, margin, objective, arm):
    orders = {}
    for j, (s, e, *_) in enumerate(pool):
        if "R" in arm and not regime[j]:
            continue
        first = objective[j] if "O" in arm else 0.
        second = margin[j] if "F" in arm else 0.
        if first < 0 or second < 0:
            continue
        orders.setdefault(e, []).append((first, second, s, exits[j]))
    return {e: [(s, x, None) for _, _, s, x in sorted(v, key=lambda t: (-t[0], -t[1]))]
            for e, v in orders.items()}


def forecast(model, rows):
    y = model.predict(rows, thread_count=3)
    fee = (1+a.COST)/(1-a.COST)-1
    margin = y[:, :4].mean(1)-fee+.25*np.minimum(y[:, 4:], 0).mean(1)
    return np.where(((y[:, :4] > fee).sum(1) >= 3) & (margin > 0), margin, -1.)


def train(p, pool, end):
    from catboost import CatBoostClassifier, CatBoostRegressor

    config = dict(iterations=80, depth=4, learning_rate=.06, random_seed=73, thread_count=3,
                  verbose=False, allow_writing_files=False)
    entry = np.array([v[1] for v in pool])
    features, targets = f.features(p, pool), outcomes(p, pool)
    x, valid, impulse, y = peaks(p)
    top = np.zeros_like(valid)
    margin, objective = np.zeros(len(pool)), np.zeros(len(pool))
    fits = {}
    for year in range(2018, 2025):
        start = int(np.searchsorted(p["t"], a.ms(f"{year}-01-01")))
        stop = len(y) if year == 2024 else int(np.searchsorted(p["t"], a.ms(f"{year+1}-01-01")))
        assert start <= end
        use = (entry >= start) & (entry < stop)
        ok = (entry+84 <= start) & np.isfinite(targets[:, 0])
        record = fits[year] = dict(forecast=int(ok.sum()))
        if ok.sum() >= 1000:
            multi = CatBoostRegressor(loss_function="MultiRMSE", **config).fit(features[ok], targets[ok])
            if use.any():
                margin[use] = forecast(multi, features[use])
        before = start-18
        resolved = np.isfinite(y[:before])
        label = y[:before][resolved]
        record.update(top=len(label), peaks=int(label.sum()))
        if len(label) >= 1000 and label.sum() >= 100:
            rows = x[:before][resolved]
            model = CatBoostClassifier(**config).fit(rows, label)
            threshold = float(np.quantile(h.predict(model, rows), .9))
            record["top_cut"] = threshold
            apply = valid[start:stop]
            if apply.any():
                top[start:stop][apply] = h.predict(model, x[start:stop][apply]) >= threshold
        n = int(np.searchsorted(entry, start-180))
        if n >= 1000:
            u = utility(p, pool[:n], a.labels(p, 0, start), start)
            known = np.isfinite(u)
            record.update(objective=int(known.sum()), cycles=int((u > 0).sum()))
            if known.sum() >= 1000 and (u > 0).sum() >= 100:
                samples = features[:n][known]
                direct = CatBoostRegressor(**config).fit(samples, u[known])
                cut = float(np.quantile(direct.predict(samples, thread_count=3), .75))
                record["objective_cut"] = cut
                if use.any():
                    objective[use] = direct.predict(features[use], thread_count=3)-cut
        print(year, record, flush=True)
    assert "objective_cut" in fits[2024] and "top_cut" in fits[2024]
    save("fits", fits)
    return (multi, direct, cut), (margin, objective), (top, impulse, y)


def rates(t, valid, selected):
    return {k: dict(n=int(v.sum()), positive=int(t[v].sum()))
            for k, v in (("all", valid), ("selected", valid & selected))}


def diagnostics(p, pool, truth, eligible, gates, signals, hi):
    regime, margin, objective = gates
    top, impulse, y = signals
    valid = eligible & np.isfinite(y)
    valid[hi-18:] = False
    out = {"top": rates(y, valid, top)}
    early = f.targets(p, pool, truth)[:, 0]
    outcome = utility(p, pool, truth, hi)
    mask = np.array([eligible[v[1], v[0]] for v in pool])
    for name, flag in (("R", regime), ("F", margin >= 0), ("O", objective >= 0)):
        out[name] = dict(early=rates(early, mask & np.isfinite(early), flag),
                         complete=rates(outcome > 0, mask & np.isfinite(outcome), flag))
    return out


def run(p, pool, lo, hi, cohort, gates, signals, name):
    print(name, flush=True)
    spans = f.blocks(p, lo, hi, cohort)
    truth = a.labels(p, lo, hi)
    eligible, count = f.universe(p, spans)
    old = f.read(name)["combined"]
    info = dict(eligible_trends=count, trends=len(truth[2]), btc=old["account"]["btc"],
                diagnostics=diagnostics(p, pool, truth, eligible, gates, signals, hi))
    top, impulse, _ = signals
    original = [v[2] for v in pool]
    paths = {"": original, "T": accelerate(p, pool, top, hi),
             "I": accelerate(p, pool, impulse, hi),
             "TI": accelerate(p, pool, top | impulse, hi)}
    result, chart = {}, {}
    for arm in ARMS:
        key = arm or "base"
        path = paths["".join(k for k in "TI" if k in arm)]
        orders = schedule(pool, path, *gates, arm)
        raw = [(s, e, x, None) for e, group in orders.items() for s, x, _ in group if eligible[e, s]]
        base = h.account(p, orders, spans, a.COST, False)
        base["stress"] = h.account(p, orders, spans, 2*a.COST, False)["net"]
        tickets, paid = base.pop("tickets"), base.pop("debits")
        curve = base.pop("curve")
        base["score"] = h.score(p, tickets, truth)
        base["opportunities"] = h.score(p, raw, truth)
        if not arm:
            for field in ("signals", "known", "early", "timed", "full"):
                assert base["score"][field] == old["account"]["funded"][field]
            assert abs(base["net"]-old["account"]["net"]) < 1e-9
            assert abs(base["stress"]-old["stress"]["net"]) < 1e-9
        if name == "continuous":
            chart[key] = np.round(curve[:-1:6]+[curve[-1]], 2).tolist()
            trades = h.ledger(p, tickets, paid)
            base["trx"] = [v["entry"] for v in trades if v["symbol"] == "TRXUSDT"
                           and v["entry"] >= "2026-12-06"]
            save("ledger_"+key, trades)
        result[key] = base
        if len(arm) <= 1 or len(arm) == 5:
            s = base["score"]
            print(key, s["known"], s["early"], s["full"], round(base["net"], 4), flush=True)
    if chart:
        save("chart", chart)
    save(name, dict(info=info, arms=result))
    return result


def main():
    OUT.mkdir(exist_ok=True)
    inputs = f.read("inputs")
    assert a.digest(Path(r.__file__)) == inputs["runner"]
    assert a.digest(Path(a.__file__)) == inputs["engine"]
    p = a.load(with_activity=True, tail=r.OUT/"binance_tail", end=f.CUTOFF)
    assert p["sources"] == inputs["sources"]
    cohort = {p["syms"].index(k) for k in inputs["cohort"]}
    t = p["t"]
    i, j = np.searchsorted(t, [a.ms("2024-01-01"), a.ms("2026-01-01")]).tolist()
    assert len(cohort) == 81 and np.isfinite(p["c"][i:, sorted(cohort)]).all()
    save("inputs", dict(inputs=inputs, runner=a.digest(Path(__file__)), hold=a.digest(Path(h.__file__)),
                        factorial=a.digest(Path(f.__file__)), cutoff=f.CUTOFF))
    flags = r.detectors(p)
    data = {}
    for name, lo, hi in (("discovery", 0, i), ("validation", i, j), ("test", j, len(t)),
                         ("continuous", i, len(t))):
        pool = h.frozen_pool(p, flags, lo, hi)
        if not lo:
            models, (margin, objective), signals = train(p, pool, hi)
        else:
            multi, direct, cut = models
            rows = f.features(p, pool)
            margin = forecast(multi, rows)
            objective = direct.predict(rows, thread_count=3)-cut
        regime, _ = gate(p, pool)
        data[name] = run(p, pool, lo, hi, cohort, (regime, margin, objective), signals, name)
    verdict = {}
    for key in data["continuous"]:
        verdict[key] = dict(status=f.verdict(data, key) if key != "base" else "control",
                            mixed_net=(1+data["discovery"][key]["net"]) *
                                      (1+data["continuous"][key]["net"])-1)
    save("verdict", verdict)


if __name__ == "__main__":
    main()
