"""Offline RFO extensions. See docs/specs/swing-extension.md."""
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_swing_objective as o
from audit_swing_objective import a, f, h, r

OUT = a.ROOT / ".runtime/swing_extension_20261216"
ARMS = ["".join(v) for k in range(6) for v in combinations("SAGEW", k)]


def save(name, data):
    (OUT/(name+".json")).write_text(json.dumps(data, allow_nan=False), encoding="utf8")


def smooth(p):
    low = np.full_like(p["c"], np.nan)
    low[2:] = a.windows(p["low_bar"], 3, axis=0).min(axis=-1)
    btc = p["syms"].index("BTCUSDT")
    flag = ((low > r.lag(low, 3)) & (r.lag(low, 3) > r.lag(low, 6))
            & (p["rise"] >= .6*p["sd"]) & (p["r2"] >= .6)
            & (p["ret"] > 0) & (p["ret"] > p["ret"][:, btc:btc+1])
            & (np.log(p["c"]/p["floor"]) <= 2*p["sd"]))
    flag[1:] = flag[1:] & ~flag[:-1]
    return flag


def groups(p, size=10):
    turnover = np.full_like(p["c"], np.nan)
    turnover[179:] = a.windows(p["c"]*p["volume"], 180, axis=0).sum(axis=-1)
    order = np.argsort(-turnover, axis=1, kind="stable")
    rank = np.argsort(order, axis=1)
    return np.where(p["sd"] <= .03, 0, np.where((rank < size) & np.isfinite(turnover), 1, 2))


def hold_data(p):
    c, sd, ma = p["c"], p["sd"], p["ma"]
    btc = p["syms"].index("BTCUSDT")
    breadth = (c > ma).sum(1)/np.maximum(1, np.isfinite(ma).sum(1))
    features = np.stack([p["rise"]/sd, p["r2"], np.log(c/p["floor"])/sd, np.log(c/ma)/sd,
                         p["ret"]/sd, np.log(c/r.lag(c, 3))/sd, np.log(c/r.lag(c, 42))/sd,
                         p["atr"]/c, sd, np.broadcast_to(breadth[:, None], c.shape),
                         np.broadcast_to(p["ret"][:, btc:btc+1], c.shape)], axis=-1)
    y = np.full_like(c, np.nan)
    valid = a.windows(np.isfinite(c[1:]), 13, axis=0).all(axis=-1)
    gain = (p["o"][13:]/p["o"][1:-12]-1)/sd[:-13]
    y[:-13] = np.where(valid, np.clip(gain, -3, 3), np.nan)
    return features.astype(np.float32), y


def sell(p, s, e, x, end):
    price = p["o"][e, s]
    hard = price-4*p["atr"][e-1, s]
    arm = price*max(1.04, np.exp(2*p["sd"][e-1, s]))
    for i in range(e, min(end-1, x+6 if x is not None else end-1)):
        c, extra = p["c"][i, s], p["extra"][i, s]
        if not np.isfinite(c) or not np.isfinite(p["o"][i+1, s]):
            return None
        if c < hard or (c >= arm and extra <= -.10):
            return i+1
        if x is not None and i+1 >= x and (extra <= .10 or i+1 == x+6):
            return i+1
    return None


def risk_margin(pred, state, adaptive):
    fee = (1+a.COST)/(1-a.COST)-1
    bull = state == 1
    penalty = np.where(bull, .15, .40) if adaptive else .25
    required = np.where(bull, 2, 3) if adaptive else 3
    gain = pred[:, :4]
    margin = gain.mean(1)-fee+penalty*np.minimum(pred[:, 4:], 0).mean(1)
    passed = ((gain > fee).sum(1) >= required) & (margin > 0)
    return np.where(np.isnan(gain[:, 0]), 0., np.where(passed, margin, -1.))


def weight(p, i, s, book, margin):
    sd = p["sd"][i-1, s]
    scale = np.clip(.04/sd, .6, 1.4)*(1+np.clip(margin/sd, 0., .3))
    corr = 0.
    if book:
        returns = np.diff(np.log(p["c"][i-85:i, [s, *book]]), axis=0)
        returns -= returns.mean(axis=0)
        unit = returns/np.maximum(1e-12, np.linalg.norm(returns, axis=0))
        corr = max(0., float((unit[:, 0] @ unit[:, 1:]).max()))
    return float(np.clip(.10*scale/(1+corr), .04, .16))


def entry_groups(p, pool):
    return np.array([p["group"][e-1, s] for s, e, *_ in pool])


def predict(models, rows, labels, size):
    multi, specialists, direct, cutoff = models
    shared = np.full((size, 8), np.nan)
    score = np.zeros(size)
    if size and multi is not None:
        shared[:] = multi.predict(rows, thread_count=3)
    separate = shared.copy()
    for k, model in specialists.items():
        mask = labels == k
        if mask.any():
            separate[mask] = model.predict(rows[mask], thread_count=3)
    if size and direct is not None:
        score[:] = direct.predict(rows, thread_count=3)-cutoff
    return shared, separate, score


def train(p, pool, end):
    from catboost import CatBoostRegressor

    opt = dict(iterations=80, depth=4, learning_rate=.06, random_seed=73, thread_count=3,
               verbose=False, allow_writing_files=False)
    features, targets = f.features(p, pool), o.outcomes(p, pool)
    labels = entry_groups(p, pool)
    entries = np.array([t[1] for t in pool])
    x, y = hold_data(p)
    p["extra"] = np.zeros_like(y)
    daily = (p["t"]+a.STEP) % (6*a.STEP) == 0
    shared = np.full((len(pool), 8), np.nan)
    separate, score = shared.copy(), np.zeros(len(pool))
    fits = {}
    for year in range(2018, 2025):
        start = int(np.searchsorted(p["t"], a.ms(f"{year}-01-01")))
        stop = len(y) if year == 2024 else int(np.searchsorted(p["t"], a.ms(f"{year+1}-01-01")))
        assert start <= end
        use = (entries >= start) & (entries < stop)
        ok = (entries+84 <= start) & np.isfinite(targets[:, 0])
        record = fits[year] = dict(risk=int(ok.sum()))
        multi = direct = cutoff = None
        specialists = {}
        if ok.sum() >= 1000:
            multi = CatBoostRegressor(loss_function="MultiRMSE", **opt).fit(features[ok], targets[ok])
            for k in range(3):
                subset = ok & (labels == k)
                record[str(k)] = int(subset.sum())
                if subset.sum() >= 1000:
                    specialists[k] = CatBoostRegressor(loss_function="MultiRMSE", **opt).fit(
                        features[subset], targets[subset])
        n = int(np.searchsorted(entries, start-180))
        if n >= 1000:
            u = o.utility(p, pool[:n], a.labels(p, 0, start), start)
            known = np.isfinite(u)
            if known.sum() >= 1000 and (u > 0).sum() >= 100:
                samples = features[:n][known]
                direct = CatBoostRegressor(**opt).fit(samples, u[known])
                cutoff = float(np.quantile(direct.predict(samples, thread_count=3), .75))
                record["objective_cut"] = cutoff
        models = multi, specialists, direct, cutoff
        shared[use], separate[use], score[use] = predict(models, features[use], labels[use], int(use.sum()))
        # Last target open must precede the first prediction of this year.
        train_days = daily[:start-13]
        response = y[:start-13][train_days]
        valid = np.isfinite(response)
        record["hold"] = int(valid.sum())
        if valid.sum() >= 1000:
            model = CatBoostRegressor(**opt).fit(x[:start-13][train_days][valid], response[valid])
            apply = np.isfinite(p["sd"][start:stop])
            if apply.any():
                p["extra"][start:stop][apply] = model.predict(x[start:stop][apply], thread_count=3)
        print(year, record, flush=True)
    assert direct is not None and len(specialists) == 3
    save("fits", fits)
    return models, (shared, separate, score)


def orders_for(pool, extra_pool, gate, margin, score, include_smooth):
    entries = {}
    for j, (s, e, x, *_) in enumerate(pool):
        if gate[j] and margin[j] >= 0 and score[j] >= 0:
            entries[s, e] = (s, e, x, False, score[j], margin[j])
    if include_smooth:
        for s, e, x, fit in extra_pool:
            entries.setdefault((s, e), (s, e, x, True, fit, 0.))
    return sorted(entries.values(), key=lambda v: (v[1], v[3], -v[4], -v[5]))


def reference(name):
    return json.loads((o.OUT/(name+".json")).read_bytes())


def evaluate(p, selected, arm, spans, truth, eligible, cache, ledger):
    orders, bonus, source, raw = {}, {}, {}, []
    end = spans[-1][1]
    for s, e, x, quiet, _, margin in selected:
        if not eligible[e, s]:
            continue
        if "E" in arm:
            key = s, e, x
            if key not in cache:
                cache[key] = sell(p, s, e, x, end)
            x = cache[key]
        orders.setdefault(e, []).append((s, x, None))
        bonus[s, e] = margin
        source[s, e] = quiet
        raw.append((s, e, x, None))

    def sizing(i, s, book):
        return weight(p, i, s, book, bonus[s, i])

    size = sizing if "W" in arm else None
    row = h.account(p, orders, spans, a.COST, False, sizing=size)
    row["stress"] = h.account(p, orders, spans, 2*a.COST, False, sizing=size)["net"]
    tickets, paid, curve = row.pop("tickets"), row.pop("debits"), row.pop("curve")
    row["score"] = h.score(p, tickets, truth)
    row["smooth"] = h.score(p, [t for t in tickets if source[t[:2]]], truth)
    row["opportunities"] = h.score(p, raw, truth)
    if ledger:
        trades = h.ledger(p, tickets, paid)
        for trade, t in zip(trades, tickets):
            trade["smooth"] = source[t[:2]]
        row["trx"] = [v for v in trades if v["symbol"] == "TRXUSDT" and v["entry"] >= "2026-12-06"]
        save("ledger_"+(arm or "base"), trades)
    return row, np.round(curve[:-1:6]+[curve[-1]], 2).tolist()


def run(p, pool, flags, estimates, lo, hi, cohort, name):
    print(name, flush=True)
    spans = f.blocks(p, lo, hi, cohort)
    eligible, count = f.universe(p, spans)
    truth = a.labels(p, lo, hi)
    gate, state = o.gate(p, pool)
    shared, separate, score = estimates
    spec = "smooth", "patient"
    extra = r.simulate(p, flags, [spec], lo, hi)[spec]
    extra_pool = [(s, e, x, p["r2"][e-1, s]) for s, e, x in extra]
    old = reference(name)
    info = dict(trends=len(truth[2]), eligible_trends=count, btc=old["info"]["btc"])
    if name == "continuous":
        trx = p["syms"].index("TRXUSDT")
        info["smooth_trx"] = [dict(entry=a.iso(p["t"][e]), buy=p["o"][e, s],
                                   exit=a.iso(p["t"][x]) if x else None)
                              for s, e, x, _ in extra_pool if s == trx and p["t"][e] >= a.ms("2026-12-01")]
    result, chart, cache = {}, {}, {}
    for entry in ("", "S", "A", "G", "SA", "SG", "AG", "SAG"):
        margin = risk_margin(separate if "G" in entry else shared, state, "A" in entry)
        selected = orders_for(pool, extra_pool, gate, margin, score, "S" in entry)
        for suffix in ("", "E", "W", "EW"):
            arm = entry+suffix
            key = arm or "base"
            row, curve = evaluate(p, selected, arm, spans, truth, eligible, cache, name == "continuous")
            if not arm:
                control = old["arms"]["RFO"]
                assert row["score"] == control["score"]
                for field in ("net", "stress", "drawdown"):
                    assert abs(row[field]-control[field]) < 1e-9
            result[key] = row
            if name == "continuous":
                chart[key] = curve
            if len(arm) <= 1 or len(arm) == 5:
                s = row["score"]
                print(key, s["known"], s["early"], s["full"], round(row["net"], 4), flush=True)
    assert set(result) == {key or "base" for key in ARMS}
    if chart:
        save("chart", chart)
    save(name, dict(info=info, arms=result))
    return result


def decision(data, key):
    if key == "base":
        return "control"
    passed = []
    for name in ("validation", "test"):
        row, base = data[name][key], data[name]["base"]
        if row["score"]["known"] < 100:
            return "unknown"
        passed.extend(row["score"][field] > base["score"][field] for field in ("full", "precision"))
        btc = f.read(name)["combined"]
        passed.extend(row[k] > max(0, base[k], btc[which]["btc"])
                      for k, which in (("net", "account"), ("stress", "stress")))
    return "shortlist" if all(passed) else "reject"


def main():
    OUT.mkdir(exist_ok=True)
    inputs = f.read("inputs")
    p = a.load(with_activity=True, tail=r.OUT/"binance_tail", end=f.CUTOFF)
    assert p["sources"] == inputs["sources"]
    cohort = {p["syms"].index(k) for k in inputs["cohort"]}
    i, j = np.searchsorted(p["t"], [a.ms("2024-01-01"), a.ms("2026-01-01")]).tolist()
    assert len(cohort) == 81 and np.isfinite(p["c"][i:, sorted(cohort)]).all()
    save("inputs", dict(inputs=inputs, runner=a.digest(Path(__file__)), cutoff=f.CUTOFF,
                        dependencies={m.__name__: a.digest(Path(m.__file__)) for m in (a, r, f, h, o)}))
    flags = r.detectors(p)
    flags["smooth"] = smooth(p)
    p["group"] = groups(p)
    data = {}
    for name, lo, hi in (("discovery", 0, i), ("validation", i, j), ("test", j, len(p["t"])),
                         ("continuous", i, len(p["t"]))):
        pool = h.frozen_pool(p, flags, lo, hi)
        if lo == 0:
            models, estimates = train(p, pool, hi)
        else:
            estimates = predict(models, f.features(p, pool), entry_groups(p, pool), len(pool))
        data[name] = run(p, pool, flags, estimates, lo, hi, cohort, name)
    save("verdict", {key: dict(status=decision(data, key),
                               mixed_net=(1+data["discovery"][key]["net"]) *
                                         (1+data["continuous"][key]["net"])-1)
                     for key in data["continuous"]})


if __name__ == "__main__":
    main()
