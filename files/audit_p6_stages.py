"""Staged signal replay. See docs/specs/p6-stages.md."""
from pathlib import Path
import csv
import json
import sys

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_p6_timing as t
from audit_p6_timing import a, c, e, m, s, v, w

OUT = a.ROOT / ".runtime/p6_stages_20261218"
KEYS = [k.translate(str.maketrans("CRFMA", "STQPR")) for k in t.KEYS]
LATE = ("validation", "test")


def save(name, obj):
    (OUT/(name+".json")).write_text(json.dumps(obj, allow_nan=False, default=np.generic.item), encoding="utf8")


def read(name):
    return s.read(name, OUT)


def export_csv(name, records):
    with (OUT/(name+".csv")).open("w", encoding="utf-8-sig", newline="") as h:
        writer = csv.DictWriter(h, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def continuation(o, low, close, volume, sd, draw):
    # The arrays end just before the candidate opening.
    rising = (low[:, -1] > low[:, -2]) & (low[:, -2] > low[:, -3])
    retrace = np.maximum(draw, np.log(close[:, -3:].max(1)/close[:, -1])/sd)
    vol = volume.reshape(-1, 2, 3)
    signs = np.sign(close-o).reshape(-1, 2, 3)
    flow = (vol*signs).sum(2)/np.maximum(vol.sum(2), 1e-15)
    improve = (flow[:, 1] > 0) & (flow[:, 1] >= flow[:, 0])
    votes = rising.astype(int)+(retrace <= .5)+improve
    return np.column_stack([rising, retrace, flow, votes])


def competing(close, buy, sd):
    assert close.shape[1] == 42 and np.isfinite(close).all()
    path = np.log(close/buy[:, None])/sd[:, None]
    up = (path >= 2.) & (np.minimum.accumulate(path, axis=1) > -1.5)
    down = (path <= -1.5) & (np.maximum.accumulate(path, axis=1) < 2.)
    return np.column_stack([up.any(1), down.any(1)])


def confirmation_labels(d):
    desc = d["desc"][:, 2]
    observed = d["slots"][:, 2]
    confirm = desc[:, t.CONFIRM] == 1
    sale = np.isfinite(desc[:, t.NET])
    valid = observed & (~confirm | sale)
    joint = confirm & (desc[:, t.NET] > 0)
    y = np.column_stack([np.where(observed, confirm, np.nan), np.where(valid, joint, np.nan)])
    time = d["times"][:, 2]
    clocks = np.column_stack([np.where(observed, time, -1),
                              np.where(valid, np.where(confirm, desc[:, t.SALE]+1, time), -1)])
    return y, clocks.astype(int)


def extra_features(d):
    meta = t.read("inputs")
    assert a.digest(w.OUT/"bars.npz") == meta["bars"] and a.digest(s.OUT/"volume.npz") == meta["volume"]
    features = np.full((*d["slots"].shape, 5), np.nan)
    events = np.full((*d["slots"].shape, 2), np.nan)
    with np.load(w.OUT/"bars.npz", allow_pickle=False) as b, np.load(s.OUT/"volume.npz", allow_pickle=False) as vol:
        for sid, sym in enumerate(d["symbols"]):
            ix = np.flatnonzero(d["sid"] == sid)
            if not len(ix):
                continue
            bars = b[sym]
            volume = vol[sym]
            stamp = (bars[:, 0]//a.STEP).astype(int)
            ii, j = np.where(d["slots"][ix])
            rows = ix[ii]
            now = d["times"][rows, j]
            k = np.searchsorted(stamp, now)
            assert np.array_equal(stamp[k], now) and np.all(stamp[k-6] == now-6)
            buy = d["desc"][rows, j, t.PRICE]
            assert np.array_equal(bars[k, 1], buy)
            sd = d["x"][rows, j, 2]
            drop = -d["x"][rows, j, 20]*d["x"][rows, 0, 2]/sd
            sl = k[:, None]+np.arange(-6, 0)
            features[rows, j] = continuation(bars[sl, 1], bars[sl, 3], bars[sl, 4], volume[sl], sd, drop)
            end = np.minimum(k+41, len(stamp)-1)
            ok = stamp[end] == now+41
            path = bars[k[ok, None]+np.arange(42), 4]
            events[rows[ok], j[ok]] = competing(path, buy[ok], sd[ok])
    assert np.array_equal(np.isfinite(features).all(2), d["slots"])
    return features, events


def predict(x, y, ready, cut, idx):
    train = (ready >= 0) & (ready <= cut)
    assert np.all(~train | idx)
    col = y[train]
    record = dict(n=len(col), hits=col.sum(), last=ready[train].max(initial=-1))
    result = np.full(len(x), np.nan)
    if len(col) >= 400 and min(col.sum(), len(col)-col.sum()) >= 15:
        assert np.isfinite(col).all()
        result[idx] = e.r.predict(e.r.fit_logit(x[train], col), x[idx])
    return result, record


def normalize(score, group, past, test):
    out = np.full(len(score), np.nan)
    for k in np.unique(group[test]):
        ref = score[past & (group == k) & np.isfinite(score)]
        idx = test & (group == k) & np.isfinite(score)
        if len(ref):
            out[idx] = v.percentile(ref, score[idx])
    return out


def schedules(x, thresholds):
    fast = x[:, 2] >= thresholds[0]
    momentum = x[:, 13] >= thresholds[1]
    return np.where(momentum, np.where(fast, 1, 2), np.where(fast, 3, 4))


def fit():
    OUT.mkdir(exist_ok=True)
    d = t.sample()
    assert len(d["symbols"]) == 659 and len(d["sid"]) == 79540
    extra, events = extra_features(d)
    p_y, p_ready = confirmation_labels(d)
    x = np.concatenate([d["x"], extra], axis=2)
    rows, j = np.where(d["slots"])
    flat = x[rows, j]
    age = d["times"][rows, j]
    stamp = d["times"][:, 0]
    risk_y = events[rows, j]
    risk_ready = np.where(np.isfinite(risk_y[:, 0]), age+42, -1)
    prob = np.full(p_y.shape, np.nan)
    prior = np.full(p_y.shape, np.nan)
    success_rank = np.full(len(stamp), np.nan)
    balance = np.full(d["slots"].shape, np.nan)
    review = np.full(len(stamp), -1)
    log = {}
    for year, cut in zip(m.YEARS, m.BOUND):
        test = 2017+np.searchsorted(m.BOUND, stamp, side="right") == year
        past = stamp < cut
        thresholds = np.median(x[past, 0][:, [2, 13]], axis=0)
        review[test] = schedules(x[test, 0], thresholds)
        log[year] = record = dict(cut=cut, thresholds=thresholds.tolist())
        for col, label in enumerate(("confirmation", "success")):
            raw, evidence = predict(x[:, 0], p_y[:, col], p_ready[:, col], cut, past | test)
            record[label] = evidence
            prob[test, col] = raw[test]
            if evidence["n"]:
                prior[test, col] = evidence["hits"]/evidence["n"]
            if col == 1:
                success_rank[test] = normalize(raw, d["source"], past, test)[test]
        live = 2017+np.searchsorted(m.BOUND, age, side="right") == year
        old = age < cut
        both = []
        for col, label in enumerate(("gain", "loss")):
            raw, evidence = predict(flat, risk_y[:, col], risk_ready, cut, old | live)
            record[label] = evidence
            both.append(raw)
        result = normalize(both[0]-both[1], 5*d["source"][rows]+j, old, live)
        balance[rows[live], j[live]] = result[live]
        print(year, record["success"]["n"], record["gain"]["n"], flush=True)
    late = stamp >= m.BOUND[-1]
    assert np.isfinite(prob[late]).all() and np.isfinite(balance[late][d["slots"][late]]).all()
    np.savez(OUT/"stages.npz", p_y=p_y, p_ready=p_ready, prob=prob, prior=prior, p=success_rank,
             risk=balance, review=review, quality=extra[:, :, 4] >= 2)
    save("training", log)
    save("inputs", dict(**t.read("inputs"), ranks=a.digest(t.OUT/"ranks.npz"),
                        stages=a.digest(OUT/"stages.npz")))


def load_data():
    meta = read("inputs")
    assert a.digest(t.OUT/"ranks.npz") == meta["ranks"] and a.digest(OUT/"stages.npz") == meta["stages"]
    d = t.sample()
    with np.load(t.OUT/"ranks.npz", allow_pickle=False) as old:
        h, fast = old["ranks"][0], old["fast"]
    with np.load(OUT/"stages.npz", allow_pickle=False) as z:
        new = {k: z[k] for k in z.files}
    return d, h, fast, new


def choose(key, h, d, z, delay=None):
    rank = (h+z["risk"])/2 if "R" in key else h.copy()
    quick = np.zeros(len(h), bool)
    if "P" in key:
        p = z["p"]
        quick = (rank[:, 0] >= 2/3) & (p >= 2/3)
        rank[:, 0] = (rank[:, 0]+p)/2
        rank[:, 1:] = .75*rank[:, 1:]+.25*p[:, None]
    accept = d["slots"] & (rank >= 2/3)
    accept[:, 0] &= (rank[:, 0] >= 5/6) | quick
    if "Q" in key:
        accept &= z["quality"]
    if "S" in key:
        # Stage membership uses strictly earlier visible observations only.
        staged = np.maximum.accumulate((rank >= .50) & d["slots"], axis=1)
        accept[:, 0] = False
        accept[:, 1:] &= staged[:, :-1] & (d["desc"][:, 1:, t.CONFIRM] == 1)
    if "T" in key or delay is not None:
        earliest = z["review"] if delay is None else np.full(len(h), delay)
        allowed = np.arange(len(t.LAGS))[None, :] >= earliest[:, None]
        allowed[earliest < 0] = False
        allowed[:, 0] = quick
        accept &= allowed
    return t.first_true(accept)


def strategies(d, h, z):
    plans = {"raw": np.zeros(len(h), int)}
    for key in KEYS:
        plans[key or "A"] = choose(key, h, d, z)
    for j in range(1, 5):
        plans["fixed"+str(4*t.LAGS[j])] = choose("", h, d, z, j)
    plans["confirm8"] = np.where(d["desc"][:, 2, t.CONFIRM] == 1, 2, -1)
    plans["predict8"] = np.where(z["p"] >= 2/3, 0, -1)
    plans["predictConfirm8"] = np.where((z["p"] >= 2/3) & (plans["confirm8"] == 2), 2, -1)
    return plans


def prediction_checks(d, z, lo, hi):
    stamp = d["times"][:, 0]
    out = {}
    for name, group in c.groups(d["source"] == 2).items():
        pool = group & (stamp >= lo) & (stamp < hi)
        out[name] = checks = {}
        for j, label in enumerate(("confirm", "success")):
            clock = z["p_ready"][:, j]
            valid = pool & (clock >= 0) & (clock <= hi) & np.isfinite(z["prob"][:, j])
            high = valid & (z["p"] >= 2/3)
            y = z["p_y"][:, j]
            checks[label] = dict(n=valid.sum(), positive=y[valid].sum(), high=high.sum(),
                                 high_positive=y[high].sum(), base=v.mean(y[valid]), rate=v.mean(y[high]),
                                 brier=v.mean((z["prob"][valid, j]-y[valid])**2),
                                 naive=v.mean((z["prior"][valid, j]-y[valid])**2))
    return out


def sequential(arms):
    parent = "A"
    steps = []
    for step in "STQPR":
        key = ("" if parent == "A" else parent)+step
        prev, q = arms[parent], arms[key]
        retain = (q["mean"] > prev["mean"] and q["precision"] > prev["precision"]
                  and q["unique30"] >= .90*prev["unique30"])
        steps.append(dict(parent=parent, rule=key, retain=retain))
        if retain:
            parent = key
    return dict(retained=parent, steps=steps)


def quality(q, ref):
    checks = dict(size=q["sold"] >= 100, precision=q["precision"] > ref["precision"],
                  control=q["precision"] > q["control_precision"], mean=q["mean"] >= ref["mean"],
                  non_early=q["non_early_mean"] > ref["non_early_mean"])
    for col in ("unique", "unique30", "unique60", "cycles"):
        checks[col] = q[col] >= .90*ref[col]
    return dict(**checks, passed=all(checks.values()))


def cohort(d, plan, pool, hi):
    idx = np.flatnonzero(pool & (plan >= 0))
    return idx[d["times"][idx, plan[idx]] < hi]


def augment(d, plans, result, h, z, lo, hi):
    stamp = d["times"][:, 0]
    window = (stamp >= lo) & (stamp < hi)
    month = (stamp*a.STEP).astype("datetime64[ms]").astype("datetime64[M]").astype(int)
    month -= month[window].min()
    n = month[window].max()+1
    weights = np.random.default_rng(e.SEED).multinomial(n, np.ones(n)/n, size=5000).astype(float)
    for name, group in c.groups(d["source"] == 2).items():
        pool = group & window
        cache = {}
        for rule, plan in plans.items():
            idx = cohort(d, plan, pool, hi)
            col = plan[idx]
            x = d["desc"][idx, col]
            sid = d["sid"][idx]
            key = sid*1000000+d["times"][idx, col]
            _, unique = np.unique(key, return_index=True)
            known = (x[:, t.RESET] >= 0) & (x[:, t.RESET] <= hi)
            early = known & (x[:, t.PEAK] > 0)
            sold = (x[:, t.SALE] < hi) & np.isfinite(x[:, t.NET])
            net = x[:, t.NET]
            peak = sid*1000000+x[:, t.PEAK]
            hits = early & sold & (x[:, t.HIT] == 1)
            q = result[name][rule]
            assert q["known"] == known.sum() and q["sold"] == sold.sum()
            q.update(repeated=len(idx)-len(unique), alert_known=known[unique].sum(),
                     alert_early=early[unique].sum(), alert_sold=sold[unique].sum(),
                     alert_mean=v.mean(net[unique][sold[unique]]), without_top5=v.mean(np.sort(net[sold])[:-5]))
            if rule != "raw":
                missing = ~np.isfinite(h[:, 0])
                if "P" in rule or rule.startswith("predict"):
                    missing |= ~np.isfinite(z["p"])
                if "R" in rule:
                    missing |= ~np.isfinite(z["risk"][:, 0])
                q["initial_missing"] = 0 if rule == "confirm8" else (pool & missing).sum()
            keys = set(peak[early])
            cycles = set(peak[hits])
            boot = v.draws(sold.astype(float), month[idx], np.where(sold, net, 0.), weights)
            precision = v.draws(known.astype(float), month[idx], early.astype(float), weights)
            if rule == "A":
                cache = dict(keys=keys, cycles=cycles, mean=boot, precision=precision)
            if rule == "raw":
                continue
            q.update(gain_A=len(keys-cache["keys"]), loss_A=len(cache["keys"]-keys),
                     cycle_gain_A=len(cycles-cache["cycles"]), cycle_loss_A=len(cache["cycles"]-cycles))
            q["a_low"], q["a_high"] = v.interval(boot-cache["mean"])
            q["prec_low"], q["prec_high"] = v.interval(precision-cache["precision"])
        result[name]["raw"].update({k: None for k in ("gain_A", "loss_A", "cycle_gain_A", "cycle_loss_A",
                                                        "a_low", "a_high", "prec_low", "prec_high")})


def details(d, z, plans, selected):
    rules = list(dict.fromkeys(["raw", "A", *"STQPR", "STQPR", selected, "predict8", "confirm8"]))
    pairs = []
    for j, symbol in enumerate(d["symbols"]):
        local = np.flatnonzero(d["sid"] == j)
        for name, match in c.groups(d["source"][local] == 2).items():
            watches = local[match]
            q = dict(symbol=symbol, source=name, watches=len(watches),
                     trends=(d["legs"][:, 0] == j).sum())
            for rule in rules:
                plan = plans[rule]
                idx = watches[plan[watches] >= 0]
                x = d["desc"][idx, plan[idx]]
                early = x[:, t.PEAK] > 0
                sale = x[np.isfinite(x[:, t.NET]), t.NET]
                fields = dict(signals=len(idx), known=(x[:, t.RESET] >= 0).sum(),
                              early=early.sum(), unique=len(set(x[early, t.PEAK])),
                              cycles=len(set(x[x[:, t.HIT] == 1, t.PEAK])), sold=len(sale), mean=v.mean(sale))
                q.update({rule+"_"+key: value for key, value in fields.items()})
            pairs.append(q)
    export_csv("pairs", pairs)
    with (OUT/"signals.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["symbol", "watch_utc", "source", "prob_confirm", "prob_joint", "joint_rank",
                         "review_hours", *[k+"_hours" for k in plans], "actual_confirm", "actual_joint"])
        stamps = {u: a.iso(int(u)*a.STEP) for u in np.unique(d["times"][:, 0])}
        def blank(x):
            return x if np.isfinite(x) else ""
        for i, stamp in enumerate(d["times"][:, 0]):
            review = z["review"][i]
            writer.writerow([d["symbols"][d["sid"][i]], stamps[stamp], "B" if d["source"][i] == 2 else "P6",
                             *map(blank, z["prob"][i]), blank(z["p"][i]),
                             4*t.LAGS[review] if review >= 0 else "",
                             *[4*t.LAGS[plan[i]] if plan[i] >= 0 else "" for plan in plans.values()],
                             *map(blank, z["p_y"][i])])


def extra_checks(d, h, fast, z, plans):
    """Source-specific timing and incremental value over confirmation. Exploratory."""
    b = d["source"] == 2
    variants = {"raw": plans["raw"], "A": plans["A"]}
    for hours in (4, 8):
        variants["B"+str(hours)] = np.where(b, plans["fixed"+str(hours)], plans["A"])
    ranks = np.broadcast_to(h, (len(t.RANKS), *h.shape))
    stamp = d["times"][:, 0]
    month = (stamp*a.STEP).astype("datetime64[ms]").astype("datetime64[M]").astype(int)
    results, restricted = [], []
    for period, (lo, hi) in t.periods().items():
        grouped = t.window(d, variants, ranks, fast, lo, hi)
        augment(d, variants, grouped, h, z, lo, hi)
        for key, record in grouped["union"].items():
            if key != "raw":
                results.append(dict(period=period, rule=key, **record))
        for source, mask in c.groups(b).items():
            idx = cohort(d, plans["confirm8"], mask & (stamp >= lo), hi)
            x = d["desc"][idx, 2]
            months = month[idx]-month[idx].min()
            bucket = months*3+d["source"][idx]
            sel = plans["predictConfirm8"][idx] == 2
            expected = v.inclusion(bucket, np.ones(len(idx), bool), sel)
            sold = np.isfinite(x[:, t.NET]) & (x[:, t.SALE] < hi)
            net = np.where(sold, x[:, t.NET], 0.)
            size = months.max()+1
            weights = np.random.default_rng(e.SEED).multinomial(size, np.ones(size)/size, size=5000).astype(float)
            obs = (sel & sold).astype(float)
            ctrl = expected*sold
            delta = v.draws(obs, months, net, weights)-v.draws(ctrl, months, net, weights)
            lower, upper = v.interval(delta)
            restricted.append(dict(period=period, source=source, confirmed=len(idx),
                                   both=sel.sum(), sold=obs.sum(), mean=v.mean(net[sel & sold]),
                                   expected_sold=ctrl.sum(), expected=v.ratio(ctrl@net, ctrl.sum()),
                                   low=lower, high=upper))
    export_csv("split", results)
    export_csv("confirmed", restricted)


def replay():
    d, h, fast, z = load_data()
    plans = strategies(d, h, z)
    assert len(plans) == 40
    # All promotions are relative to unmodified H at watch time.
    ranks = np.broadcast_to(h, (len(t.RANKS), *h.shape))
    matrix, report, forecasts = [], {}, {}
    for period, (lo, hi) in t.periods().items():
        out = t.window(d, plans, ranks, fast, lo, hi)
        augment(d, plans, out, h, z, lo, hi)
        prior = t.read(period)
        for source, arms in out.items():
            for name, q in arms.items():
                assert q["known"]+q["unknown"] == q["signals"] == q["sold"]+q["pending"]
                matrix.append(dict(period=period, source=source, rule=name, **q))
            for name, previous in (("raw", "raw"), ("A", "A"), ("confirm8", "raw_confirm8")):
                ref = prior[source][previous]
                for k in ("signals", "known", "early", "unique", "unique30", "unique60", "sold", "cycles"):
                    assert arms[name][k] == ref[k], (period, source, name, k)
                assert np.isclose(arms[name]["mean"], ref["mean"])
        forecasts[period] = prediction_checks(d, z, lo, hi)
        save(period, out)
        report[period] = out
        print(period, out["union"]["STQPR"]["precision"], flush=True)
    assert len(matrix) == 600
    path = sequential(report["discovery"]["union"])
    checks = {}
    for k in KEYS:
        key = k or "A"
        checks[key] = {}
        for period in LATE:
            arms = report[period]["union"]
            checks[key][period] = dict(signal=quality(arms[key], arms["A"]),
                                       strict=t.gate(arms[key], report[period]["P6"]["raw"]))
    passed = {mode: [key for key, records in checks.items() if all(q[mode]["passed"] for q in records.values())]
              for mode in ("signal", "strict")}
    save("forecast", forecasts)
    save("gates", dict(sequence=path, passed=passed, checks=checks))
    print("passed", passed, path, flush=True)
    export_csv("matrix", matrix)
    details(d, z, plans, path["retained"])
    extra_checks(d, h, fast, z, plans)


if __name__ == "__main__":
    fit()
    replay()
