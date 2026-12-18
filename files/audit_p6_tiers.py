"""Offline P6 and B entry tiers. See docs/specs/p6-tiers.md."""
import csv
import itertools
import json
from pathlib import Path
import sys

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_p6_stages as st
from audit_p6_stages import a, c, e, m, t, v

OUT = a.ROOT / ".runtime/p6_tiers_20261218"
KEYS = ["".join(k) for n in range(5) for k in itertools.combinations("DELM", n)]
SETS = ("unique", "unique30", "unique60", "cycles")


def save(name, obj):
    (OUT/(name+".json")).write_text(json.dumps(obj, allow_nan=False, default=np.generic.item), encoding="utf8")


def export(name, rows):
    with (OUT/(name+".csv")).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fit():
    OUT.mkdir(exist_ok=True)
    d, h, _, _ = st.load_data()
    assert len(d["symbols"]) == 659 and d["slots"].sum() == 397391
    rows, j = np.where(d["slots"])
    age = d["times"][rows, j]
    source = d["source"][rows]
    subgroup = 5*source+j
    years = 2017+np.searchsorted(m.BOUND, age, side="right")
    score = np.full(h.shape, np.nan)
    training = {}
    for year, cut in zip(m.YEARS, m.BOUND):
        training[year] = log = {}
        for label, group in (("P6", source != 2), ("B", source == 2)):
            ix = np.flatnonzero(group & (years <= year))
            rr, jj = rows[ix], j[ix]
            x = d["x"][rr, jj]
            clock = d["desc"][rr, jj, t.RESET]
            y = d["desc"][rr, jj, t.PEAK] > 0
            past = age[ix] < cut
            ready = (clock >= 0) & (clock <= cut)
            assert np.all(~ready | past) and np.array_equal(~past, years[ix] == year)
            pred, status = t.classify(x, y, ready)
            ranked = st.normalize(pred, subgroup[ix], past, ~past)
            score[rr, jj] = np.where(past, score[rr, jj], ranked)
            log[label] = dict(cut=cut, n=ready.sum(), hits=y[ready].sum(), status=status,
                              last=clock[ready].max(initial=-1), missing=(~past & ~np.isfinite(ranked)).sum())
        print(year, log["P6"]["n"], log["B"]["n"], flush=True)
    assert np.isfinite(score[rows[years == 2024], j[years == 2024]]).all()
    np.savez(OUT/"separate.npz", score=score)
    save("training", training)
    save("inputs", dict(**st.read("inputs"), separate=a.digest(OUT/"separate.npz")))


def choose(key, d, score, quality):
    x = d["x"]
    b = d["source"] == 2
    active = (score >= 2/3) & d["slots"]
    now = score[:, 0] >= 5/6
    if "D" in key:
        now &= ~b
    if "E" in key:
        now |= b & (x[:, 0, 12] > 0) & (x[:, 0, 10] > 0) & (x[:, 0, 11] == 0) & quality[:, 0]
    active[:, 0] &= now
    if "L" in key:
        sd = x[:, :1, 2]
        allowance = np.maximum(np.log1p(.08), 4*sd)/6
        active[:, 1:] &= x[:, 1:, 19]*sd <= allowance
    return t.first_true(active)


def tiers(plan, score):
    high = (plan >= 0) & (score[np.arange(len(plan)), plan] >= .90)
    return np.where(high, plan, -1), np.where(high, -1, plan)


def strategies(d, h, separate, quality):
    plans = {"raw": np.zeros(len(h), int)}
    for key in KEYS:
        rank = separate if "M" in key else h
        plan = choose(key, d, rank, quality)
        plans[key or "A"] = plan
        plans[key+"V"], plans[key+"Std"] = tiers(plan, rank)
    return plans


def observations(d, plan, pool, hi):
    idx = st.cohort(d, plan, pool, hi)
    col = plan[idx]
    x = d["desc"][idx, col]
    known = (x[:, t.RESET] >= 0) & (x[:, t.RESET] <= hi)
    early = known & (x[:, t.PEAK] > 0)
    sold = np.isfinite(x[:, t.NET]) & (x[:, t.SALE] < hi)
    key = d["sid"][idx]*1000000+x[:, t.PEAK]
    growth = x[:, t.TOP]/x[:, t.PRICE]
    sets = dict(unique=set(key[early]), unique30=set(key[early & (growth >= 1.30)]),
                unique60=set(key[early & (growth >= 1.60)]),
                cycles=set(key[early & sold & (x[:, t.HIT] == 1)]))
    return sets, (idx, col, known, early, sold, np.where(sold, x[:, t.NET], 0.))


def matched_priority(obs, source, high, month, weights):
    idx, col, known, early, sold, net = obs
    when = month[idx]
    bucket = (when*3+source[idx])*5+col
    chosen = high[idx] >= 0
    expected = v.inclusion(bucket, np.ones(len(idx), bool), chosen)
    assert np.isclose(expected.sum(), chosen.sum())
    result = {}
    for name, valid, y in (("precision", known, early), ("mean", sold, net)):
        ctrl = valid*expected
        obs_w = (valid & chosen).astype(float)
        delta = v.draws(obs_w, when, y, weights)-v.draws(ctrl, when, y, weights)
        result[name+"_num"] = ctrl@y
        result[name+"_den"] = ctrl.sum()
        result[name] = v.ratio(ctrl@y, ctrl.sum())
        result[name+"_low"], result[name+"_high"] = v.interval(delta)
    return result


def compare(q, ref, keys, prior):
    checks = dict(size=q["sold"] >= 100, precision=q["precision"] > ref["precision"],
                  random=q["precision"] > q["control_precision"], mean=q["mean"] >= ref["mean"],
                  non_early=q["non_early_mean"] >= ref["non_early_mean"])
    for name in SETS:
        checks[name] = bool(prior[name]) and 100*len(keys[name] & prior[name]) >= 95*len(prior[name])
    return dict(**checks, passed=all(checks.values()))


def tier_check(high, standard, parent, matched):
    checks = dict(size=high["sold"] >= 100, precision=high["precision"] > standard["precision"],
                  random=matched["precision_low"] is not None and matched["precision_low"] > 0,
                  mean=high["mean"] >= parent["mean"],
                  non_early=high["non_early_mean"] >= parent["non_early_mean"])
    return dict(**checks, passed=all(checks.values()))


def sequential(arms, sets):
    parent = "A"
    steps = []
    for mod in "DELM":
        rule = ("" if parent == "A" else parent)+mod
        checks = compare(arms[rule], arms[parent], sets[rule], sets[parent])
        retain = all(checks[k] for k in ("precision", "mean", "non_early", *SETS))
        steps.append(dict(parent=parent, rule=rule, retain=retain, checks=checks))
        if retain:
            parent = rule
    return dict(retained=parent, steps=steps)


def audit_window(d, h, separate, fast, plans, period, lo, hi):
    ranks = np.broadcast_to(h, (len(t.RANKS), *h.shape))
    window = t.window(d, plans, ranks, fast, lo, hi)
    st.augment(d, plans, window, h, {}, lo, hi)
    old = st.read(period)
    stamp = d["times"][:, 0]
    eligible = (stamp >= lo) & (stamp < hi)
    month = (stamp*a.STEP).astype("datetime64[ms]").astype("datetime64[M]").astype(int)
    month -= month[eligible].min()
    n = month[eligible].max()+1
    weights = np.random.default_rng(e.SEED).multinomial(n, np.ones(n)/n, size=5000).astype(float)
    checks, matched, path = {}, [], None
    for source, group in c.groups(d["source"] == 2).items():
        pool = group & eligible
        arms = window[source]
        sets = {}
        for rule, plan in plans.items():
            q = arms[rule]
            assert q["signals"] == q["known"]+q["unknown"] == q["sold"]+q["pending"]
            if rule in ("A", "raw"):
                for col in ("signals", "known", "sold", "early", "cycles", *SETS, "mean"):
                    assert np.isclose(q[col], old[source][rule][col])
            if "M" in rule:
                q["initial_missing"] = (pool & ~np.isfinite(separate[:, 0])).sum()
            sets[rule], obs = observations(d, plan, pool, hi)
            for col in SETS:
                assert len(sets[rule][col]) == q[col]
            if rule == "raw":
                continue
            if rule == "A" or rule in KEYS:
                suffix = "" if rule == "A" else rule
                high, rest = suffix+"V", suffix+"Std"
                for col in ("signals", "early", "known", "sold", "pending"):
                    assert q[col] == arms[high][col]+arms[rest][col]
                control = matched_priority(obs, d["source"], plans[high], month, weights)
                matched.append(dict(period=period, source=source, rule=high, **control))
                if source == "union":
                    checks[rule] = dict(signal=compare(q, arms["A"], sets[rule], sets["A"]),
                                        strict=t.gate(q, window["P6"]["raw"]),
                                        priority=tier_check(arms[high], arms[rest], q, control))
        for rule, q in arms.items():
            for col in SETS:
                q["keep_"+col] = len(sets[rule][col] & sets["A"][col])
        if source == "union" and period == "discovery":
            path = sequential(arms, sets)
    return window, checks, matched, path

def details(d, plans):
    rules = list(plans)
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
    export("pairs", pairs)
    with (OUT/"signals.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["symbol", "watch_utc", "source", *[k+"_hours" for k in plans]])
        stamps = {u: a.iso(int(u)*a.STEP) for u in np.unique(d["times"][:, 0])}
        for i, stamp in enumerate(d["times"][:, 0]):
            writer.writerow([d["symbols"][d["sid"][i]], stamps[stamp], "B" if d["source"][i] == 2 else "P6",
                             *[4*t.LAGS[plan[i]] if plan[i] >= 0 else "" for plan in plans.values()]])


def decompose(d, h, plans, lo, hi):
    stamp = d["times"][:, 0]
    pool = (d["source"] == 2) & (stamp >= lo) & (stamp < hi)
    valid = pool & d["slots"][:, -1] & (d["times"][:, -1] < hi) & np.isfinite(h[:, 0])
    left, right = plans["A"], plans["D"]
    assert not np.any((left < 0) & (right >= 0))
    values = {}
    for name, plan in (("A", left), ("D", right)):
        x = d["desc"][np.arange(len(plan)), plan]
        known = (x[:, t.RESET] >= 0) & (x[:, t.RESET] <= hi)
        sold = np.isfinite(x[:, t.NET]) & (x[:, t.SALE] < hi)
        valid &= (plan < 0) | (known & sold)
        values[name] = (plan >= 0, x[:, t.PEAK] > 0, x[:, t.NET])
    results = {}
    groups = dict(all=valid, unchanged=valid & (left == right),
                  delayed=valid & (left != right) & (right >= 0),
                  skipped=valid & (left >= 0) & (right < 0))
    for group, mask in groups.items():
        record = results[group] = dict(watches=mask.sum(), original=pool.sum())
        for key, (taken, early, net) in values.items():
            for kind, selected in (("early", early), ("other", ~early), ("total", taken)):
                choices = mask & taken & selected
                record[key+"_"+kind] = dict(n=choices.sum(), net_sum=net[choices].sum(),
                                            per_watch=v.ratio(net[choices].sum(), mask.sum()))
    return results


def replay():
    d, h, fast, z = st.load_data()
    meta = json.loads((OUT/"inputs.json").read_bytes())
    assert meta == dict(**st.read("inputs"), separate=a.digest(OUT/"separate.npz"))
    with np.load(OUT/"separate.npz", allow_pickle=False) as archive:
        separate = archive["score"]
    plans = strategies(d, h, separate, z["quality"])
    assert len(plans) == 49
    matrix, checks, matched, selection = [], {}, [], None
    for period, (lo, hi) in t.periods().items():
        report, checks[period], ctrl, path = audit_window(d, h, separate, fast, plans, period, lo, hi)
        matched.extend(ctrl)
        if path is not None:
            selection = path
        for group, arms in report.items():
            matrix.extend(dict(period=period, source=group, rule=key, **q) for key, q in arms.items())
        save(period, report)
        print(period, report["union"]["DELM"]["precision"], flush=True)
    passed = {mode: [key for key in checks["full"] if all(checks[w][key][mode]["passed"] for w in st.LATE)]
              for mode in ("signal", "strict", "priority")}
    save("gates", dict(sequence=selection, passed=passed, checks=checks))
    print("retained", selection["retained"], "passed", passed, flush=True)
    assert len(matrix) == 735 and len(matched) == 240
    export("matrix", matrix)
    export("matched", matched)
    save("timing", {w: decompose(d, h, plans, lo, hi) for w, (lo, hi) in t.periods().items()})
    details(d, plans)


if __name__ == "__main__":
    fit()
    replay()
