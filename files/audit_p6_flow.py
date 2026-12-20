"""P6, B and D flow replay. See docs/specs/p6-flow.md."""
import csv
import itertools
import json
import sys
from pathlib import Path

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import p6_flow_data as data
from p6_flow_data import LABELS, OUT, STEP, save, x
from audit_p6_external import c, e, prev, st, t, v

KEYS = ["".join(it) for n in range(5) for it in itertools.combinations("PMLA", n)]
EXTRA = ["C", "F", "C+", "F+"]
SETS = prev.SETS


def export(name, rows):
    with (OUT/(name+".csv")).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def schedule(d, h, policy):
    if policy == "raw":
        return d["slots"].copy()
    slots = d["slots"] & (h >= 2/3)
    slots[:, 0] &= (h[:, 0] >= 5/6) & (d["source"] != 2)
    return slots


def dynamic(slots, feedback):
    return t.first_true(slots & (feedback != 0))


def masks(flags, key):
    if not key:
        yes = np.ones(len(flags), bool)
        return yes, yes, ~yes
    if key in EXTRA:
        branch = flags[:, LABELS.index(key[0])]
        if key.endswith("+"):
            m = flags[:, LABELS.index("M")]
            return (branch == 1) & (m >= 0), (branch == 1) & (m == 1), (branch == 1) & (m == 0)
        return branch >= 0, branch == 1, branch == 0
    votes = flags[:, [LABELS.index(k) for k in key]]
    valid = (votes >= 0).all(1)
    n = (votes == 1).sum(1)
    return valid, valid & (2*n > len(key)), valid & (n == 0)


def samples(obs, selected):
    return {k: v.draws((obs[valid] & selected).astype(float), obs["month"], obs[y], obs["weights"])
            for k, valid, y in (("precision", "known", "early"), ("mean", "sold", "net"))}


def difference(actual, reference, prefix):
    result = {}
    for k in actual:
        lo, hi = v.interval(actual[k]-reference[k])
        result[prefix+k+"_low"] = lo
        result[prefix+k+"_high"] = hi
    return result


def timing_control(d, pool, slots, plan, hi, month, weights, actual):
    # Uniform permutation of accepted lags (including skips) within each
    # identical feasible schedule. Compute exact marginal probabilities.
    feasible = slots & (d["times"] < hi)
    idx = np.flatnonzero(pool & feasible.any(1))
    pattern = feasible[idx].astype(int) @ (1 << np.arange(slots.shape[1]))
    group = (month[idx]*3+d["source"][idx])*32+pattern
    i, col = np.where(feasible[idx])
    probability = lag_weights(group, plan[idx], i, col)
    obs = x.observe(d, idx[i], col, hi, month, weights)
    expected = {}
    scores = {}
    for k, valid, y in (("precision", "known", "early"), ("mean", "sold", "net")):
        w = probability*obs[valid]
        scores[k+"_num"] = w @ obs[y]
        scores[k+"_den"] = w.sum()
        scores[k] = v.ratio(scores[k+"_num"], scores[k+"_den"])
        expected[k] = v.draws(w, obs["month"], obs[y], weights)
    return dict(**scores, **difference(actual, expected, ""))


def lag_weights(group, plan, rows, col):
    count = np.bincount(group)
    take = (plan[rows] == col)
    key = group[rows]*5+col
    chosen = np.bincount(key[take], minlength=key.max()+1)
    probability = chosen[key]/count[group[rows]]
    assert np.isclose(probability.sum(), take.sum())
    return probability


def gate(stat, ref, covered, control):
    retained = all(ref[k] and stat["keep_"+k] >= .95*ref[k] for k in SETS)
    checks = [control.get(k+"_low") for k in ("precision", "mean")]
    if stat["sold"] < 100 or None in checks or stat["non_early_mean"] is None:
        return "UNKNOWN", retained
    passed = (min(checks) > 0 and stat["precision"] > ref["precision"] and stat["mean"] > ref["mean"]
              and stat["non_early_mean"] >= covered["non_early_mean"])
    return "PASS" if passed else "FAIL", retained


def timing_stats(d, pool, base, chosen, hi, feedback):
    prior = st.cohort(d, base, pool, hi)
    now = st.cohort(d, chosen, pool, hi)
    assert (chosen[now] >= base[now]).all() and np.isin(now, prior).all()
    return dict(original=len(prior), skipped=len(prior)-len(now), delayed=(chosen[now] > base[now]).sum(),
                fallback=(feedback[now, chosen[now]] < 0).sum(),
                extra_hours=(t.LAGS[chosen[now]]-t.LAGS[base[now]]).sum()*4)


def shared_support(flags):
    valid = (flags[:, :4] >= 0).all(1)
    codes = flags[:, :4].astype(int) @ (1 << np.arange(4))
    for key in KEYS:
        bits = sum(1 << LABELS.index(k) for k in key)
        yield key or "none", valid & masks(flags, key)[1], valid & (codes == bits)


def compare(d, flags, window, policy, source, pool, slots, base, moving, hi, month, weights,
            rows, controls, timing, previous, shared):
    ref, sets, draws = None, None, None
    for suffix, plan in [("", base), ("T", moving)]:
        idx = st.cohort(d, plan, pool, hi)
        col = plan[idx]
        obs = x.observe(d, idx, col, hi, month, weights)
        f = flags[idx, col]
        all_rows = np.ones(len(idx), bool)
        full = samples(obs, all_rows)
        if not suffix:
            ref, sets = x.summarize(obs, all_rows)
            draws = full
            for k in ("signals", "known", "early", "sold", "mean", *SETS):
                assert np.isclose(ref[k], previous[k]), (window, policy, source, k)
        else:
            ctrl = timing_control(d, pool, slots, plan, hi, month, weights, full)
            timing.append(dict(period=window, policy=policy, source=source,
                               **timing_stats(d, pool, base, moving, hi, flags[:, :, 4]), **ctrl))
        for k, selected, exact in shared_support(f):
            outcome, _ = x.summarize(obs, selected, sets)
            shared.append(dict(period=window, policy=policy, source=source, timing=suffix or "original",
                               votes=k, exact_pattern=exact.sum(), **outcome))
        for key in KEYS+EXTRA:
            tags = dict(period=window, policy=policy, source=source, rule=(key+suffix) or "base")
            valid, high, reject = masks(f, key)
            cohorts = dict(covered=valid, priority=high, standard=valid & ~high,
                           missing=~valid, veto=~reject)
            stats = {}
            for name, mask in cohorts.items():
                stat, _ = x.summarize(obs, mask, sets)
                stats[name] = stat
                rows.append(dict(**tags, cohort=name, **stat))
            assert sum(stats[k]["signals"] for k in ("priority", "standard", "missing")) == len(idx)
            matched = x.control(obs, valid, high)
            bar = x.same_bar(obs, valid, high)
            if not key and suffix:
                matched = ctrl
            delta = difference(samples(obs, high), draws, "base_")
            removed = difference(samples(obs, ~reject), draws, "")
            verdict, retained = gate(stats["priority"], ref, stats["covered"], matched)
            veto, keep = gate(stats["veto"], ref, ref, removed)
            controls.append(dict(**tags, **matched, **bar, **delta, **{"veto_"+k: a for k, a in removed.items()},
                                 priority=verdict, retained=retained, veto=veto if keep else "FAIL",
                                 veto_retained=keep, removed=reject.sum()))

def details(d, flags, policies):
    pairs, ledger = [], []
    for policy, (slots, base, moving) in policies.items():
        for suffix, plan in (("", base), ("T", moving)):
            ix = np.flatnonzero(plan >= 0)
            col = plan[ix]
            f = flags[ix, col]
            sid = d["sid"][ix]
            scores = {k: masks(f, k)[:2] for k in ["P", "M", "L", "A", "PMLA", "C", "F"]}
            for j, sym in enumerate(d["symbols"]):
                mask = sid == j
                entry = dict(symbol=sym, policy=policy+suffix, signals=mask.sum())
                for k, (valid, high) in scores.items():
                    entry[k+"_valid"] = (valid & mask).sum()
                    entry[k+"_high"] = (high & mask).sum()
                pairs.append(entry)
            for n, j in enumerate(ix):
                desc = d["desc"][j, col[n]]
                ledger.append(dict(id=j, policy=policy+suffix, source="B" if d["source"][j] == 2 else "P6",
                                   symbol=d["symbols"][sid[n]], lag=int(t.LAGS[col[n]]*4),
                                   utc=x.a.iso(int(d["times"][j, col[n]]*STEP)),
                                   **dict(zip(LABELS, f[n])),
                                   early=int(desc[t.PEAK] > 0) if desc[t.RESET] >= 0 else "",
                                   net=desc[t.NET] if np.isfinite(desc[t.NET]) else ""))
    export("pairs", pairs)
    export("signals", ledger)


def transitions(d, pool, base, plan, feedback, hi):
    idx = st.cohort(d, base, pool, hi)
    accepted = (plan[idx] >= 0) & (d["times"][idx, plan[idx].clip(0)] < hi)
    delayed = accepted & (plan[idx] > base[idx])
    first = feedback[idx, base[idx]]
    last = feedback[idx, plan[idx].clip(0)]
    groups = dict(same=accepted & ~delayed, later=delayed, skipped=~accepted,
                  fallback=accepted & (last < 0), supported=accepted & (last == 1),
                  observed_start=first >= 0)
    assert ((groups["fallback"] | groups["supported"]) == accepted).all()
    return {k: idx[mask] for k, mask in groups.items()}


def paired_entries(before, after):
    result = {}
    for k, valid, value in (("precision", "known", "early"), ("mean", "sold", "net")):
        common = before[valid] & after[valid]
        delta = after[value].astype(float)-before[value]
        result[k+"_n"] = common.sum()
        result[k+"_delta"] = v.mean(delta[common])
        lo, hi = None, None
        if np.unique(before["month"][common]).size >= 2:
            lo, hi = v.interval(v.draws(common.astype(float), before["month"], delta, before["weights"]))
        result[k+"_low"], result[k+"_high"] = lo, hi
    return result


def attribution(d, mask, base, plan, flags, hi, month, weights, tags, output):
    groups = transitions(d, mask, base, plan, flags[:, :, 4], hi)
    for name, idx in groups.items():
        obs = x.observe(d, idx, base[idx], hi, month, weights)
        same = np.ones(len(idx), bool)
        old, _ = x.summarize(obs, same)
        take = (plan[idx] >= 0) & (d["times"][idx, plan[idx].clip(0)] < hi)
        new = x.observe(d, idx[take], plan[idx[take]], hi, month, weights)
        current, _ = x.summarize(new, np.ones(take.sum(), bool))
        prior = x.observe(d, idx[take], base[idx[take]], hi, month, weights)
        delta = paired_entries(prior, new)
        output.append(dict(**tags, group=name, **{"old_"+k: val for k, val in old.items()},
                           **{"new_"+k: val for k, val in current.items()}, **delta))


def replay():
    meta = json.loads((OUT/"inputs.json").read_bytes())
    assert meta["ledger"] == st.read("inputs") and meta["flow"] == x.a.digest(OUT/"flow.npy")
    flags = np.load(OUT/"flow.npy", allow_pickle=False)
    d, h, _, _ = st.load_data()
    assert len(d["symbols"]) == 659 and flags.shape == (*d["slots"].shape, 7)
    policies = {}
    for policy in ("raw", "D"):
        slots = schedule(d, h, policy)
        plan = t.first_true(slots)
        if policy == "D":
            assert np.array_equal(plan, prev.choose("D", d, h, None))
        policies[policy] = slots, plan, dynamic(slots, flags[:, :, 4])
    rows, controls, timing, paired, shared = [], [], [], [], []
    stamp = d["times"][:, 0]
    for window, (lo, hi) in t.periods().items():
        window_mask = (stamp >= lo) & (stamp < hi)
        month = (stamp*STEP).astype("datetime64[ms]").astype("datetime64[M]").astype(int)
        month -= month[window_mask].min()
        n = month[window_mask].max()+1
        weights = np.random.default_rng(e.SEED).multinomial(n, np.ones(n)/n, size=5000).astype(float)
        previous = json.loads((prev.OUT/(window+".json")).read_bytes())
        for policy, values in policies.items():
            for source, mask in c.groups(d["source"] == 2).items():
                compare(d, flags, window, policy, source, mask & window_mask, *values, hi, month, weights,
                        rows, controls, timing, previous[source][policy], shared)
                attribution(d, mask & window_mask, values[1], values[2], flags, hi, month, weights,
                            dict(period=window, policy=policy, source=source), paired)
        print(window, len(controls), flush=True)
    assert len(rows) == 6000 and len(controls) == 1200 and len(timing) == 30
    export("matrix", rows)
    export("controls", controls)
    export("timing", timing)
    export("transitions", paired)
    export("common", shared)
    gates = {}
    for pol in policies:
        for src in ("P6", "B", "union"):
            for gate_name in ("priority", "veto"):
                decisions = {}
                for k in KEYS:
                    for suffix in ("", "T"):
                        key = k+suffix
                        if not key:
                            continue
                        subset = [r for r in controls if r["period"] in st.LATE and r["policy"] == pol
                                  and r["rule"] == key and r["source"] == src]
                        assert len(subset) == 2
                        results = {r[gate_name] for r in subset}
                        decisions[key] = "UNKNOWN" if "UNKNOWN" in results else (
                            "PASS" if results == {"PASS"} else "FAIL")
                gates[pol+"_"+src+"_"+gate_name] = decisions
                print(pol, src, gate_name, [k for k, val in decisions.items() if val == "PASS"])
    save("gates", gates)
    details(d, flags, policies)


if __name__ == "__main__":
    if not (OUT/"inputs.json").exists():
        data.previous()
        data.current()
        data.prepare()
    replay()
