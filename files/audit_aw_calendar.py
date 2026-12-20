"""Common timing diagnostic on independent signal streams."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_aw_selection import OUT, export, months, path, resample, transition, x
from audit_p6_transfer import gate
from audit_p6_external import c, st, t


def calendar(intervals, start, spans, size):
    # Entries at t cannot affect the reading at t. Exit at t releases the symbol.
    diff = np.zeros(size+1, int)
    for clock, due in intervals:
        if due > clock+1:
            diff[clock+1] += 1
            diff[due] -= 1
    level = np.cumsum(diff[:-1])
    assert (level >= 0).all() and (level <= 10).all()
    result = np.full(size, -1)
    for l, h, _ in spans:
        result[max(start, l):h] = level[max(start, l):h]
    return result


def calendars():
    meta = path.read("core")
    size = meta["periods"]["continuous"]["hi"]
    with (OUT/"aw_signals.csv").open(encoding="utf-8-sig") as f:
        records = list(csv.DictReader(f))
    levels = {}
    for name, info in meta["periods"].items():
        source = [v[3] for v in transition.read("aw_"+name+"_inputs") if v[0]]
        audited = [v for v in records if v["period"] == name]
        assert len(source) == len(audited)
        spans = []
        for r, v in zip(source, audited):
            assert r[2] == v["symbol"] and x.a.iso(r[0]*x.STEP) == v["utc"]
            if v["decision"] == "filled":
                spans.append((r[0], r[4]))
        levels[name] = calendar(spans, source[0][0], info["spans"], size)
    levels["full"] = np.where(levels["continuous"] >= 0, levels["continuous"], levels["discovery"])
    return levels, set(meta["cohort"])


def replay():
    d = t.sample()
    levels, cohort = calendars()
    result = []
    watch = d["times"][:, 0]
    outside = ~np.isin(d["symbols"][d["sid"]], list(cohort))
    for policy in ("raw", "D"):
        with np.load(OUT/(policy+".npz")) as data:
            plan, active = data["plan"], data["active"]
        for window, (lo, hi) in t.periods().items():
            pool = (watch >= lo) & (watch < hi)
            for src, mask in c.groups(d["source"] == 2).items():
                for scope in ("all", "outside"):
                    idx = st.cohort(d, plan, pool & mask & (outside if scope == "outside" else True), hi)
                    col = plan[idx]
                    stamp = d["times"][idx, col]
                    month = np.zeros(len(watch), int)
                    m = months(stamp)
                    month[idx] = m-m.min()
                    obs = x.observe(d, idx, col, hi, month, resample(month[idx]))
                    base, ref = x.summarize(obs, np.ones(len(idx), bool))
                    candidates = {"AW": levels["full"][stamp], "own": active[idx]}
                    if window in ("validation", "test"):
                        candidates["reset"] = levels[window][stamp]
                    for calendar_name, pressure in candidates.items():
                        valid = pressure >= 0
                        keep = valid & (pressure < 10)
                        selected, _ = x.summarize(obs, keep, ref)
                        rejected, _ = x.summarize(obs, valid & ~keep, ref)
                        eligible, _ = x.summarize(obs, valid, ref)
                        ctrl = x.control(obs, valid, keep)
                        point, strict, retain = gate(selected, eligible, base, ctrl)
                        result.append(dict(period=window, policy=policy, source=src, scope=scope,
                                           calendar=calendar_name, total=base["signals"], **selected,
                                           **{"busy_"+k: v for k, v in rejected.items()},
                                           **{"control_"+k: v for k, v in ctrl.items()},
                                           point=point, strict=strict, retain=retain))
    assert len(result) == 144
    export("calendar", result)


def costs(net, old=.0015, new=.003):
    return (1+net)*(1+old)/(1-old)*(1-new)/(1+new)-1


def stress():
    import hashlib
    from audit_p6_transfer import choose

    gates = json.loads((OUT/"gates.json").read_bytes())
    d = t.sample()
    cohort = path.read("core")["cohort"]
    rows = []
    for policy in ("raw", "D"):
        with np.load(OUT/(policy+".npz")) as z:
            plan = z["plan"]
            tags = {k: z[k] for k in z.files if k != "plan"}
        for src, mask in c.groups(d["source"] == 2).items():
            for key, result in gates[policy+"_"+src+"_point"].items():
                if result != "PASS":
                    continue
                selected = mask & choose(tags, key)[1]
                for window, (lo, hi) in t.periods().items():
                    watch = d["times"][:, 0]
                    idx = st.cohort(d, plan, selected & (watch >= lo) & (watch < hi), hi)
                    col = plan[idx]
                    desc = d["desc"][idx, col]
                    sold = (desc[:, t.SALE] < hi) & np.isfinite(desc[:, t.NET])
                    net = desc[sold, t.NET]
                    symbols = d["sid"][idx[sold]]
                    outside = ~np.isin(d["symbols"][symbols], cohort)
                    clock = d["times"][idx[sold], col[sold]]
                    _, distinct = np.unique(symbols*1000000+clock, return_index=True)
                    month = months(clock)
                    month -= month.min()
                    total = np.bincount(month, weights=net)
                    low, high = x.v.interval(x.v.draws(np.ones(len(net)), month, net, resample(month)))
                    rows.append(dict(period=window, policy=policy, source=src, rule=key,
                                     membership=hashlib.sha256(idx.tobytes()).hexdigest(),
                                     sold=len(net), mean=net.mean(), low=low, high=high,
                                     median=np.median(net), stress=costs(net).mean(),
                                     ex5=x.v.mean(np.sort(net)[:-5]), distinct=len(distinct),
                                     dedup=net[distinct].mean(), external=outside.sum(),
                                     outside=x.v.mean(net[outside]), months=len(np.unique(month)),
                                     positive=(total > 0).sum()))
    export("stress", rows)


if __name__ == "__main__":
    replay()
    stress()
