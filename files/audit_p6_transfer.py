"""AW selection principles on the unlimited P6/B signal ledger."""
import itertools
import json
from pathlib import Path
import sys

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_aw_selection import OUT, export, months, resample, save, x
from audit_p6_external import c, prev, st, t

TAGS = "NHRQVK"
KEYS = ["".join(k) for n in range(7) for k in itertools.combinations(TAGS, n)]+["W", "E"]


def by_bar(stamp):
    edges = np.r_[0, np.flatnonzero(np.diff(stamp) != 0)+1, len(stamp)]
    return zip(edges[:-1], edges[1:])


def history(values):
    # Prior 180 opens, including clocks with no entry.
    out = np.full(len(values), np.nan)
    if len(values) > 180:
        out[180:] = np.median(np.lib.stride_tricks.sliding_window_view(values[:-1], 180), axis=1)
    return out


def pressure(stamp, sid, end, accepted, origin):
    # Admission decisions are frozen. Each sale affects only that open and later.
    n = int(stamp[-1]-origin)+1
    opened = np.bincount(stamp[accepted]-origin, minlength=n)
    closed = np.bincount((end[accepted]-origin).clip(0, n), minlength=n+1)[:n]
    live = np.cumsum(opened-closed)-opened
    assert (live >= 0).all()
    launches = np.r_[0, np.cumsum(opened)]
    count = launches[:-1]-launches[np.maximum(0, np.arange(n)-6)]
    ix = stamp-origin
    return live[ix], history(live)[ix], count[ix], history(count)[ix]


def support(stamp, sid, end, n, h):
    # Chronological tie order already fixed upstream.
    free = {}
    out = np.zeros(len(stamp), bool)
    for j, (clock, sym, due) in enumerate(zip(stamp, sid, end)):
        if clock >= free.get(sym, 0):
            free[sym] = max(due if n else 0, clock+6 if h else 0)
            out[j] = True
    return out


def leaders(stamp, sid):
    out = np.zeros(len(stamp), bool)
    for lo, hi in by_bar(stamp):
        _, first = np.unique(sid[lo:hi], return_index=True)
        out[lo+np.sort(first)[:(len(first)+1)//2]] = True
    return out


def vectors(clock, symbols, close, origin):
    # 85 closes strictly preceding the entry. Gaps invalidate correlation.
    z = close[symbols[:, None], clock-origin-np.arange(85, 0, -1)]
    returns = np.diff(np.log(z), axis=1)
    centered = returns-returns.mean(1, keepdims=True)
    return centered/np.maximum(1e-12, np.linalg.norm(centered, axis=1, keepdims=True))


def correlations(stamp, sid, due, live, close, origin):
    book = {}
    value = np.zeros(len(stamp))
    for lo, hi in by_bar(stamp):
        clock = stamp[lo]
        book = {s: end for s, end in book.items() if end > clock}
        if book:
            held = np.array(list(book))
            candidates = sid[lo:hi]
            old = vectors(clock, held, close, origin)
            new = vectors(clock, candidates, close, origin)
            inner = new @ old.T
            inner[candidates[:, None] == held] = 0
            value[lo:hi] = np.maximum(0., inner.max(1))
        for j in range(lo, hi):
            if live[j]:
                assert sid[j] not in book
                book[sid[j]] = due[j]
    return value


def flags(d, h, plan, close, origin, clock):
    idx = np.flatnonzero(plan >= 0)
    col = plan[idx]
    times = d["times"][idx, col]
    rank = np.nan_to_num(h[idx, col], nan=-1.)
    order = np.lexsort((idx, -rank, d["source"][idx] == 2, times))
    idx, col, stamp = idx[order], col[order], times[order]
    sid = d["sid"][idx]
    due = d["desc"][idx, col, t.SALE].astype(int)
    sd = d["x"][idx, col, 2]
    assert (stamp < due).all() and (sd > 0).all()
    nh = support(stamp, sid, due, True, True)
    active, median, count, usual = pressure(stamp, sid, due, nh, origin+85)
    corr = correlations(stamp, sid, due, nh, close, origin)
    weight = np.clip(.1*np.clip(.04/sd, .6, 1.4)/(1+corr), .04, .16)
    def yes(values, result):
        return np.where(np.isfinite(values), result, -1)
    tags = dict(N=support(stamp, sid, due, True, False), H=support(stamp, sid, due, False, True),
                NH=nh, R=leaders(stamp, sid), Q=yes(median, active <= median),
                V=sd <= .04, K=yes(corr, corr <= .5), W=yes(weight, weight >= .10),
                E=yes(usual, count <= usual))
    stats = dict(active=active, median=median, prior24=count, typical24=usual, corr=corr,
                 sd=sd, weight=weight, rank=rank[order])
    result = {}
    for key, arr in {**tags, **stats}.items():
        result[key] = np.full(len(plan), np.nan)
        result[key][idx] = arr
    print(clock, len(idx), "tags ready", flush=True)
    return result


def build():
    d, h, _, _ = st.load_data()
    meta = st.read("inputs")
    bars = st.w.OUT/"bars.npz"
    assert len(d["symbols"]) == 659 and x.a.digest(bars) == meta["bars"]
    with np.load(bars, allow_pickle=False) as z:
        origin = min(int(z[s][0, 0]//x.STEP) for s in d["symbols"])-85
        last = int(d["times"][d["slots"]].max())
        close = np.full((659, last-origin+1), np.nan)
        for j, sym in enumerate(d["symbols"]):
            history_bars = z[sym]
            bar = history_bars[:, 0].astype(int)//x.STEP
            use = bar <= last
            close[j, bar[use]-origin] = history_bars[use, 4]
    for clock, plan in [("raw", np.zeros(len(h), int)), ("D", prev.choose("D", d, h, None))]:
        tag = flags(d, h, plan, close, origin, clock)
        np.savez(OUT/(clock+".npz"), plan=plan, **tag)
    save("transfer_inputs", dict(inputs=meta, hashes={k: x.a.digest(OUT/(k+".npz")) for k in ("raw", "D")}))


def choose(tags, key):
    subset = key.replace("NH", "J")
    valid = np.ones(len(tags["N"]), bool)
    high = valid.copy()
    for k in subset:
        values = tags["NH" if k == "J" else k]
        valid &= values >= 0
        high &= values == 1
    return valid, high


def gate(chosen, eligible, base, ctrl):
    keep = all(base[k] and chosen["keep_"+k] >= .95*base[k] for k in prev.SETS)
    if (chosen["sold"] < 100 or chosen["precision"] is None or ctrl["precision"] is None
            or chosen["non_early_mean"] is None):
        return "UNKNOWN", "UNKNOWN", keep
    ok = chosen["mean"] > 0 and chosen["precision"] > ctrl["precision"]
    strict = (ok and chosen["non_early_mean"] >= eligible["non_early_mean"]
              and all(ctrl[k] is not None and ctrl[k] > 0 for k in ("precision_low", "mean_low")))
    return "PASS" if ok else "FAIL", "PASS" if strict else "FAIL", keep


def evaluate(d, plan, tag, name, lo, hi, policy, source, mask, rows, controls):
    watch = d["times"][:, 0]
    idx = st.cohort(d, plan, mask & (watch >= lo) & (watch < hi), hi)
    col = plan[idx]
    month = months(d["times"][idx, col])
    month -= month.min()
    by_watch = np.zeros(len(watch), int)
    by_watch[idx] = month
    obs = x.observe(d, idx, col, hi, by_watch, resample(month))
    tags = {k: val[idx] for k, val in tag.items()}
    base, sets = x.summarize(obs, np.ones(len(idx), bool))
    previous = json.loads((prev.OUT/(name+".json")).read_bytes())[source][policy]
    for k in ("signals", "known", "early", "sold", "mean", *prev.SETS):
        assert np.isclose(base[k], previous[k]), (source, policy, name, k)
    for key in KEYS:
        valid, high = choose(tags, key)
        common = dict(period=name, policy=policy, source=source, rule=key or "base")
        chosen, _ = x.summarize(obs, high, sets)
        covered, _ = x.summarize(obs, valid, sets)
        other, _ = x.summarize(obs, valid & ~high, sets)
        assert chosen["signals"]+other["signals"] == covered["signals"]
        rows.append(dict(**common, **chosen, available=covered["signals"],
                         missing=len(idx)-covered["signals"], eligible_mean=covered["mean"],
                         eligible_precision=covered["precision"], other_mean=other["mean"],
                         other_precision=other["precision"], other_sold=other["sold"],
                         other_known=other["known"], other_early=other["early"]))
        ctrl = x.control(obs, valid, high)
        bar = x.same_bar(obs, valid, high)
        point, strict, keep = gate(chosen, covered, base, ctrl)
        controls.append(dict(**common, **ctrl, **bar, point=point, strict=strict, keep=keep))

def gates(controls):
    results = {}
    for clock in ("raw", "D"):
        for src in ("P6", "B", "union"):
            for name in ("point", "strict"):
                outcomes = {}
                for rule in KEYS[1:]:
                    subset = [r for r in controls if r["period"] in st.LATE and r["source"] == src
                              and r["policy"] == clock and r["rule"] == rule]
                    assert len(subset) == 2
                    values = {r[name] for r in subset}
                    outcomes[rule] = ("UNKNOWN" if "UNKNOWN" in values else
                                      "PASS" if values == {"PASS"} else "FAIL")
                results[clock+"_"+src+"_"+name] = outcomes
                print(clock, src, name, [k for k, a in outcomes.items() if a == "PASS"], flush=True)
    return results


def details(d, clock, plan, tag, pairs, ledger):
    idx = np.flatnonzero(plan >= 0)
    col = plan[idx]
    tags = {k: val[idx] for k, val in tag.items()}
    aliases = {k: choose(tags, k)[1] for k in ["N", "H", "NH", "R", "Q", "V", "K", "W", "E", "NHRQVK"]}
    for j, name in enumerate(d["symbols"]):
        select = d["sid"][idx] == j
        pairs.append(dict(symbol=name, policy=clock, signals=select.sum(),
                          **{k: (select & high).sum() for k, high in aliases.items()}))
    for j, i in enumerate(idx):
        row = d["desc"][i, col[j]]
        ledger.append(dict(policy=clock, id=i, symbol=d["symbols"][d["sid"][i]],
                           source="B" if d["source"][i] == 2 else "P6",
                           utc=x.a.iso(int(d["times"][i, col[j]]*x.STEP)), lag=int(t.LAGS[col[j]])*4,
                           **{k: val[j] if np.isfinite(val[j]) else "" for k, val in tags.items()},
                           early=int(row[t.PEAK] > 0) if row[t.RESET] >= 0 else "",
                           net=row[t.NET] if np.isfinite(row[t.NET]) else ""))


def replay():
    meta = json.loads((OUT/"transfer_inputs.json").read_bytes())
    assert meta["inputs"] == st.read("inputs")
    d = t.sample()
    rows, controls, pairs, ledger = [], [], [], []
    for policy in ("raw", "D"):
        path = OUT/(policy+".npz")
        assert x.a.digest(path) == meta["hashes"][policy]
        with np.load(path, allow_pickle=False) as z:
            plan = z["plan"]
            tags = {k: z[k] for k in z.files if k != "plan"}
        for name, (lo, hi) in t.periods().items():
            for source, mask in c.groups(d["source"] == 2).items():
                evaluate(d, plan, tags, name, lo, hi, policy, source, mask, rows, controls)
            print(name, len(rows), flush=True)
        details(d, policy, plan, tags, pairs, ledger)
    assert len(rows) == len(controls) == 1980 and len(pairs) == 1318
    export("matrix", rows)
    export("controls", controls)
    export("pairs", pairs)
    export("signals", ledger)
    save("gates", gates(controls))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    build()
    replay()
