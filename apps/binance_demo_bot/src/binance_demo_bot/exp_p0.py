"""P0: offline lifecycle audit. Keep the signed F01/04/02 inputs unchanged."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import exp_f02 as m
from exp_f02 import legs, f

DIGESTS = [
    "d3be39285507be5c7faaff5535c9461666e1a9b5098003587932569c422104b4",
    "14543b96071cd7822349ec6686df72a06710847c21256c8a5f2106c6b1484de4",
]


def overlay(data, rows, start, n):
    x = rows[:, :6].astype(float).T
    grid = np.arange(start, start+n)
    if (not np.isfinite(x).all() or not np.array_equal(x[0], grid*f.T)
            or np.intersect1d(data[0], grid).size):
        raise ValueError("bad daily grid")
    _, op, hi, lo, close, vol = x
    if (np.any(lo <= 0) or np.any(vol < 0) or np.any(hi < np.maximum(op, close))
            or np.any(lo > np.minimum(op, close))):
        raise ValueError("OHLCV")
    idx = np.argsort(np.r_[data[0], grid])
    cols = (grid, op, hi, lo, lo*vol)
    return tuple(np.r_[a, b][idx] for a, b in zip(data, cols)) + data[5:]


def reason(data, begin, end):
    t, op, hi, lo, q, ft, rate = data
    i, j = t.searchsorted([begin, end])
    if not np.array_equal(t[i:j+1], np.arange(begin, end+1)):
        return "gap"
    if q[i] <= 0:
        return "entry"
    if q[j] <= 0:
        return "inactive" if (q[j+1:] > 0).any() else "terminal"
    a, b = ft.searchsorted(begin, side="right")-1, ft.searchsorted(end)
    if a < 0 or b >= len(ft) or (np.diff(ft[a:b+1]) > 32).any():
        return "funding"
    return "known"


def scenario(data, begin, end, usd, multiplier):
    state = reason(data, begin, end)
    if state not in ("known", "terminal", "inactive"):
        return None
    t, op, hi, lo, q, ft, rate = data
    i, j = t.searchsorted([begin, end])
    if state == "terminal":
        j = i + np.flatnonzero(q[i:j] > 0)[-1] + 1
    a, b = ft.searchsorted([begin, t[j]])
    loc = ft[a:b] - begin
    if not np.array_equal(t[i+loc], ft[a:b]):
        raise ValueError("payment clock")
    rel = np.r_[hi[i:j], op[j]] / op[i]
    payments = np.zeros(len(rel))
    payments[loc] = rate[a:b] * op[i+loc] / op[i]
    cost = np.zeros(len(rel))
    cost[[0, -1]] = .001*multiplier*np.array([1, rel[-1]])
    if m.breach(rel, payments, cost):
        return -usd
    return float(usd*(1-rel[-1]+payments.sum()-cost.sum()))


def accounts(rows, usd, empty):
    strict = [(x[0], x[1], x[2]) for x in rows]
    panel = [(tick+1, None, None) for tick in empty]
    return dict(strict=m.account(sorted(panel+strict, key=lambda x: x[0]), usd),
                proxy=m.account([(x[0], x[1], x[3]) for x in rows], usd),
                stress=m.account([(x[0], x[1], x[4]) for x in rows], usd),
                downside=m.account(strict, usd, downside=True))


def verified_inputs():
    picks = legs.verified()
    for folder in (legs.OUT, m.OUT):
        manifest = f.read(folder/"manifest.json")
        legs.check({k: f.sha(Path(k)) for k in manifest}, manifest)
        files = f.read(folder/"checksums.json")
        names = ["manifest.json"] + [k for k in files if k.startswith("tickets-")]
        legs.check({k: f.sha(folder/k) for k in names}, files)
    data = {}
    hashes = f.read(legs.OUT/"cache.json")
    for s in sorted((set(picks.short) | set(picks.long)) - {""}):
        if f.sha(legs.OUT/"data"/(s+".npz")) != hashes[s]:
            raise ValueError(s)
        bars = legs.load(s)[1]
        if (any(not np.isfinite(col).all() for col in bars)
                or any((np.diff(bars[k]) <= 0).any() for k in (0, 5))):
            raise ValueError("invalid market series "+s)
        data[s] = bars
    zil = data["ZILUSDT"]
    for day, digest in enumerate(DIGESTS, 1):
        date = f"2022-04-{day:02}"
        path = m.OUT.parent/"exp-f02-review"/f"ZILUSDT-15m-{date}.zip"
        if f.sha(path) != digest:
            raise ValueError("daily checksum")
        zil = overlay(zil, pd.read_csv(path, header=None).values,
                      int(pd.Timestamp(date, tz="UTC").timestamp()/900), 96)
    data["ZILUSDT"] = zil
    return picks, data


def audit(h, picks, data, issues):
    summary = {}
    for rule in ("growth", "query"):
        name = f"tickets-{rule}-{h}.csv"
        ref = pd.read_csv(f.W/name)
        other = pd.read_csv(legs.OUT/name)
        keys = ["tick", "short", "long", "state"]
        pd.testing.assert_frame_equal(ref[keys], other[keys])
        counts = dict(total=len(ref), original_unknown=int((ref.state != "known").sum()),
                      unresolved=0, repaired=0)
        for row in ref.itertuples():
            begin = row.tick+1
            states = []
            for side in ("short", "long"):
                symbol = getattr(row, side)
                state = reason(data[symbol], begin, begin+4*h)
                states.append(state)
                if state != "known" or row.state != "known":
                    issues.append((rule, h, row.tick, symbol, side, row.state, state))
            if states != ["known", "known"]:
                counts["unresolved"] += 1
            elif row.state != "known":
                counts["repaired"] += 1
        summary[rule] = counts

    prior, empty = m.prepare(h, picks[picks.rule == "query"], data)
    tickets = pd.read_csv(m.OUT/f"tickets-{h}.csv")
    pd.testing.assert_frame_equal(prior[["tick", "short", "keep"]].rename(columns={"short":"symbol"}),
                                  tickets[["tick", "symbol", "keep"]])
    rows, reasons = [], []
    usd = 10000/h
    for row in tickets[tickets.keep].sort_values("tick").itertuples():
        begin, end = row.tick+1, row.tick+1+4*h
        bars = data[row.symbol]
        state = reason(bars, begin, end)
        base, stress = (scenario(bars, begin, end, usd, k) for k in (1, 2))
        if row.known:
            legs.same([base, stress], [-usd if row.base_loss else row.net,
                                       -usd if row.stress_loss else row.net-row.cost])
        else:
            reasons.append(state if state != "known" else "repaired")
            issues.append(("positive", h, row.tick, row.symbol, "short", "unknown", state))
        rows.append((begin, end, base if state == "known" else None, base, stress))
    summary["positive"] = dict(total=len(rows), empty=len(empty),
                               changes={x: reasons.count(x) for x in sorted(set(reasons))},
                               **accounts(rows, usd, empty))
    return summary


def run():
    picks, data = verified_inputs()
    issues = []
    report = {h: audit(h, picks, data, issues) for h in f.H}
    out = m.OUT.parent/"exp-p0"
    out.mkdir(exist_ok=False)
    cols = ["rule", "hours", "decision_tick", "symbol", "side", "original_ticket", "leg"]
    pd.DataFrame(issues, columns=cols).to_csv(out/"issues.csv", index=False)
    result = dict(verdict="NOT_SHOWN", official_settlement="UNKNOWN", scenarios=report,
                  code=f.sha(Path(__file__)), daily=DIGESTS, ledger=f.sha(out/"issues.csv"),
                  inputs={x.name:f.sha(x/"checksums.json") for x in (f.W, legs.OUT, m.OUT)})
    (out/"audit.json").write_text(json.dumps(result, allow_nan=False, indent=2))
    print(out)


if __name__ == "__main__":
    run()
