"""Attribute historical AW+S portfolio selection. See docs/specs/p6-transfer.md."""
import csv
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_swing_path as path
import audit_swing_transition as transition
import audit_p6_external as x

OUT = x.a.ROOT/".runtime/p6_transfer_20261220"
COST = x.a.COST
SEED = 20261220


def export(name, rows):
    OUT.mkdir(exist_ok=True)
    with (OUT/(name+".csv")).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save(name, obj):
    OUT.mkdir(exist_ok=True)
    (OUT/(name+".json")).write_text(json.dumps(obj, allow_nan=False, default=np.generic.item), encoding="utf8")


def months(stamp):
    return (stamp*x.STEP).astype("datetime64[ms]").astype("datetime64[M]").astype(int)


def resample(month):
    n = int(month.max()+1)
    return np.random.default_rng(SEED).multinomial(n, np.ones(n)/n, size=5000).astype(float)


def diagnostics(stamp, grade, net, take):
    month = months(stamp)
    month -= month.min()
    base = dict(month=month, weights=resample(month), known=grade >= 0, early=grade > 0,
                sold=np.isfinite(net), net=np.nan_to_num(net), bucket=month,
                bar_bucket=np.unique(stamp, return_inverse=True)[1])
    valid = np.ones(len(take), bool)
    return {**x.control(base, valid, take), **x.same_bar(base, valid, take)}


def accept(stamp, symbol, end, overlap, pause, slots=None):
    # Independent counterfactuals without budget constraints.
    held, free, finishes = {}, {}, []
    mask = np.zeros(len(stamp), bool)
    for j, (i, s, due) in enumerate(zip(stamp, symbol, end)):
        if overlap and i < held.get(s, 0) or pause and i < free.get(s, 0):
            continue
        if slots is not None:
            finishes = [a for a in finishes if a > i]
            if len(finishes) >= slots:
                continue
            finishes.append(due)
        mask[j] = True
        held[s] = due
        free[s] = i+6
    return mask


def fraction(sd, margin, corr, mode):
    if mode == "fixed":
        return .10
    scale = 1. if mode == "no_vol" else min(1.4, max(.6, .04/sd))
    bonus = 0. if mode == "no_margin" else min(.3, max(0., margin/sd))
    penalty = 0. if mode == "no_corr" else corr
    return min(.16, max(.04, .1*scale*(1+bonus)/(1+penalty)))


def prepare(panel, meta, name):
    rows = [v[3] for v in transition.read("aw_"+name+"_inputs") if v[0]]
    symbols = {sym: k for k, sym in enumerate(meta["syms"])}
    origin = meta["origin"]
    stamp = np.array([r[0] for r in rows])
    assert np.all(np.diff(stamp) >= 0)
    symbol = np.array([symbols[r[2]] for r in rows])
    grade = np.array([r[6] for r in rows])
    end = np.array([r[4] for r in rows])
    bound = np.array([r[5] for r in rows])
    assert (stamp < end).all() and (end <= bound).all()
    entry = stamp-origin
    sale = end-origin
    buy = panel["o"][entry, symbol]
    sell = panel["c"][sale-1, symbol].copy()
    sold = end < bound
    sell[sold] = panel["o"][sale[sold], symbol[sold]]
    gross = sell/buy*(1-COST)/(1+COST)
    assert np.isfinite(gross).all()
    main = defaultdict(list)
    for j, i in enumerate(entry):
        main[i].append(j)
    events = [(i, np.asarray(group)) for i, group in main.items()]
    scale = panel["sd"][entry-1, symbol]
    assert np.isfinite(scale).all() and (scale > 0).all()
    return dict(rows=rows, stamp=stamp, symbol=symbol, grade=grade, end=end, bound=bound,
                gross=gross, net=np.where(sold, gross-1, np.nan), buy=buy, events=events,
                panel=panel, sd=scale, cache={}, origin=origin)


def account(d, mode="aw", rng=None):
    # Event-time replay. Proceeds are known only at the actual exit open.
    rows, prices, cache = d["rows"], d["panel"], d["cache"]
    origin = d["origin"]
    paid = np.zeros(len(rows))
    reasons = np.full(len(rows), "", dtype="<U10")
    load = np.zeros(len(rows), int)
    cash = 10000.
    book, free = {}, {}
    for i, group in d["events"]:
        for s, k in list(book.items()):
            if rows[k][4] <= i+origin:
                cash += paid[k]*d["gross"][k]
                del book[s]
        equity = cash+sum(paid[k]/(d["buy"][k]*(1+COST))*prices["o"][i, s]*(1-COST)
                          for s, k in book.items())
        order = group
        if len(group) > 1:
            if rng is not None:
                order = rng.permutation(group)
            elif mode == "reverse":
                order = group[::-1]
        for j in order:
            s = d["symbol"][j]
            load[j] = len(book)
            if s in book:
                reasons[j] = "overlap"
            elif i < free.get(s, 0):
                reasons[j] = "pause"
            elif len(book) >= 10:
                reasons[j] = "slots"
            elif cash <= 1e-9:
                reasons[j] = "cash"
            else:
                key = (j, tuple(sorted(book)))
                if key not in cache:
                    corr = 0.
                    if book:
                        returns = np.diff(np.log(prices["c"][i-85:i, [s, *book]]), axis=0)
                        returns -= returns.mean(0)
                        unit = returns/np.maximum(1e-12, np.linalg.norm(returns, axis=0))
                        corr = max(0., float((unit[:, 0] @ unit[:, 1:]).max()))
                    cache[key] = corr
                w = fraction(d["sd"][j], rows[j][8], cache[key], mode)
                paid[j] = min(cash, equity*w)
                cash -= paid[j]
                book[s] = j
                free[s] = i+6
                reasons[j] = "filled"
    return paid, reasons, load


def score(d, mask, paid=None):
    sold = mask & np.isfinite(d["net"])
    known = mask & (d["grade"] >= 0)
    early = mask & (d["grade"] > 0)
    def unique(threshold):
        return len({(d["rows"][j][2], d["rows"][j][7]) for j in np.flatnonzero(mask & (d["grade"] >= threshold))})
    net = d["net"]
    q = dict(signals=mask.sum(), known=known.sum(), early=early.sum(), peaks=unique(1),
             cycles=unique(3), sold=sold.sum(), precision=x.v.ratio(early.sum(), known.sum()),
             mean=x.v.mean(net[sold]), median=float(np.median(net[sold])) if sold.any() else None,
             weighted=None, portfolio=None, best5=None, ex5=None)
    if paid is not None:
        pnl = paid*(d["gross"]-1)
        q.update(portfolio=pnl.sum()/10000, weighted=np.average(net[sold], weights=paid[sold]),
                 best5=np.sort(pnl)[-5:].sum(), ex5=x.v.mean(np.sort(net[sold])[:-5]))
    return q


def reference(panel, meta, name, d, paid):
    origin = meta["origin"]
    spans = [(l-origin, h-origin, set(m)) for l, h, m in meta["periods"][name]["spans"]]
    main = defaultdict(list)
    for row, col in zip(d["rows"], d["symbol"]):
        t, _, _, _, end, bound, _, _, margin = row
        main[t-origin].append((col, end-origin if end < bound else None, margin))
    ref = path.d.account(panel, spans, main, {}, "base", COST)
    real = [(col, t, value) for col, t, _, _, value in ref["tickets"]]
    expected = [(d["symbol"][j], d["stamp"][j]-origin, paid[j]) for j in np.flatnonzero(paid)]
    assert np.allclose(expected, real, rtol=1e-9, atol=1e-7)
    original = transition.read("aw_"+name)["arms"]["base"]["portfolio"]
    result = score(d, paid > 0, paid)
    assert np.isclose(result["portfolio"], ref["net"]) and np.isclose(ref["net"], original["net"])
    assert result["peaks"] == original["early"] and result["cycles"] == original["full"]


def simulate(name, panel, meta, stats, control, records, paths, iterations):
    d = prepare(panel, meta, name)
    args = d["stamp"], d["symbol"], d["end"]
    def add(key, mask, budget=None):
        result = score(d, mask, budget)
        stats.append(dict(period=name, mode=key, **result))
        return result
    add("all", np.ones(len(d["rows"]), bool))
    for k, params in [("N", (True, False)), ("H", (False, True)), ("NH", (True, True)),
                      ("NH10", (True, True, 10))]:
        add(k, accept(*args, *params))
    for mode in ("fixed", "no_vol", "no_margin", "no_corr", "reverse", "aw"):
        paid, reasons, load = account(d, mode)
        q = add(mode, paid > 0, paid)
    reference(panel, meta, name, d, paid)
    control.append(dict(period=name, **diagnostics(d["stamp"], d["grade"], d["net"], paid > 0)))
    for reason in ("overlap", "pause", "slots", "cash"):
        add(reason, reasons == reason)
    for j, r in enumerate(d["rows"]):
        records.append(dict(period=name, utc=x.a.iso(r[0]*x.STEP), symbol=r[2], rank=r[1],
                            margin=r[8], slots_before=load[j], decision=reasons[j], paid=paid[j],
                            grade=r[6], net=d["net"][j] if np.isfinite(d["net"][j]) else ""))
    rng = np.random.default_rng(SEED)
    print(name, q, flush=True)
    for j in range(iterations):
        alt, _, _ = account(d, rng=rng)
        paths.append(dict(period=name, draw=j, **score(d, alt > 0, alt)))


def replay(iterations=300):
    meta = path.read("core")
    panel = path.aw_panel(meta)
    stats, controls, records, paths = [], [], [], []
    files = [path.OUT/"core.json", path.OUT/"context.npz", path.w.OUT/"bars.npz"]
    for name in ("validation", "test", "continuous", "discovery"):
        files.extend([transition.OUT/("aw_"+name+suffix+".json") for suffix in ("", "_inputs")])
        simulate(name, panel, meta, stats, controls, records, paths, iterations)
        for key, data in (("aw", stats), ("aw_control", controls), ("aw_signals", records), ("permutations", paths)):
            export(key, data)
    save("aw_inputs", {str(k): x.a.digest(k) for k in files})


if __name__ == "__main__":
    replay()
