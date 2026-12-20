"""Isolated observation only. UTC 4h snapshot files are immutable."""
import json
import sys
import time
import traceback
from pathlib import Path
import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_p6_attribution import ref, x, t
import p6_shadow_feed as feed
import p6_trends as live


def scorer():
    d, old, _, _ = ref.st.load_data()
    rows, j = np.where(d["slots"])
    features = d["x"][rows, j]
    ready = d["desc"][rows, j, t.RESET]
    cut = t.m.BOUND[-1]
    past = d["times"][rows, j] < cut
    train = (ready >= 0) & (ready <= cut)
    assert (past[train]).all()
    y = d["desc"][rows, j, t.PEAK] > 0
    model = t.e.r.fit_logit(features[train], y[train])
    score = t.e.r.predict(model, features)
    groups = d["source"][rows]*5+j
    refs = {}
    for group in np.unique(groups):
        test = ~past & (groups == group)
        prior = np.sort(score[past & (groups == group)])
        refs[group] = prior, t.v.percentile(prior, prior)
        a = t.v.percentile(prior, score[test])
        np.testing.assert_allclose(t.v.percentile(t.v.percentile(prior, prior), a),
                                   old[rows[test], j[test]], atol=1e-8)

    def rank(f, group):
        prior, ranks = refs[group]
        def percentile(a, b):
            return (a.searchsorted(b)+a.searchsorted(b, side="right"))/(2*len(a))
        value = percentile(prior, t.e.r.predict(model, np.array(f)))
        return float(percentile(ranks, value))
    return rank


def panel(bars):
    ix = np.flatnonzero(np.diff(bars[:, 0]) != x.STEP)
    if len(ix):
        bars = bars[ix[-1]+1:]
    if len(bars) < 367:
        return None
    clock = bars[:, 0].astype(int)//x.STEP
    o, h, l, c, v = bars[:, 1:].T
    sd, atr, _, _ = live.features(clock, h, l, c)
    valid = np.flatnonzero(np.isfinite(sd[:-1]))
    if not len(valid):
        return None
    p = dict(t=clock, o=o, h=h, l=l, c=c, v=v, sd=sd, atr=atr)
    origin = t.e.crest.origins(c, sd, valid[0])
    events = live.advance({}, bars[:, :5])
    ranks = {r["t"]: r["rank"] for r in events if r["kind"] == "watch"}
    original = {r["t"]-clock[0]: ranks[r["watch"]] for r in events if r["kind"] == "start"}
    extra = {i: 2 for i in t.e.recoveries(p, origin, valid[0], original)}
    return p, origin, {**original, **extra}


def snapshot(clock, folder, names, missing, score):
    btc = np.load(folder/"BTCUSDT.npy")
    market = np.full(clock+1, np.nan)
    market[btc[:, 0].astype(int)//x.STEP] = btc[:, 4]
    origin = clock-1000
    close = np.full((len(names), 1001), np.nan)
    events, entries, cold = [], [], []
    for sid, sym in enumerate(names):
        if sym in missing:
            continue
        data = panel(np.load(folder/(sym+".npy")))
        if data is None:
            cold.append(sym)
            continue
        p, low, watches = data
        close[sid, p["t"]-origin] = p["c"]
        for w, src in sorted(watches.items()):
            watch = int(p["t"][w])
            if src == 2 and watch == clock:
                events.append(dict(symbol=sym, stream="B", watch=watch, price=p["o"][w]))
            for j, lag in enumerate(t.LAGS):
                i = w+lag
                if i >= len(p["c"]):
                    break
                if src == 2 and j == 0:
                    continue
                f = t.features(p, i, w, low[i-1], src, market)
                rank = score(f, src*5+j)
                if rank < (5/6 if not j else 2/3):
                    continue
                sale = t.simple(p, low, i)+int(p["t"][0])
                entries.append((int(p["t"][i]), src == 2, -rank, sid, sale, f[2], watch, p["o"][i]))
                break
    entries.sort()
    if entries:
        stamp, _, _, sid, end, sd, _, _ = np.array(entries).T
        stamp, sid, end = stamp.astype(int), sid.astype(int), end.astype(int)
        live_mask = ref.support(stamp, sid, end, True, True)
        count, usual, _, _ = ref.pressure(stamp, sid, end, live_mask, origin+85)
        corr = ref.correlations(stamp, sid, end, live_mask, close, origin)
        for j in np.flatnonzero(stamp == clock):
            _, b, rank, k, _, scale, watch, price = entries[j]
            ok = not missing and np.isfinite(corr[j]) and np.isfinite(usual[j])
            tag = bool(count[j] <= usual[j] and scale <= .04 and corr[j] <= .50) if ok else None
            events.append(dict(stream="D", symbol=names[k], watch=watch, price=price, score=-rank,
                               source="B" if b else "P6", QVK=tag, sd=scale, active=count[j],
                               median=usual[j] if ok else None, corr=corr[j] if ok else None))
    return dict(clock=clock, observed=time.time(), universe=len(names), cold=cold,
                missing=missing, events=events, opening=x.a.iso(clock*x.STEP))


def record(root, result):
    path = root/("snapshot-%s.json" % result["clock"])
    if path.exists():
        return
    result["late"] = result["observed"]-result["clock"]*x.STEP/1000 > 900
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, default=np.generic.item, allow_nan=False, indent=2))
    tmp.rename(path)


def run():
    root = feed.ROOT
    root.mkdir(exist_ok=True, parents=True)
    score = scorer()
    while not (root/"STOP").exists():
        clock = feed.now()
        try:
            if not (root/("snapshot-%s.json" % clock)).exists():
                folder, names, missing = feed.collect(clock)
                result = snapshot(clock, folder, names, missing, score)
                record(root, result)
                print(clock, len(result["events"]), len(missing), flush=True)
            if "--loop" not in sys.argv:
                break
            time.sleep(45)
        except Exception:
            traceback.print_exc()
            if "--loop" not in sys.argv:
                raise
            time.sleep(90)


if __name__ == "__main__":
    run()
