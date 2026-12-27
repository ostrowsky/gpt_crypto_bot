"""Offline attribution. See docs/specs/p6-c-review.md."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_p6_quality as q

s = q.s
OUT = q.OUT / "attribution"
STEP = 14400000
FLOW = Path(__file__).resolve().parents[1]/".runtime/p6_flow_20261220"
FIELDS = "net early hit large small soon late price pull resume week relative".split()


def share(spot, t, closes):
    stamps = np.arange(t-6, t)*STEP
    j = np.searchsorted(spot[:, 0], stamps[0])
    a = spot[j:j+6]
    if not np.array_equal(a[:, 0], stamps):
        return np.nan
    _, px, total, buy = a.T
    if not (np.allclose(px, closes, rtol=1e-5, atol=1e-12) and np.isfinite(a).all()
            and (total > 0).all() and (buy >= 0).all() and (buy <= total).all()):
        return np.nan
    return buy.sum()/total.sum()


def archive(sid, files):
    key = "S_"+s.a.NAMES[sid]
    parts = []
    for f in files:
        if key in f:
            a = f[key]
            parts.append(a[a[:, 0] < STEP*s.END])
    if not parts:
        return np.empty((0, 4))
    a = np.unique(np.vstack(parts), axis=0)
    # Conflicting duplicate timestamps invalidate the bar.
    _, idx, n = np.unique(a[:, 0], return_index=True, return_counts=True)
    return a[idx[n == 1]]


def continuation(c, buy):
    if len(c) != 42:
        return np.nan, np.nan
    high = buy
    for k, close in enumerate(c):
        if high > buy and close < c[k-1]:
            return 1., float(np.any(c[k+1:] > high))
        high = max(high, close)
    return 0., 0.


def classify(early, hit, sale, peak, gain):
    if not np.isfinite(hit):
        return [np.nan]*5
    failed = early and not hit
    return [int(early and gain >= .30), int(early and gain < .30),
            int(failed and sale < peak-6), int(failed and sale > peak+6),
            int(failed and abs(sale-peak) <= 6)]


def collect(seed, blocks, market, spots):
    raw = pd.read_csv(s.OUT/f"{seed}.csv")
    d = raw[raw["mode"] == "solo"].copy()
    signs = np.random.default_rng(seed).choice([-1, 1], s.END)
    rows = []
    by_id = {k: g for k, g in d.groupby("sid")}
    for sid, z in blocks:
        if sid not in by_id:
            continue
        start = int(z[0, 0])
        g = by_id[sid]
        g = g[(g.t >= start) & (g.t < start+len(z))]
        if g.empty:
            continue
        bars = s.shuffle(z, market, signs, seed, sid)
        t, o, h, l, c = bars.T
        peaks = {}
        if g.early.eq(1).any():
            sd = s.b.live.features(t, h, l, c)[0]
            w = np.flatnonzero(np.isfinite(sd))[0]
            for low, peak, third in s.b.swings(c[w:], sd[w:])[0]:
                for i in range(w+low+1, min(len(c), w+third+2)):
                    if c[w+low] <= o[i] <= c[w+low]*(c[w+peak]/c[w+low])**(1/3):
                        peaks[i] = w+peak
        for r in g.itertuples():
            i = r.t-start
            past = c[i-18:i]
            correction = np.log(past/np.maximum.accumulate(past)).min()
            flow = share(spots[sid], r.t, past[-6:]) if seed == 0 else np.nan
            peak = peaks[i] if r.early == 1 else i
            split = classify(r.early, r.hit, r.sale-start, peak+1, c[peak]/o[i]-1)
            week = o[i+42]/o[i]*s.b.FEE-1 if i+42 < len(o) else np.nan
            rows.append([r.Index, correction, flow, *split, *continuation(c[i:i+42], o[i]), week])
    extra = pd.DataFrame(rows, columns=["idx", "correction", "flow"]+FIELDS[3:-1]).set_index("idx")
    assert set(extra.index) == set(d.index) and extra.index.is_unique
    # price already denotes onset in the parent table.
    d = d.rename(columns={"price": "onset"}).join(extra)
    d["relative"] = d.week-d.groupby("t").week.transform("mean")
    return d


def events(d):
    rows = []
    for t, g in d.groupby("t"):
        base = (g.lead.rank()+g.onset.rank()).to_numpy()
        score = base+g.correction.rank(ascending=False).to_numpy()
        joint, corr = s.weights(base), s.weights(score)
        choices = dict(joint=joint, C=corr, random=np.ones(len(g))/len(g),
                       added=np.maximum(corr-joint, 0), removed=np.maximum(joint-corr, 0))
        if g.flow.notna().all():
            choices["flow"] = s.weights(score+g.flow.rank(ascending=False).to_numpy())
        data = g[FIELDS].to_numpy()
        for name, wt in choices.items():
            rows.append([t, name, wt.sum(), *(wt @ data)])
    f = pd.DataFrame(rows, columns=["t", "rule", "mass"]+FIELDS)
    f["month"] = pd.to_datetime(f.t*4, unit="h").dt.strftime("%Y%m").astype(int)
    return f


def run():
    OUT.mkdir(exist_ok=True)
    blocks, market = s.load()
    with np.load(FLOW/"previous.npz") as p, np.load(FLOW/"current.npz") as c:
        spots = {int(i): archive(i, [p, c]) for i in set(sid for sid, _ in blocks)}
    for seed in range(21):
        d = collect(seed, blocks, market, spots)
        f = events(d)
        prior = pd.read_csv(q.OUT/f"{seed}.csv")
        for name in ["C", "joint"]:
            cols = FIELDS[:3]
            np.testing.assert_allclose(f[f.rule == name][cols], prior[prior.rule == name][cols],
                                       atol=1e-10)
        f.to_csv(OUT/f"{seed}.csv", index=False)
        print(seed, len(d), d.flow.count(), (f.rule == "flow").sum(), flush=True)



def report():
    batches = []
    for seed in range(21):
        f = pd.read_csv(OUT/f"{seed}.csv")
        assert not f.duplicated(["t", "rule"]).any()
        assert set(f[f.rule == "C"].t) == set(pd.read_csv(q.OUT/f"{seed}.csv").t)
        batches.append(f)
    actual = batches[0]
    metrics = ["mass"]+FIELDS
    print(actual.groupby("rule")[metrics].mean().round(5).T.to_string())
    print(actual.groupby("rule")[metrics].count().T.to_string())
    for key in ["added", "removed", "joint", "C"]:
        a = actual[(actual.rule == key) & actual.hit.notna()]
        print(key, a[metrics[:10]].sum().round(4).to_dict())
        np.testing.assert_allclose(a.early, a.hit+a.soon+a.late+a.price)
        np.testing.assert_allclose(a.early, a.large+a.small)
    delta = pd.DataFrame([g[g.rule == "C"][FIELDS].mean()-g[g.rule == "joint"][FIELDS].mean()
                          for g in batches])
    print("C minus joint, counts below real")
    print((delta.iloc[1:] < delta.iloc[0]-1e-12).sum())
    matched = actual[actual.t.isin(actual[actual.rule == "flow"].t)]
    if matched.empty:
        print("No complete flow events")
        return
    print(matched.groupby("rule")[FIELDS[:3]].agg(["mean", "count"]))
    diff = []
    for key in ["net", "hit"]:
        x = matched.pivot(index=["month", "t"], columns="rule", values=key)
        d = (x.flow-x.C).dropna()
        if d.empty:
            print("Unknown", key)
            continue
        diff.append(d.groupby(level="month").sum())
        y = d.index.get_level_values("month")//100
        print(key, d.mean(), d[y != d.groupby(y).sum().idxmax()].mean(),
              d.sort_values().iloc[:-5].mean())
    if len(diff) == 2:
        print("maxT", q.adjusted(pd.concat(diff, axis=1).fillna(0).to_numpy()))





def breakdown():
    """Post-hoc descriptive split only. No rank changes."""
    blocks, market = s.load()
    empty = {sid: np.empty((0, 4)) for sid, _ in blocks}
    d = collect(0, blocks, market, empty)
    parts = []
    for t, g in d.groupby("t"):
        if g.hit.isna().any():
            continue
        base = (g.lead.rank()+g.onset.rank()).to_numpy()
        a = s.weights(base)
        c = s.weights(base+g.correction.rank(ascending=False).to_numpy())
        for rule, w in [("joint", a), ("C", c), ("added", np.maximum(c-a, 0)),
                        ("removed", np.maximum(a-c, 0))]:
            for size in ["small", "large"]:
                mask = w*g[size].to_numpy()
                split = mask @ g[["hit", "soon", "late", "price"]].to_numpy()
                np.testing.assert_allclose(split.sum(), mask.sum())
                parts.append([rule, size, t, mask.sum(), *split])
    f = pd.DataFrame(parts, columns="rule size t early hit soon late price".split())
    print(f.groupby(["rule", "size"])[["early", "hit", "soon", "late", "price"]].sum())


if __name__ == "__main__":
    run()
    report()
