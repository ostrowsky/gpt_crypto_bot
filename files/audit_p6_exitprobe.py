"""Research only. See docs/specs/p6-exitprobe.md."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_p6_c_review as cr
import audit_p6_hold5 as h

s = cr.s
OUT = h.OUT/"probe"
BLOCKS = dict(correction=["dd", "move", "since"], flow=["share"],
              group=["breadth", "peer"], simple=["age", "profit"])
BLOCKS["combined"] = sum(BLOCKS.values(), [])


def fraction(spot, raw, bars, i):
    t = int(raw[i, 0])
    window = raw[i-6:i]
    known = cr.share(spot, t, window[:, 4])
    if not np.isfinite(known):
        return np.nan
    j = np.searchsorted(spot[:, 0], (t-6)*cr.STEP)
    total, buy = spot[j:j+6, 2:].T
    sim = bars[i-6:i]
    flip = (window[:, 4] < window[:, 1]) != (sim[:, 4] < sim[:, 1])
    return np.where(flip, total-buy, buy).sum()/total.sum()


def observed(c, i, x, buy):
    peak = c[i:x].max()
    age = c[i:x][::-1].argmax()
    return [np.log(c[x-1]/peak), np.log(c[x-1]/c[x-3]), np.log1p(age),
            np.log(x-i), np.log(c[x-1]/buy)]


def peer_stats(paths, sid, stamp):
    moves = [np.log(c[stamp-start-1]/c[stamp-start-7])
             for other, (start, c) in paths.items()
             if other != sid and 7 <= stamp-start <= len(c)]
    if not moves:
        return np.nan, np.nan
    return np.mean(np.asarray(moves) > 0), np.mean(moves)


def prepare(seed, blocks, market, spots):
    raw = pd.read_csv(s.OUT/f"{seed}.csv")
    d = raw[raw["mode"] == "solo"].reset_index(drop=True)
    groups = {sid: list(g.itertuples()) for sid, g in d.groupby("sid")}
    paths = {}
    signs = np.random.default_rng(seed).choice([-1, 1], s.END)
    rows = []
    for sid, z in blocks:
        start = int(z[0, 0])
        pool = [r for r in groups.get(sid, ()) if start <= r.t <= z[-1, 0]]
        if not pool:
            continue
        bars = s.shuffle(z, market, signs, seed, sid)
        t, o, high, low, c = bars.T
        levels = {}
        if any(r.early == 1 for r in pool):
            sd = s.b.live.features(t, high, low, c)[0]
            w = np.flatnonzero(np.isfinite(sd))[0]
            for a, k, third in s.b.swings(c[w:], sd[w:])[0]:
                bottom, top = c[w+a], c[w+k]
                for i in range(w+a+1, min(len(c), w+third+2)):
                    if bottom <= o[i] <= bottom*(top/bottom)**(1/3):
                        levels[i] = w+k+1, bottom+.8*(top-bottom)
        for r in pool:
            i, x = r.t-start, r.sale-start
            paths.setdefault(r.t, {})[sid] = start, c
            past = c[i-18:i]
            corr = np.log(past/np.maximum.accumulate(past)).min()
            values = [np.nan]*8
            if x < len(c):
                level = levels[i] if r.early == 1 else (-100, np.inf)
                net, hit = h.grade(o, c, i, x+6, level, False)[:2]
                values = [*observed(c, i, x, o[i]), fraction(spots[sid], z, bars, x),
                          net, hit if np.isfinite(r.early) else np.nan]
            rows.append([r.Index, corr, *values])
    extra = pd.DataFrame(rows, columns="idx corrScore dd move since age profit share later cycle".split())
    assert len(extra) == len(d) and extra.idx.is_unique
    d = d.join(extra.set_index("idx"))
    d[["breadth", "peer"]] = [peer_stats(paths[r.t], r.sid, r.sale) for r in d.itertuples()]
    tmp = OUT/f"{seed}.tmp"
    d.to_csv(tmp, index=False)
    tmp.replace(OUT/f"{seed}.csv")
    print(seed, len(d), d.share.count(), flush=True)


def run(first=0, step=1):
    OUT.mkdir(exist_ok=True, parents=True)
    blocks, market = s.load()
    with np.load(cr.FLOW/"previous.npz") as p, np.load(cr.FLOW/"current.npz") as c:
        spots = {sid: cr.archive(sid, [p, c]) for sid in set(i for i, _ in blocks)}
    for seed in range(first, 21, step):
        prepare(seed, blocks, market, spots)



def predict(d, cols):
    out = np.full(len(d), np.nan)
    x = d[cols].to_numpy(float)
    y = (d.later-d.net).to_numpy()
    valid = np.isfinite(x).all(1) & d.net.notna().to_numpy()
    for year in range(2017, 2024):
        left, right = (int(np.datetime64(str(k), "h").astype(int))//4
                       for k in (year, year+1))
        train = valid & np.isfinite(y) & (d.sale.to_numpy()+6 < left)
        test = valid & d.sale.between(left, right-1).to_numpy()
        groups = d.t[train]
        if not test.any() or groups.nunique() < 20:
            continue
        wt = 1/groups.groupby(groups).transform("size").to_numpy()
        wt /= wt.sum()
        a = x[train]
        mu = wt @ a
        scale = np.sqrt(wt @ ((a-mu)**2))
        scale[scale < 1e-10] = 1.
        z = (a-mu)/scale
        intercept = wt @ y[train]
        beta = np.linalg.solve((z.T*wt) @ z+.1*np.eye(len(cols)),
                               (z.T*wt) @ (y[train]-intercept))
        out[test] = intercept+((x[test]-mu)/scale) @ beta
    return out


def weights(d):
    ranks = d.groupby("t")[["lead", "price"]].rank().sum(axis=1)
    add = d.groupby("t").corrScore.rank(ascending=False)
    for stream, score in zip(h.STREAMS, [ranks*0, ranks, ranks+add]):
        yield stream, score.groupby(d.t).transform(lambda a: s.weights(a.to_numpy()))


def evaluate(seed):
    d = pd.read_csv(OUT/f"{seed}.csv")
    assert len(d) == d.drop_duplicates(["t", "sid"]).shape[0]
    preds = {key: predict(d, cols) for key, cols in BLOCKS.items()}
    frames = []
    for stream, w in weights(d):
        decisions = {}
        denom = w.where(d.net.notna(), 0.).groupby(d.sale).transform("sum")
        for key, p in preds.items():
            hold = (p > 0).astype(float)
            expected = (w*hold).groupby(d.sale).transform("sum")/denom
            decisions[key] = hold, expected.fillna(0).to_numpy()
        for metric, first, last in [("net", d.net, d.later), ("hit", d.hit, d.cycle)]:
            delta = last-first
            v = dict(base=first, day=last, oracle=np.maximum(first, last))
            for key, (hold, expected) in decisions.items():
                v[key] = first+hold*delta
                v[key+"_random"] = first+expected*delta
                v[key+"_hold"] = hold
                v[key+"_active"] = np.isfinite(preds[key]).astype(float)
            valid = delta.notna().groupby(d.t).all()
            table = pd.DataFrame(v).mul(w, axis=0).groupby(d.t).sum().loc[valid]
            table["month"] = pd.to_datetime(table.index*4, unit="h").strftime("%Y%m").astype(int)
            table["stream"], table["metric"], table["seed"] = stream, metric, seed
            frames.append(table.reset_index())
    f = pd.concat(frames, ignore_index=True)
    old = pd.read_csv(h.OUT/f"{seed}.csv")
    for metric in ["hit", "net"]:
        for k, col in [("base", "base"), ("24h", "day")]:
            x = f[f.metric == metric].set_index(["stream", "t"])
            y = old[old.rule == k].set_index(["stream", "t"])
            np.testing.assert_allclose(x[col], y.loc[x.index, metric], atol=1e-10)
    return f


def overlap():
    """Post-hoc: how much discretion does the matched control have?"""
    d = pd.read_csv(OUT/"0.csv")
    p = predict(d, BLOCKS["combined"])
    accepted = (p > 0).astype(float)
    common = d.later.notna().groupby(d.t).transform("all")
    for stream, w in weights(d):
        total = w.where(d.net.notna(), 0.).groupby(d.sale).transform("sum")
        held = (w*accepted).groupby(d.sale).transform("sum")
        varies = (held > 1e-10) & (total-held > 1e-10)
        print(stream, "mixed weight", w[common & varies].sum(), "of", w[common].sum())


def report():
    data = pd.concat([evaluate(i) for i in range(21)], ignore_index=True)
    data.to_csv(OUT/"events.csv", index=False)
    actual = data[data.seed == 0]
    actual.groupby([actual.month//100, "stream", "metric"]).mean().to_csv(OUT/"annual.csv")
    rows, months = [], []
    for (stream, metric), g in data.groupby(["stream", "metric"]):
        x = g[g.seed == 0]
        for key in BLOCKS:
            diff = x[key]-x.base
            y = x.month//100
            months.append(diff.groupby(x.month).sum())
            null = (g[key]-g.base).groupby(g.seed).mean().loc[1:]
            assert len(null) == 20
            rows.append([stream, metric, key, len(x), x.base.mean(), x.day.mean(),
                         x.oracle.mean(), x[key].mean(), x[key+"_random"].mean(),
                         x[key+"_active"].sum(), x[key+"_hold"].sum(),
                         diff[y != diff.groupby(y).sum().idxmax()].mean(),
                         diff.sort_values().iloc[:-5].mean(), (null < diff.mean()-1e-12).sum()])
    cols = "stream metric rule n base day oracle result matched active holds noYear no5 wins"
    table = pd.DataFrame(rows, columns=cols.split())
    table["p"] = cr.q.adjusted(pd.concat(months, axis=1).fillna(0).to_numpy())
    table.to_csv(OUT/"summary.csv", index=False)
    print(table.round(6).to_string(index=False))
    overlap()


if __name__ == "__main__":
    run()
    report()
