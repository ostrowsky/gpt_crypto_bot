"""Offline only. See docs/specs/p6-cdemand.md."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_p6_cflow as oldflow

c, s, x, R = oldflow.c, oldflow.s, oldflow.x, oldflow.R
OUT = oldflow.OUT/"isolated"
METRICS = c.METRICS+["large100", "full100"]
ARMS = ["change", "steady", "spike", "mechanism", "closing", "opening", "route", "joint"]


def persistence(feed, raw, bars, entries):
    out = np.full((len(entries), 2), np.nan)
    if not len(feed):
        return out
    i = entries[:, None]-np.arange(6, 0, -1)
    stamp = raw[i, 0]*x.cr.STEP
    a = feed[np.minimum(np.searchsorted(feed[:, 0], stamp), len(feed)-1)]
    t, p, q, b = a.transpose(2, 0, 1)
    good = ((stamp == t) & (p > 0) & (q > 0) & (b >= 0) & (b <= q) & np.isfinite(a).all(2)).all(1)
    flip = (raw[i, 4] < raw[i, 1]) != (bars[i, 4] < bars[i, 1])
    share = np.where(flip, q-b, b)[good]/q[good]
    spike = np.maximum(0, share[:, -1]-np.median(share[:, :-1], axis=1))
    out[good] = np.column_stack([np.median(share, axis=1)-spike, spike])
    return out


def choose(base, flow, z, ok):
    first = c.slot(base, 1)
    w = {"C1": first, "uniform": np.ones(len(base))/len(base)}
    if ok.sum() < 2:
        return dict(w, **dict.fromkeys(ARMS+["availability"], first))
    change, steady, spike, oi, price = z[ok].T
    spot, perp = flow[ok].T
    votes = np.column_stack([spot > .5, perp > .5, price > 0, oi > 0])
    buying = votes[:, :3].all(1)
    signals = [R(v) for v in (change, steady, spike, votes.sum(1),
                              buying & (oi < 0), buying & (oi > 0))]
    rank = R(base[ok])
    for name, signal in zip(ARMS[:6], signals):
        a = first.copy()
        a[ok] = first[ok].sum()*c.slot(rank+signal, 1)
        w[name] = a
    joint = (signals[0]+signals[1]+signals[3])/3
    for name, signal in zip(("availability", "route", "joint"), (0, signals[0], joint)):
        a = np.zeros(len(base))
        a[ok] = c.slot(rank+signal, 1)
        w[name] = a
    return w


def build():
    OUT.mkdir(exist_ok=True)
    blocks, market = s.load()
    decisions = pd.read_csv(c.f.OUT/"events.csv")
    with np.load(x.cr.FLOW/"previous.npz") as a, np.load(x.cr.FLOW/"current.npz") as b:
        feeds = {i: [c.load_feed((a, b), k+"_"+s.a.NAMES[i]) for k in ("U", "O")]
                 for i in set(sid for sid, _ in blocks)}
    for seed in range(21):
        d = pd.read_csv(x.OUT/f"{seed}.csv")
        with np.load(c.OUT/f"{seed}.npz") as data:
            np.testing.assert_equal(data["ids"], d[["t", "sid"]].to_numpy())
            gain, flow = data["gain"], data["flow"]
        groups = d.groupby("sid").indices
        signs = np.random.default_rng(seed).choice([-1, 1], s.END)
        t = d.t.to_numpy()
        z = np.full((len(t), 5), np.nan)
        for sid, raw in blocks:
            if sid not in groups:
                continue
            j = groups[sid]
            j = j[(t[j] >= raw[0, 0]) & (t[j] <= raw[-1, 0])]
            if not len(j):
                continue
            i = t[j]-int(raw[0, 0])
            assert i.min() >= 18
            bars = s.shuffle(raw, market, signs, seed, sid)
            z[j, 0] = oldflow.dynamics(feeds[sid][0], raw, bars, i)[:, 2]
            z[j, 1:3] = persistence(feeds[sid][0], raw, bars, i)
            z[j, 3] = oldflow.interest(feeds[sid][1], t[j])
            z[j, 4] = bars[i-1, 4]/bars[i-7, 4]-1
        covered = np.isfinite(z).all(1) & np.isfinite(flow).all(1)
        a = decisions[(decisions.seed == seed) & (decisions.metric == "net")].set_index("t")
        for n in (30, 60, 100):
            d[f"large{n}"] = np.where(np.isfinite(gain), gain >= n/100, np.nan)
            d[f"full{n}"] = d[f"large{n}"]*d.hit
        y = d[METRICS].to_numpy()
        features = d[["lead", "price", "corrScore"]].to_numpy()
        rows = []
        for stamp, ix in d.groupby("t").indices.items():
            model = c.f.MODELS[int(a.at[stamp, "rotation_id"])]
            score, weights = c.selectors(*features[ix].T, flow[ix], model)
            base = score["C"]
            ok = covered[ix]
            pair = np.flatnonzero(ok)
            pair = pair[np.lexsort((d.sid.values[ix][pair], -base[pair]))[:2]]
            for part, local in enumerate((np.arange(len(ix)), pair)):
                if len(local) < 2:
                    continue
                j = ix[local]
                w = choose(base[local], flow[j], z[j], covered[j])
                if not part:
                    w.update({k: weights[k] for k in ("F", "C", "C2")})
                for k, v in zip(w, np.array(list(w.values())) @ y[j]):
                    rows.append([seed, stamp, a.at[stamp, "state"], part, k, len(j), int(covered[j].sum()), *v])
        g = pd.DataFrame(rows, columns=["seed", "t", "state", "part", "rule", "n", "coverage", *METRICS])
        old = pd.read_csv(c.OUT/f"grade{seed}.csv")
        for k in ("F", "C", "C1", "C2", "uniform"):
            np.testing.assert_allclose(g[(g.part == 0) & (g.rule == k)][c.METRICS],
                                       old[~old.subset & (old.rule == k)][c.METRICS], atol=1e-10)
        g.to_csv(OUT/f"{seed}.csv", index=False)
        print(seed, len(t), np.isfinite(z).sum(0), covered.sum(), flush=True)



def contrast(v):
    d = v.loc[0]
    months = d.groupby(level=0).agg(["sum", "count"])
    draws = np.random.default_rng(129).multinomial(len(months), np.ones(len(months))/len(months), 20000)
    boot = (draws @ months["sum"].values)/(draws @ months["count"].values)
    year = d.index.get_level_values(0)//100
    omit = d[year != d.groupby(year).sum().idxmax()].mean()
    null = v.loc[1:].groupby(level=0).mean()
    assert len(null) == 20
    return months["sum"], [d.mean(), *np.quantile(boot, [.1, .9]), (boot > 0).mean(),
                           omit, d.sort_values().iloc[:-5].mean(), null.mean(), (null < d.mean()-1e-10).sum()]


def report():
    data = pd.concat([pd.read_csv(OUT/f"{i}.csv") for i in range(21)], ignore_index=True)
    data["month"] = pd.to_datetime(data.t*4, unit="h").dt.strftime("%Y%m").astype(int)
    rows, totals = [], []
    for part in (0, 1):
        sub = data[data.part == part]
        real = sub[sub.seed == 0]
        print(real[real.rule == "C1"].agg({"n": "sum", "coverage": "sum", "t": "size",
                                           "net": "count", "hit": "count", "early": "count"}))
        print((real.groupby("rule")[METRICS].mean()*100).round(3).to_string())
        if part == 0:
            market = pd.read_csv(c.audit.OUT/"market.csv").set_index("t").market
            a = real.pivot(index="t", columns="rule", values="net")
            print("vs market", (a.sub(market, axis=0).mean()*100).round(3))
            print((real.groupby([real.month//100, "rule"]).net.mean().unstack()*100).round(2).to_string())
        for metric in ("net", "hit"):
            g = sub.pivot(index=["seed", "month", "t"], columns="rule", values=metric)
            if metric == "net":
                print("null", (100*g.loc[1:].groupby(level=0).mean()).agg(["min", "mean", "max"]).round(3).to_string())
            for k in ARMS:
                refs = ["C1", "uniform"]
                if not part:
                    refs += ["F"]
                    if k in ("joint", "route"):
                        refs += ["availability"]
                for ref in refs:
                    total, stats = contrast((g[k]-g[ref]).dropna()*100)
                    totals.append(total)
                    rows.append([part, metric, k, ref, *stats])
    r = pd.DataFrame(rows, columns="part metric rule ref lift lo hi prob omitYear omit5 null wins".split())
    r["p"] = x.cr.q.adjusted(pd.concat(totals, axis=1).fillna(0).to_numpy())
    r.to_csv(OUT/"contrast.csv", index=False)
    print("minimum adjusted", r.p.min())
    print(r[r.ref.isin(["C1", "availability"])].round(3).to_string(index=False))


if __name__ == "__main__":
    build()
    report()
