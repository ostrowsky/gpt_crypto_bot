"""Offline only. See docs/specs/p6-cmlead.md."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_p6_cdemand as prev
import audit_p6_external as ext

s, x, c, oldflow = prev.s, prev.x, prev.c, prev.oldflow
OUT = prev.OUT/"lead"
STEP = x.cr.STEP


def rates():
    extra = {}
    paths = [p for k in "FR" for p in (ext.OUT/"sources"/k).glob("*")
             if p.suffix in (".zip", ".json")]
    ext.supplement(extra, [], sorted(paths))
    result = {}
    for name in s.a.NAMES:
        arrays = [np.load(p) for p in (ext.OUT/"trimmed").glob("F_"+name+"_*.npy")]
        arrays += extra.get(("F", name), [])
        for p in ext.source.cache_files("F", name):
            if p.exists():
                with np.load(p) as f:
                    arrays.append(np.column_stack([f["t"], f["rate"]]))
        if arrays:
            a = np.unique(np.vstack(arrays), axis=0)
            _, i, n = np.unique(a[:, 0], return_index=True, return_counts=True)
            result[name] = a[i[(n == 1) & (a[i, 0] < s.END*STEP)]]
    return result


def funding(a, t):
    out = np.full(len(t), np.nan)
    if a is not None and len(a):
        idx = np.searchsorted(a[:, 0], t)-1
        good = (idx >= 0) & (t-a[idx, 0] <= 3*STEP)
        out[good] = a[idx[good], 1]
    return out


def delayed(bars, entries, sale):
    t, o, h, low, close = bars.T
    sd = s.b.live.features(t, h, low, close)[0]
    w = np.flatnonzero(np.isfinite(sd))[0]
    legs, bound = s.b.swings(close[w:], sd[w:])
    labels = {}
    for lo, top, third in legs:
        bottom, peak = close[w+lo], close[w+top]
        for i in range(w+lo+1, min(len(o), w+third+2)):
            if bottom <= o[i] <= bottom*(peak/bottom)**(1/3):
                labels[i] = w+top+1, bottom+.8*(peak-bottom), peak
    out = np.full((len(entries), 3, 6), np.nan)
    for r, (i, j) in enumerate(zip(entries, sale)):
        for lag in (1, 2, 3):
            k = i+lag
            if k >= len(o) or j >= len(o) or not np.isfinite(j):
                continue
            j = int(j)
            if j <= k:
                out[r, lag-1] = 0
                continue
            label = labels.get(k)
            net = o[j]/o[k]*s.b.FEE-1
            hit = bool(label and abs(j-label[0]) <= 6 and net > 0 and o[j] >= label[1])
            large = bool(label and label[2]/o[k] >= 1.3)
            out[r, lag-1] = net, bool(label), hit, large, close[k-1] > o[i], o[k]/o[i]-1
            if k > w+1+bound:
                out[r, lag-1, 1:4] = np.nan
    return out


def build():
    OUT.mkdir(exist_ok=True)
    blocks, market = s.load()
    rates_by_name = rates()
    print("funding", len(rates_by_name), flush=True)
    with np.load(x.cr.FLOW/"previous.npz") as a, np.load(x.cr.FLOW/"current.npz") as b:
        feeds = {i: [c.load_feed((a, b), k+"_"+s.a.NAMES[i]) for k in ("U", "O", "S")]
                 for i in set(sid for sid, _ in blocks)}
    for seed in range(21):
        d = pd.read_csv(x.OUT/f"{seed}.csv")
        with np.load(c.OUT/f"{seed}.npz") as data:
            np.testing.assert_equal(data["ids"], d[["t", "sid"]].to_numpy())
            gain, flow = data["gain"], data["flow"]
        groups = d.groupby("sid").indices
        signs = np.random.default_rng(seed).choice([-1, 1], s.END)
        t = d.t.to_numpy()
        delay = np.full((len(t), 3, 6), np.nan)
        z = np.full((len(t), 9), np.nan)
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
            z[j, 1] = c.shares(feeds[sid][2], raw, bars, i-6, True)
            z[j, 2] = c.shares(feeds[sid][0], raw, bars, i-6, False)
            z[j, 3] = oldflow.interest(feeds[sid][1], t[j])
            z[j, 4] = bars[i-1, 4]/bars[i-7, 4]-1
            z[j, 5] = bars[i-7, 4]/bars[i-13, 4]-1
            z[j, 6] = funding(rates_by_name.get(s.a.NAMES[sid]), t[j]*STEP)
            u = feeds[sid][0]
            if len(u):
                a = u[np.minimum(len(u)-1, np.searchsorted(u[:, 0], (t[j]-1)*STEP))]
                z[j, 7] = np.where((a[:, 0] == (t[j]-1)*STEP) & (a[:, 1] > 0),
                                   a[:, 1]/raw[i-1, 4]-1, np.nan)
            z[j, 8] = bars[i-1, 4]
            delay[j] = delayed(bars, i, d.sale.values[j]-int(raw[0, 0]))
        np.savez(OUT/f"input{seed}.npz", z=z, delay=delay, ids=d[["t", "sid"]].values)
        print(seed, np.isfinite(z).sum(0), flush=True)



def select(base, flow, z):
    spot, perp = flow.T
    change, ps, pu, oi, ret, prior, rate, basis, _ = z.T
    ok = np.isfinite(flow).all(1) & np.isfinite(z[:, [0, 3, 4]]).all(1)
    first = c.slot(base, 1)
    votes = np.column_stack([spot > .5, perp > .5, ret > 0, oi > 0])
    count = votes.sum(1)
    lead = (ps > .5) & (pu > .5) & (prior <= 0)
    absorb = (spot < .5) & (ret >= 0)
    heat = (rate > 0) & (basis > 0)
    full = np.isfinite(z).all(1)
    signals = {"M": (count, ok), "matched": (count, full),
               "lead": (count+lead, np.isfinite(ps+pu)),
               "absorb": (count+absorb, ok),
               "funding": (count-(rate > 0), np.isfinite(rate)),
               "basis": (count-(basis > 0), np.isfinite(basis)),
               "heat": (count-heat, np.isfinite(rate+basis)),
               "mix": (count+lead+absorb-heat, full)}
    for k, vote in zip(("noSpot", "noPerp", "noPrice", "noOI"), votes.T):
        signals[k] = count-vote, ok
    result = {"C1": first, "uniform": np.ones(len(base))/len(base)}
    for key, (score, valid) in signals.items():
        use = ok & valid
        a = first.copy()
        if use.sum() >= 2 and first[use].sum():
            a[use] = first[use].sum()*c.slot(c.neutral(base[use])+c.neutral(score[use]), 1)
        result[key] = a
    return result


def grade(seed, decisions):
    d = pd.read_csv(x.OUT/f"{seed}.csv")
    with np.load(c.OUT/f"{seed}.npz") as data, np.load(OUT/f"input{seed}.npz") as inp:
        for a in (data, inp):
            np.testing.assert_equal(a["ids"], d[["t", "sid"]].values)
        gain, flow, z, delay = data["gain"], data["flow"], inp["z"], inp["delay"]
    d["large"] = np.where(np.isfinite(gain), gain >= .3, np.nan)
    y = d[["net", "early", "hit", "large"]].values
    complete = np.isfinite(z).all(1) & np.isfinite(flow).all(1)
    a = decisions[(decisions.seed == seed) & (decisions.metric == "net")].set_index("t")
    features = d[["lead", "price", "corrScore"]].values
    rows = []
    for t, ix in d.groupby("t").indices.items():
        score, weights = c.selectors(*features[ix].T, flow[ix], c.f.MODELS[int(a.at[t, "rotation_id"])])
        base = score["C"]
        pair = np.flatnonzero(complete[ix])
        pair = pair[np.lexsort((d.sid.values[ix][pair], -base[pair]))[:2]]
        for part, local in enumerate((np.arange(len(ix)), pair)):
            if len(local) < 2:
                continue
            j = ix[local]
            w = select(base[local], flow[j], z[j])
            if not part:
                w["F"] = weights["F"]
            prefix = [seed, part, t, int(complete[j].sum())]
            for name, v in zip(w, np.array(list(w.values())) @ y[j]):
                rows.append([*prefix, name, *v, 1., 0.])
            for lag, rule in ((1, "M"), (2, "M"), (3, "M"), (2, "mix")):
                q = delay[j, lag-1]
                eligible = (d.sale.values[j] > t+lag).astype(float)
                for name, keep in (("wait"+str(lag), eligible), ("confirm"+str(lag), q[:, 4])):
                    if rule == "mix":
                        name = "joint" if name.startswith("confirm") else "waitMix"
                    v = (w[rule]*keep) @ q[:, [0, 1, 2, 3, 5]]
                    rows.append([*prefix, name, *v[:4], w[rule] @ keep, v[4]])
    g = pd.DataFrame(rows, columns="seed part t covered rule net early hit large active drift".split())
    old = pd.read_csv(prev.OUT/f"{seed}.csv")
    for k in ("F", "C1", "uniform", "M"):
        name = "mechanism" if k == "M" else k
        np.testing.assert_allclose(g[(g.part == 0) & (g.rule == k)][["net", "early", "hit", "large"]],
                                   old[(old.part == 0) & (old.rule == name)][["net", "early", "hit", "large30"]],
                                   atol=1e-10)
    g.to_csv(OUT/f"{seed}.csv", index=False)
    print(seed, complete.sum(), flush=True)


def replay():
    decisions = pd.read_csv(c.f.OUT/"events.csv")
    for seed in range(21):
        grade(seed, decisions)



def timing(real):
    """Post hoc diagnostic only: initial controls on retrospectively accepted groups."""
    net = real.pivot(index="t", columns="rule", values="net")
    for k, wait in (("confirm1", "wait1"), ("confirm2", "wait2"),
                    ("confirm3", "wait3"), ("joint", "waitMix")):
        a = real[real.rule == k].set_index("t").active
        refs = net[["F", "C1", "M", "uniform"]].mul(a, axis=0)
        sample = refs.join(net[[k, wait]]).dropna()
        mass = a.loc[sample.index].sum()
        print("accepted", k, mass, (100*sample.sum()/mass).drop(wait).round(3).to_dict())
        # Exclude slots already closed before the delayed open.
        total = real[(real.rule == wait) & real.net.notna()].active.sum()
        print("skipped after delay", k, round(100*(sample[wait]-sample[k]).sum()/(total-mass), 3))


def delayed_diagnostic(data):
    """Equal accepted mass per month, retrospective control, not a tradable selector."""
    keys = ["seed", "month", "t"]
    a = data[data.part == 0].set_index(keys+["rule"])
    contrasts = []
    for k, wait in (("confirm1", "wait1"), ("confirm2", "wait2"),
                    ("confirm3", "wait3"), ("joint", "waitMix")):
        totals = []
        for rule in (k, wait):
            g = a.xs(rule, level="rule").dropna(subset=["net"])
            totals.append(g.groupby(level=[0, 1])[["net", "active"]].sum())
        taken, all_slots = totals
        diff = taken.net-all_slots.net*taken.active/all_slots.active.replace(0, np.nan)
        diff = diff.fillna(0)
        lift = 100*diff.groupby(level=0).sum()/taken.active.groupby(level=0).sum()
        contrasts.append(diff.loc[0])
        print("monthly delayed", k, round(lift[0], 3), int((lift.iloc[1:] < lift[0]).sum()))
    print("secondary maxT", x.cr.q.adjusted(pd.concat(contrasts, axis=1).fillna(0).values))


def report():
    data = pd.concat([pd.read_csv(OUT/f"{i}.csv") for i in range(21)], ignore_index=True)
    data["month"] = pd.to_datetime(data.t*4, unit="h").dt.strftime("%Y%m").astype(int)
    delayed_diagnostic(data)
    totals, rows = [], []
    for part in (0, 1):
        sub = data[data.part == part]
        real = sub[sub.seed == 0]
        print("part", part, "covered", real[real.rule == "M"].covered.sum())
        summary = []
        for name, g in real.groupby("rule"):
            out = [name, len(g), g.net.count(), g.hit.count()]
            for key in ("net", "early", "hit", "large", "drift"):
                valid = g[g[key].notna()]
                out.extend([100*valid[key].mean(), 100*valid[key].sum()/valid.active.sum()])
            out.append(g.loc[g.net.notna(), "active"].sum())
            summary.append(out)
        table = pd.DataFrame(summary, columns="rule groups n h net trade early acceptedEarly hit acceptedHit large acceptedLarge drift pre active".split())
        print(table.round(3).to_string(index=False))
        table.to_csv(OUT/f"table{part}.csv", index=False)
        if not part:
            timing(real)
            market = pd.read_csv(c.audit.OUT/"market.csv").set_index("t").market
            print("market same hour", market.reindex(real[real.rule == "M"].t).mean()*100)
            print((real.groupby([real.month//100, "rule"]).net.mean().unstack()*100).round(2).to_string())
        for metric in ("net", "hit"):
            g = sub.pivot(index=["seed", "month", "t"], columns="rule", values=metric)
            if metric == "net":
                print("null", (100*g.loc[1:].groupby(level=0).mean()).mean().round(3).to_dict())
            for k in g.columns.difference(["M", "C1", "uniform", "F"]):
                refs = ["M", "C1", "uniform"] + ([] if part else ["F"])
                if k.startswith("confirm"):
                    refs.append("wait"+k[-1])
                if k == "joint":
                    refs += ["mix", "waitMix"]
                if k == "mix":
                    refs.append("matched")
                for ref in refs:
                    total, stats = prev.contrast((g[k]-g[ref]).dropna()*100)
                    totals.append(total)
                    rows.append([part, metric, k, ref, *stats])
    r = pd.DataFrame(rows, columns="part metric rule ref lift lo hi prob omitYear omit5 null wins".split())
    r["p"] = x.cr.q.adjusted(pd.concat(totals, axis=1).fillna(0).to_numpy())
    r.to_csv(OUT/"contrast.csv", index=False)
    print("minimum adjusted", r.p.min())
    print(r[(r.part == 0) & (r.ref == "M")].round(3).to_string(index=False))


if __name__ == "__main__":
    build()
    replay()
    report()
