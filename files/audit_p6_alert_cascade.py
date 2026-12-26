"""Offline alert filtering. See docs/specs/p6-alert-cascade.md."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from audit_p6_hour_bridge import ROOT, swings, live

OUT = ROOT / "cascade"
YEARS = range(2019, 2027)


def jan(y):
    return int(np.datetime64(str(y)+"-01-01", "h").astype(int))


def features(z, i):
    c, v = z[:, 4], z[:, 5]
    p = c[i-1]
    columns = [np.log(p/c[i-n-1]) for n in (1, 4, 12, 24, 72, 168)]
    for n in (12, 72, 336):
        w = i[:, None]-np.arange(1, n+1)
        x = c[w]
        lo, hi = x.min(1), x.max(1)
        columns.extend([np.log(hi/lo), (p-lo)/np.maximum(hi-lo, p*1e-12),
                        np.std(np.diff(np.log(x), axis=1), axis=1),
                        np.log1p(v[i-1]/np.maximum(v[w].mean(1), 1e-12))])
    return np.column_stack(columns)


def ready(z, i):
    t, o, h, l, c, v = z.T
    sd = live.features(t[::4]/4, h.reshape(-1,4).max(1), l.reshape(-1,4).min(1), c[3::4])[0]
    warm = np.flatnonzero(np.isfinite(sd))[0]
    year = np.full(len(i), 9999)
    for y in YEARS:
        cut = jan(y)
        if cut > t[-1]:
            year[i < len(t)] = np.minimum(year, y)
            break
        if cut <= t[0]+4*(warm+1):
            continue
        n = int(cut-t[0])//4
        _, bound = swings(c[3::4][warm:n], sd[warm:n])
        year[i < 4*(warm+1+bound)] = np.minimum(year[i < 4*(warm+1+bound)], y)
    return year


def build():
    data = pd.read_csv(ROOT/"signals.csv")
    idx = ["sym", "entry"]
    d = data[data.rule=="ABCDE"].copy().reset_index(drop=True)
    for name in ("P6A", "P6", "A"):
        d[name] = pd.MultiIndex.from_frame(d[idx]).isin(pd.MultiIndex.from_frame(data.loc[data.rule==name,idx]))
    assert d.P6A.sum() == (data.rule=="P6A").sum() == 43872
    assert d.shape[0] == 284988 and d.sym.nunique() == 659
    x = np.full((len(d), 18), np.nan)
    valid = np.zeros(len(d), int)
    for sym, g in d.groupby("sym"):
        z = np.load(ROOT/(sym+".npy"))
        for block in np.split(z, np.flatnonzero(np.diff(z[:, 0]) != 1)+1):
            block = block[int(-block[0,0])%4:]
            block = block[:len(block)//4*4]
            if len(block) < 1468:
                continue
            r = g[g.entry.between(block[0,0], block[-1,0])]
            if r.empty:
                continue
            i = r.entry.to_numpy()-int(block[0,0])
            assert i.min() > 336
            x[r.index] = features(block, i)
            valid[r.index] = ready(block, i)
    assert np.isfinite(x).all() and valid.min() > 0
    d["ready"] = valid
    d["month"] = pd.to_datetime(d.entry, unit="h").dt.strftime("%Y-%m")
    d["year"] = d.month.str[:4].astype(int)
    return d, np.column_stack((x, d.P6A, d.P6 & d.P6A, d.A, d.entry%24))


def train_mask(d, y):
    return d.known & (d.ready <= y) & (d.exit < jan(y)) & (d.entry < jan(y))


def decisions(d, x):
    d["score"] = np.nan
    for y in YEARS:
        train = train_mask(d, y)
        test = d.year==y
        model = CatBoostClassifier(iterations=100, depth=5, learning_rate=.08,
                                   random_seed=75, verbose=False, thread_count=3,
                                   allow_writing_files=False)
        model.fit(x[train], (d.leg[train]>=0).astype(int))
        d.loc[test,"score"] = model.predict_proba(x[test])[:,1]
        for name in ("ABCDE","P6A"):
            ref = train & (d.P6A if name=="P6A" else True)
            threshold = np.quantile(model.predict_proba(x[ref])[:,1], .3)
            d.loc[test,"cut"+name] = threshold
        print(y, train.sum(), test.sum(), flush=True)


def unique(d):
    return len(d.drop_duplicates(["sym","leg"]))


def random_legs(d, flag, protect=False):
    # Probability of missing each leg under sampling without replacement.
    miss = {}
    if protect:
        fixed = d[flag & d.P6A]
        miss = dict.fromkeys(zip(fixed.sym, fixed.leg), 0.)
        d = d[~d.P6A]
    for _, g in d.groupby("month"):
        n, k = len(g), int(g.keep.sum())
        for key, count in g[flag.loc[g.index]].groupby(["sym","leg"]).size().items():
            q = np.arange(count)
            miss[key] = miss.get(key, 1.)*np.prod(np.maximum(n-k-q,0)/(n-q))
    return sum(1-p for p in miss.values())


def report(d):
    results = []
    for name in ("ABCDE", "P6A", "protect"):
        for lo, hi in [(2019,2026),(2019,2023),(2024,2025),(2026,2026)]:
            g = d[d.year.between(lo, hi) & (d.P6A if name=="P6A" else True)].copy()
            g["keep"] = (g.P6A | (g.score >= g.cutABCDE) if name == "protect"
                         else g.score >= g["cut"+name])
            early = g.known & (g.leg >= 0)
            rand = random_legs(g, early, name=="protect")
            rc = random_legs(g, g.hit, name=="protect")
            for tag, s in [("raw",g), ("filtered",g[g.keep])]:
                k = s[s.known]
                a = k[k.leg>=0]
                results.append([name,lo,hi,tag,len(s),len(k),len(k)-len(a),len(a),
                                unique(a),unique(k[k.hit]),s.net.count(),100*s.net.mean(),rand,rc])
    table = pd.DataFrame(results, columns="feed start end mode alerts known false early legs cycles closed mean randomLegs randomCycles".split())
    table.to_csv(OUT/"summary.csv",index=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    d, x = build()
    decisions(d, x)
    d.to_csv(OUT/"scores.csv",index=False)
    report(d)
