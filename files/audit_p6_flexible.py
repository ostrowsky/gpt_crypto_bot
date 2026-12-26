"""Uncapped information study only. See docs/specs/p6-flexible.md."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
import audit_p6_pre24 as a

OUT = a.ROOT/"flexible"
PARAM = dict(iterations=80, depth=4, learning_rate=.06, random_seed=75,
             thread_count=2, verbose=False, allow_writing_files=False)


def order(d):
    d = d.sort_values(["entry","sym"]).copy()
    d["day"] = d.entry.astype(int)//24
    d["year"] = pd.to_datetime(d.day,unit="D").dt.year
    d["number"] = d.groupby("day").cumcount()+1
    d["simultaneous"] = d.groupby("entry").entry.transform("size")
    d["prior"] = d.groupby("entry").number.transform("min")-1
    sizes = d.groupby("entry").size()
    d["trailing"] = sum((d.entry-lag).map(sizes).fillna(0) for lag in range(0,24,4))
    return d


def sample(seed):
    parts = []
    for sid in range(len(a.NAMES)):
        with np.load(a.ROOT/f"{sid}.npz") as data:
            r = data["s"+str(seed)]
            parts.append(r[r[:,7]==1])
    v = np.vstack(parts)
    d = pd.DataFrame(v[:,:len(a.COL)],columns=a.COL)
    assert d.entry.max()<a.END and d.exit.max()<a.END
    d["sym"] = a.NAMES[d.sid.to_numpy(int)]
    d["known"] = d.known.astype(bool)
    d["hit"] = d.hit.astype(bool)
    x = v[:,len(a.COL):]
    assert np.isin(x[:,18],[0,1]).all()
    d["original"] = x[:,18]==0
    d["active"] = x[:,19]>0
    d = order(d)
    x = np.column_stack((x[d.index],d.simultaneous,d.prior))
    d = d.reset_index(drop=True)
    d["prob"] = np.nan
    d["value"] = np.nan
    for y in range(2019,2024):
        train = a.n.m.prior.train_mask(d,y).to_numpy()
        test = (d.year==y).to_numpy()
        if d.hit[train].nunique()!=2 or not test.any():
            continue
        classifier = CatBoostClassifier(**PARAM).fit(x[train],d.hit[train].astype(int))
        reg = CatBoostRegressor(**PARAM).fit(x[train],d.net[train])
        d.loc[test,"prob"] = classifier.predict_proba(x[test])[:,1]
        d.loc[test,"value"] = reg.predict(x[test])
    return d


def streams(d,learned):
    first = d.number<=2
    extra = ~first
    yield "two",d[first]
    yield "all",d
    yield "extra",d[extra]
    yield "simultaneous",d[extra & (d.prior<2)]
    yield "later",d[extra & (d.prior>=2)]
    yield "original",d[d.original]
    yield "reactivated",d[~d.original]
    yield "fresh",d[~d.active]
    for key in ("simultaneous","trailing"):
        burst = d[key]>=10
        yield key+"10",d[burst]
        yield key+"Plus",d[first | burst]
    if learned:
        pass_gate = (d.prob>=.03) & (d.value>0)
        yield "quality",d[pass_gate]
        yield "extend",d[first | pass_gate]
        yield "added",d[extra & pass_gate]


def unique(g):
    return set(zip(g.sym,g.leg))


def expected(d,s):
    # Exact expected number of unique legs under same-hour sampling.
    counts = d.groupby("entry").size()
    take = s.groupby("entry").size()
    misses = {}
    for (sym,leg,t),h in d[d.hit].groupby(["sym","leg","entry"]).size().items():
        n = counts[t]
        j = np.arange(h)
        miss = np.prod(np.maximum(n-take.get(t,0)-j,0)/(n-j))
        misses[sym,leg] = misses.get((sym,leg),1.)*miss
    return sum(1-x for x in misses.values())


def measure(d,s):
    k = s[s.known]
    early = k[k.leg>=0]
    hits = unique(s[s.hit])
    base = unique(d[(d.number<=2)&d.hit])
    dates = s.groupby("day").size()
    best = s.groupby("year").net.sum().idxmax() if len(s) else None
    density = 1000*len(hits)/len(s) if len(s) else np.nan
    return [len(s),len(dates),int((dates>2).sum()),dates.max(),len(k),len(early),
            len(early)/len(k) if len(k) else np.nan,len(unique(early)),len(hits),
            len(hits-base),len(base-hits),density,expected(d,s),s.net.count(),
            100*s.net.mean(),100*s.net.median(),best,100*s[s.year!=best].net.mean(),
            100*s.groupby("day").net.mean().mean(),s.entry.nunique(),
            s.groupby("day").entry.nunique().max()]


def main():
    OUT.mkdir(exist_ok=True)
    rows = []
    for seed in range(6):
        d = sample(seed)
        if not seed:
            assert (d.number<=2).sum()==1704 and len(unique(d[(d.number<=2)&d.hit]))==51
            d.to_csv(OUT/"decisions.csv",index=False)
        for first in (2017,2019):
            g = d[d.year>=first]
            for name,s in streams(g,first==2019):
                rows.append([seed,first,name,*measure(g,s)])
        print(seed,len(d),flush=True)
    cols = "seed start rule alerts days busy peak known early precision legs cycles gained lost density random closed mean median best omit daily packets maxPackets"
    table = pd.DataFrame(rows,columns=cols.split())
    for col in ("mean","density"):
        table[col+"Wins"] = table.groupby(["start","rule"])[col].transform(lambda x:(x.iloc[1:]<x.iloc[0]).sum())
    table.to_csv(OUT/"results.csv",index=False)
    real = table[table.seed==0].copy()
    ref = real[real.rule=="two"].set_index("start")
    real["pass"] = ((real.cycles>real.start.map(ref.cycles)) &
                    (real.density>=real.start.map(ref.density)) &
                    (real.precision>=real.start.map(ref.precision)) &
                    (real["mean"]>0) & (real.omit>0) &
                    (real.meanWins>=4) & (real.densityWins>=4))
    real.to_csv(OUT/"summary.csv",index=False)
    print(real.round(3).to_string(index=False))


if __name__=="__main__":
    main()
