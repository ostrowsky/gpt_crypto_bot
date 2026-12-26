"""Uncapped offline cascade comparison; see p6-five-filters.md."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import audit_p6_alert_cascade as prior
import audit_p6_hour_bridge as bridge

OUT = prior.OUT / "five"


def confirm(z, i, expiry):
    wait = np.zeros(len(i), int)
    for lag in (1, 2, 4):
        j = np.minimum(i+lag, len(z)-1)
        ok = (i+lag < len(z)) & (i+lag < expiry) & (wait == 0)
        wait[ok & (z[j-1,4] > z[i,1]) & (z[j-1,4] > z[j-2,4])] = lag
    return wait


def enrich(z, r):
    t, o, h, low, c, v = z.T
    i = r.entry.to_numpy()-int(t[0])
    end = r.exit.fillna(t[0]+len(z)).to_numpy(int)-int(t[0])
    p = r.P6A.to_numpy()
    running = np.zeros(len(z)+1)
    np.add.at(running, i[p]+1, 1)
    np.add.at(running, end[p], -1)
    active = running.cumsum()[i]
    prev = np.sort(i[p])
    age = i-np.r_[-10000,prev][np.searchsorted(prev,i)]
    high = bridge.rolling(h,24,"max")
    breakout = c[i-1] > high[i-2]
    group = np.where(p, np.where(r.P6,0,1), np.where(breakout,2,3))
    x = np.column_stack((prior.features(z,i), group, active, np.minimum(age,168),
                         t[i]%24, np.log(c[i-1]/high[i-2]), c[i-1]/o[i-1]-1,
                         np.log(c[i-1]/c[i-5]), np.log(c[i-1]/c[i-49])))
    threshold = np.where(breakout, high[i-2], o[i])
    future = c[np.minimum(i[:,None]+np.arange(4),len(z)-1)]
    survives = np.where(i+4<=len(z), (future.min(1)>=threshold).astype(int), -1)
    wait = confirm(z,i,end)
    j = i+wait
    net = o[np.minimum(end,len(z)-1)]/o[j]*bridge.FEE-1
    net[end>=len(z)] = np.nan
    sd = bridge.live.features(t[::4]/4,h.reshape(-1,4).max(1),low.reshape(-1,4).min(1),c[3::4])[0]
    warm = np.flatnonzero(np.isfinite(sd))[0]
    legs, bound = bridge.swings(c[3::4][warm:],sd[warm:])
    keys = np.full(len(z),-1)
    peaks = np.zeros(len(z))
    floors = np.zeros(len(z))
    for b,k,a in legs:
        start,peak,last = [4*(q+warm+1) for q in (b,k,a)]
        bottom, top = c[start-1], c[peak-1]
        ix = np.arange(start,last+1)
        ix = ix[(o[ix]>=bottom) & (o[ix]<=bottom*(top/bottom)**(1/3))]
        keys[ix] = t[0]+start
        peaks[ix] = peak
        floors[ix] = bottom+.8*(top-bottom)
    assert np.array_equal(keys[i], r.leg)
    known = (j<=4*(warm+1+bound)) & (end<len(z))
    hit = known & (keys[j]>=0) & (np.abs(end-peaks[j])<=24) & (net>0) & (o[np.minimum(end,len(z)-1)]>=floors[j])
    return x, np.column_stack((survives,wait,net,keys[j],known,hit))


def inputs():
    d = pd.read_csv(prior.OUT/"scores.csv")
    assert d.sym.nunique()==659 and len(d)==284988
    x = np.full((len(d),26),np.nan)
    extra = np.zeros((len(d),6))
    for sym, g in d.groupby("sym"):
        z = np.load(bridge.ROOT/(sym+".npy"))
        for a in np.split(z,np.flatnonzero(np.diff(z[:,0])!=1)+1):
            a = a[int(-a[0,0])%4:]
            a = a[:len(a)//4*4]
            if len(a)<1468:
                continue
            r = g[g.entry.between(a[0,0],a[-1,0])]
            if not r.empty:
                x[r.index],extra[r.index] = enrich(a,r)
    assert np.isfinite(x).all()
    d[["safe","wait","newnet","newleg","newknown","newhit"]] = extra
    return d,x


def rank(x, target, train, test):
    if not test.any():
        return np.array([])
    if len(np.unique(target[train]))<2:
        return np.ones(test.sum())
    model = prior.CatBoostClassifier(iterations=100,depth=5,learning_rate=.08,
                                    random_seed=75,verbose=False,thread_count=3,
                                    allow_writing_files=False)
    model.fit(x[train],target[train].astype(int))
    ref = np.sort(model.predict_proba(x[train])[:,1])
    score = model.predict_proba(x[test])[:,1]
    return np.searchsorted(ref,score,side="right")/len(ref)


def predict(d,x):
    p = d.P6A.to_numpy()
    for year in prior.YEARS:
        train = prior.train_mask(d,year).to_numpy()
        test = (d.year==year).to_numpy()
        for k in range(4):
            source = x[:,18]==k
            d.loc[test & source,"a"] = rank(x,d.leg>=0,train & source,test & source)
        d.loc[test & ~p,"b"] = rank(x,d.hit,train & ~p,test & ~p)
        safe = train & ~p & (d.safe>=0).to_numpy() & (d.entry+4<prior.jan(year)).to_numpy()
        d.loc[test & ~p,"f"] = rank(x,d.safe,safe,test & ~p)
        print(year,train.sum(),flush=True)
    return d[d.year>=2019].copy()


def merge(s):
    out = []
    for _,g in s.sort_values(["time","P6A"],ascending=[True,False]).groupby("sym"):
        last = -10000
        for k,t,p in zip(g.index,g.time,g.P6A):
            if p or t-last>=48:
                out.append(k)
                last = t
    return s.loc[out]


def delayed(d, immediate, check):
    keep = immediate | (check & (d.wait>0))
    s = d[keep].copy()
    use = ~immediate.loc[s.index]
    s.loc[use,"time"] += s.loc[use,"wait"].astype(int)
    for col in ("known","net","leg","hit"):
        s.loc[use,col] = s.loc[use,"new"+col].astype(s[col].dtype)
    return s


def variants(d):
    d = d.copy()
    d["time"] = d.entry
    p = d.P6A
    parent = p | (d.score>=d.cutABCDE)
    yield "raw",d
    yield "parent",d[parent]
    yield "A",d[(p & (d.a>=.02)) | (~p & (d.a>=.65))]
    yield "B",d[p | (d.b>=.65)]
    yield "B80_exploratory",d[p | (d.b>=.80)]
    yield "C",delayed(d,p | (parent & (d.score>=.18)),parent)
    yield "D",d[p | (d.f>=.65)]
    yield "E",merge(d[parent])
    score = .25*d.a+.60*d.b+.15*d.f
    pct = score.copy()
    for year in prior.YEARS:
        ref = np.sort(score[(d.year<year) & ~p])
        if len(ref):
            ix = (d.year==year) & ~p
            pct.loc[ix] = np.searchsorted(ref,score[ix],side="right")/len(ref)
    immediate = (p & (d.a>=.02)) | (~p & (pct>=.75))
    yield "joint",merge(delayed(d,immediate,~p & (pct>=.5)))


def legs(s):
    return set(zip(s.sym,s.leg))


def report(d):
    rows = []
    controls = []
    for name,s in variants(d):
        for lo,hi in [(2019,2026),(2019,2023),(2024,2025),(2026,2026)]:
            full = d[d.year.between(lo,hi)]
            base = legs(full[full.hit])
            neg = int((full.known & (full.leg<0)).sum())
            g = s[s.year.between(lo,hi)]
            k = g[g.known]
            early = k[k.leg>=0]
            hits = legs(k[k.hit])
            if name in ("B", "B80_exploratory"):
                parent = full[full.P6A | (full.score>=full.cutABCDE)]
                ref = full.assign(keep=full.index.isin(g.index))
                controls.append([name,lo,hi,len(legs(parent[parent.hit]) & hits),
                                 len(legs(parent[parent.hit])),
                                 prior.random_legs(ref,ref.hit,True),
                                 prior.random_legs(ref,ref.known & (ref.leg>=0),True)])
            false = len(k)-len(early)
            rows.append([name,lo,hi,len(g),len(k),false,100*(1-false/neg),len(early),
                         len(legs(early)),len(base & hits),len(hits-base),100*len(base & hits)/len(base),
                         g.net.count(),100*g.net.mean(),int((g.time>g.entry).sum())])
    table = pd.DataFrame(rows,columns="rule start end alerts known false removed early legs retained new pct closed mean delayed".split())
    table.to_csv(OUT/"summary.csv",index=False)
    pd.DataFrame(controls, columns="rule start end shared parent randomCycles randomLegs".split()).to_csv(
        OUT/"controls.csv", index=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    d,x = inputs()
    d = predict(d,x)
    d.to_csv(OUT/"scores.csv",index=False)
    report(d)
