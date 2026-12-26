"""Frozen B follow-up. See docs/specs/p6-b-development.md."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
import audit_p6_five_filters as m

OUT = m.OUT / "development"
PARAM = dict(iterations=100, depth=5, learning_rate=.08, random_seed=75,
             thread_count=3, allow_writing_files=False, verbose=False)


def btc_week(z, entries):
    c = pd.Series(z[:,4], index=z[:,0].astype(int))
    c = c.reindex(range(c.index.min(), c.index.max()+1))
    valid = c.rolling(169).count() == 169
    return np.log(c/c.shift(168)).where(valid).reindex(entries-1).fillna(0).to_numpy()


def inputs():
    d = pd.read_csv(m.prior.OUT/"scores.csv")
    old = pd.read_csv(m.OUT/"scores.csv")
    test = d.year >= 2019
    assert d.sym.nunique()==659 and d.loc[test,["sym","entry"]].reset_index(drop=True).equals(old[["sym","entry"]])
    for col in ["b","wait","newnet","newhit","newknown","newleg"]:
        d.loc[test,col] = old[col].values
    x = np.load(m.OUT/"b_inputs.npy")
    assert x.shape == (len(d),26) and np.array_equal(x[:,18]<2,d.P6A)
    btc = btc_week(np.load(m.bridge.ROOT/"BTCUSDT.npy"),d.entry.to_numpy())
    vol = np.empty(len(d))
    for sym,g in d.groupby("sym"):
        z = np.load(m.bridge.ROOT/(sym+".npy"))
        ix = np.searchsorted(z[:,0],g.entry)
        assert (z[ix,0]-z[ix-25,0]==25).all()
        vol[g.index] = np.diff(np.log(z[ix[:,None]-np.arange(1,26),4]),axis=1).std(1)
    return d,np.column_stack((x,btc,vol))


def forecast(x,y,train,test,weight=None):
    if len(np.unique(y[train])) < 2:
        return np.ones(test.sum())
    params = {} if weight is None else {"sample_weight":weight[train]}
    regression = y.dtype.kind=="f"
    model = (CatBoostRegressor if regression else CatBoostClassifier)(**PARAM)
    model.fit(x[train],y[train],**params)
    def score(mask):
        return model.predict(x[mask]) if regression else model.predict_proba(x[mask])[:,1]
    ref = np.sort(score(train))
    return np.searchsorted(ref,score(test),side="right")/len(ref)


def predict(d,x):
    p = d.P6A.to_numpy()
    d["rescue"] = 0.
    for year in m.prior.YEARS:
        train = m.prior.train_mask(d,year).to_numpy()
        test = (d.year==year).to_numpy()
        for group in (p,~p):
            d.loc[test & group,"value"] = forecast(x,d.net.to_numpy(),train & group,test & group)
        d.loc[test & p,"cycle"] = forecast(x,d.hit.to_numpy(int),train & p,test & p)
        rejected = ~p & (d.b<.65).to_numpy()
        subset = train & rejected
        target = (d.leg>=0).to_numpy(int)
        if subset.sum()>=500 and len(np.unique(target[subset]))==2 and (test & rejected).any():
            d.loc[test & rejected,"rescue"] = forecast(
                x,target,subset,test & rejected,np.where(d.hit,10.,1.))
        median = np.median(x[train & ~p,-1])
        d.loc[test,"gate"] = .8-.05*np.sign(x[test,-2])+.03*np.sign(x[test,-1]-median)
        print(year,train.sum(),subset.sum(),flush=True)
    return d[d.year>=2019].copy()


def variants(d):
    d = d.copy()
    d["time"] = d.entry
    p = d.P6A
    parent = p | (d.b>=.65)
    dual = .8*d.b+.2*d.value
    special = p & ((d.cycle>=.2)|(d.value>=.2))
    rescue = d.rescue>=.95
    yield "raw",d
    yield "B",d[parent]
    yield "dual",d[p | (dual>=.78)]
    yield "rescue",d[parent | rescue]
    yield "adaptive",d[p | (d.b>=d.gate)]
    yield "specialist",d[special | (d.b>=.65)]
    yield "confirm",m.delayed(d,p | (d.b>=.85),d.b>=.60)
    yield "joint",m.delayed(d,special | (dual>=d.gate+.03),rescue | (dual>=d.gate-.05))


def measure(g, raw, parent):
    k = g[g.known]
    early = k[k.leg>=0]
    false = len(k)-len(early)
    hits = m.legs(k[k.hit])
    base = m.legs(raw[raw.hit])
    old = m.legs(parent[parent.hit])
    lost = m.legs(parent[parent.known & (parent.leg>=0)])
    removed = 100*(1-false/(raw.known & (raw.leg<0)).sum())
    pct = 100*len(hits & base)/len(base)
    mean = g.net.mean()*100
    return [len(g),len(k),false,removed,len(early),len(m.legs(early)),len(m.legs(early)-lost),
            len(hits & base),len(hits-old),len(old-hits),pct,g.net.count(),mean,
            int((g.time>g.entry).sum()),bool(removed>=70 and pct>=95 and mean>0)]


def report(d):
    rows = []
    for lo,hi in [(2019,2026),(2019,2023),(2024,2025),(2026,2026)]:
        group = dict(variants(d[d.year.between(lo,hi)]))
        for name,g in group.items():
            rows.append([name,lo,hi,*measure(g,group["raw"],group["B"])])
    fields = "rule start end alerts known false removed early legs addedLegs retained added lost pct closed mean delayed pass"
    table = pd.DataFrame(rows,columns=fields.split())
    table.to_csv(OUT/"summary.csv",index=False)
    print(table.round(4).to_string(index=False))


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    if "--rebuild" in sys.argv or not (m.OUT/"b_inputs.npy").exists():
        np.save(m.OUT/"b_inputs.npy",m.inputs()[1])
    d = predict(*inputs())
    d.to_csv(OUT/"scores.csv",index=False)
    report(d)
