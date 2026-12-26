"""Five offline gates on original and shuffled candidates."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import json
import numpy as np
import pandas as pd
from p6_daily_sources import ROOT, END, H, DAY, b

START = int(np.datetime64("2017-08-17","D").astype(int))
DATES = np.arange(START,END)
YEAR = DATES.astype("datetime64[D]").astype("datetime64[Y]").astype(int)+1970
NAMES = np.array(b.m.bridge.a.sample()["symbols"])
assert len(set(NAMES))==659


def prices():
    result = np.full((6,len(DATES),len(NAMES)),np.nan)
    for sid,sym in enumerate(NAMES):
        z = np.load(H/(sym+".npy"))
        for block in np.split(z,np.flatnonzero(np.diff(z[:,0])!=1)+1):
            j = np.flatnonzero(block[:,0]%24==0)
            j = j[j+23<len(block)]
            if not len(j):
                continue
            row = (block[j,0]//24).astype(int)-START
            for seed in range(6):
                s = b.shuffle(block,seed,sid)
                result[seed,row,sid] = s[j+23,4]/s[j,1]-1
    np.save(ROOT/"returns.npy",result)


def ridge(x, target, years):
    forecast = np.full(len(x),np.nan)
    ok = np.isfinite(x).all(axis=1)
    for y in b.YEARS:
        train = ok & (years<y) & np.isfinite(target)
        test = ok & (years==y)
        if train.sum()<180:
            continue
        avg = x[train].mean(0)
        scale = np.maximum(x[train].std(0),1e-9)
        z = (x-avg)/scale
        mu = target[train].mean()
        coef = np.linalg.solve(z[train].T@z[train]+100*np.eye(x.shape[1]),
                               z[train].T@(target[train]-mu))
        forecast[test] = mu+z[test]@coef
    return forecast


def relative(r):
    table = pd.DataFrame(r).clip(-.3,.3)
    valid = table.count(axis=1)>=20
    med = table.median(axis=1).where(valid)
    broad = (table>0).sum(axis=1).div(table.count(axis=1)).where(valid)
    mean = table.mean(axis=1).where(valid)
    dispersion = table.std(axis=1).where(valid)
    excess = table.sub(med,axis=0).rolling(3).sum().to_numpy()
    x = np.column_stack([mean,med,dispersion,broad,broad.diff(),mean.rolling(7).mean(),
                         mean.rolling(7).std(),broad.rolling(7).mean()])
    forecast = ridge(pd.DataFrame(x).shift().to_numpy(),mean.to_numpy(),YEAR)
    return med.to_numpy(),broad.to_numpy(),excess,forecast


def permute(a,seed,sid):
    if seed==0:
        return a
    out = a.copy()
    for y in np.unique(YEAR):
        idx = np.flatnonzero((YEAR==y) & np.isfinite(a[:,0]))
        rng = np.random.default_rng([seed,sid,int(y),723])
        out[idx] = a[rng.permutation(idx)]
    return out


def flow_inputs():
    q = np.full((len(DATES),len(NAMES),2),np.nan)
    for sid,sym in enumerate(NAMES):
        for day,total,buy in json.loads((ROOT/"spot"/(sym+".json")).read_bytes()):
            if total>0 and 0<=buy<=total:
                q[int(day)-START,sid] = [total,buy]
    return q


def derivatives():
    a = np.full((len(DATES),3),np.nan)
    for k in ("oi","liq","fund"):
        for path in sorted((ROOT/k).glob("*.json")):
            r = json.loads(path.read_bytes())
            if not r:
                continue
            idx = int(np.datetime64(path.stem,"D").astype(int))-START
            if k=="oi":
                r.sort()
                if r[0][0][11:13]=="00" and r[-1][0][11:13]=="23" and r[0][1]>0:
                    a[idx,0] = r[-1][1]/r[0][1]-1
            elif k=="liq":
                a[idx,2] = sum(q if side=="SELL" else -q for side,q in r)
            else:
                for stamp,rate in sorted(r):
                    j = int(stamp)//DAY-START
                    if 0<=j<len(a):
                        a[j,1] = rate
    return a


def load(seed):
    parts = []
    for sid in range(len(NAMES)):
        with np.load(b.ROOT/f"{sid}_{seed}.npz") as z:
            parts.append(z["rows"][:,:len(b.COL)].copy())
    d = pd.DataFrame(np.vstack(parts),columns=b.COL)
    d["day"] = d.entry.astype(int)//24
    d = d[d.day>=b.m.prior.jan(2019)//24].reset_index(drop=True)
    d["year"] = YEAR[d.day-START]
    d["sym"] = NAMES[d.sid.astype(int)]
    for k in ("P6A","known","hit"):
        d[k] = d[k].astype(bool)
    d["b"] = 0.
    return d


def vote(valid,yes):
    return np.where(valid,yes.astype(float),np.nan)


def gates(d,seed,r,q,der):
    day = d.day.to_numpy()-START
    j = day-1
    sid = d.sid.to_numpy(int)
    med,br,excess,forecast = relative(r)
    flow = np.empty(r.shape)
    for k in range(len(NAMES)):
        total,buy = permute(q[:,k],seed,k).T
        avg = pd.Series(buy).rolling(7).median().shift().to_numpy()
        positive = 2*buy>total
        flow[:,k] = vote(np.isfinite(avg+buy),positive & np.roll(positive,1) & (buy>avg))
    oi,rate,liq = permute(der,seed,9999).T
    yes = (oi[j]>0) & (rate[j]<=.0003)
    supported = np.isfinite(oi[j]+rate[j])
    observed = np.isfinite(liq[j])
    votes = dict(flow=flow[j,sid],
                 derivatives=vote(supported,yes & (~observed | (liq[j]>=0))),
                 breadth=vote(np.isfinite(br[j]+br[j-1]+br[j-2]),
                              (br[j-1]>br[j-2]) & (br[j]-br[j-1]>=.05)),
                 strength=vote(np.isfinite(excess[j,sid]),
                               (r[j,sid]>0) & (med[j]<0) & (excess[j,sid]>0)),
                 forecast=vote(np.isfinite(forecast[day]),forecast[day]>.003))
    total = sum(votes.values())
    votes["joint"] = vote(np.isfinite(total),total>=3)
    votes["noLiq"] = vote(supported & observed,yes)
    votes["withLiq"] = vote(supported & observed,yes & (liq[j]>=0))
    return votes


def expected(g, selected):
    # Uniform draw of exactly k raw candidates per selected day.
    n = g.groupby("day").size()
    k = selected.groupby("day").size().reindex(n.index,fill_value=0)
    freq = g[g.hit].groupby(["sym","leg","day"]).size().rename("h").reset_index()
    a = freq.day.map(n).to_numpy()
    take = freq.day.map(k).to_numpy()
    p = 1-freq.h.to_numpy()/a
    p = np.where(take==0,1,p)
    p = np.where(take==2,p*(a-freq.h.to_numpy()-1)/np.maximum(a-1,1),p)
    return (1-freq.assign(miss=p).groupby(["sym","leg"]).miss.prod()).sum()


def evaluate(seed,r,q,der):
    d = load(seed)
    assert seed or len(d)==284357
    votes = gates(d,seed,r,q,der)
    votes["raw"] = np.ones(len(d))
    rows = []
    for name,v in votes.items():
        pool = d[np.isfinite(v)]
        selected = b.first_two(d[v==1])
        for lo,hi in [(2019,2026),(2019,2023),(2024,2025),(2026,2026)]:
            g = pool[pool.year.between(lo,hi)]
            s = selected[selected.year.between(lo,hi)]
            k = s[s.known]
            early = k[k.leg>=0]
            hits = len(b.m.legs(k[k.hit]))
            rand = expected(g,s)
            same = s.day.map(g.groupby("day").net.mean())
            count = len(s)
            rows.append([seed,name,lo,hi,len(g),g.sym.nunique(),g.day.min(),g.day.max(),
                         count,s.day.nunique(),len(k),len(early),len(b.m.legs(early)),hits,rand,
                         1000*(hits-rand)/count if count else np.nan,
                         s.net.count(),100*s.net.mean(),100*(s.net-same).mean()])
    return rows


def run():
    q,der = flow_inputs(),derivatives()
    r = np.load(ROOT/"returns.npy",mmap_mode="r")
    fields = "seed rule start end pool pairs first last alerts days known early legs cycles random lift closed mean excess"
    rows = []
    for seed in range(6):
        rows.extend(evaluate(seed,r[seed],q,der))
        df = pd.DataFrame(rows,columns=fields.split())
        df.to_csv(ROOT/"results.csv",index=False)
        print(seed,flush=True)
    for col in ["lift","mean"]:
        df[col+"Wins"] = df.groupby(["rule","start","end"])[col].transform(
            lambda x: (x.iloc[1:]<x.iloc[0]).sum())
    real = df[df.seed==0].copy()
    real["pass"] = (real.lift>0) & (real["mean"]>0) & (real.liftWins>=4) & (real.meanWins>=4)
    real.to_csv(ROOT/"summary.csv",index=False)
    print(real[real.start==2019].query("end==2026").round(3).to_string(index=False))


if __name__=="__main__":
    prices()
    run()
