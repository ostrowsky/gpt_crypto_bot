"""See docs/specs/p6-b-null.md. Offline, no orders."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import audit_p6_five_filters as m

ROOT = m.OUT/"null"
YEARS = m.prior.YEARS
COL = "sid entry leg known hit net exit P6A ready".split()


def shuffle(z, seed, sid):
    if not seed:
        return z
    out = z.copy()
    year = z[:,0].astype("datetime64[h]").astype("datetime64[Y]").astype(int)
    for y in np.unique(year):
        j = np.flatnonzero(year==y)
        j = j[j>0]
        if not len(j):
            continue
        rng = np.random.default_rng([seed, sid, int(z[0,0]), int(y)])
        ix = rng.permutation(j)
        rel = z[ix,1:5]/z[ix-1,4,None]
        prev = z[j[0]-1,4]*np.r_[1.,np.cumprod(rel[:-1,3])]
        out[j,1:5] = rel*prev[:,None]
        out[j,5] = z[ix,5]
    return out


def block_data(z, sid):
    z = z[int(-z[0,0])%4:]
    z = z[:len(z)//4*4]
    if len(z)<1468:
        return [],[]
    legs,rows = m.bridge.segment(z)
    p = {v[1] for v in rows if v[0]=="P6A"}
    original = {v[1] for v in rows if v[0]=="P6"}
    rows = [v for v in rows if v[0]=="ABCDE"]
    if not rows:
        return legs,[]
    d = pd.DataFrame(rows,columns="rule entry leg known hit net exit".split())
    d["P6A"] = d.entry.isin(p)
    d["P6"] = d.entry.isin(original)
    assert d.P6A.sum()==len(p)
    d["sid"] = sid
    d["ready"] = m.prior.ready(z,d.entry.to_numpy()-int(z[0,0]))
    x,_ = m.enrich(z,d)
    return legs,np.column_stack((d[COL].to_numpy(dtype=float),x))


def prepare(worker, total):
    names = m.bridge.a.sample()["symbols"]
    assert len(set(names))==659
    ROOT.mkdir(exist_ok=True)
    for sid in range(worker,len(names),total):
        z = np.load(m.bridge.ROOT/(names[sid]+".npy"))
        blocks = np.split(z,np.flatnonzero(np.diff(z[:,0])!=1)+1)
        for seed in range(6):
            dest = ROOT/f"{sid}_{seed}.npz"
            if dest.exists():
                continue
            chunks, targets = [],[]
            for part in blocks:
                if len(part)<1468:
                    continue
                legs,r = block_data(shuffle(part,seed,sid),sid)
                targets.extend(legs)
                if len(r):
                    chunks.append(r)
            arr = np.vstack(chunks) if chunks else np.empty((0,len(COL)+26))
            assert np.isfinite(arr[:,len(COL):]).all()
            temp = dest.with_suffix(".tmp.npz")
            np.savez(temp,rows=arr,legs=np.array(targets,dtype=int))
            temp.replace(dest)
        if (sid-worker)%(total*20)==0:
            print(sid,flush=True)


def first_two(d):
    return d.sort_values(["entry","P6A","b","sym"],ascending=[True,False,False,True]).groupby("day").head(2)


def calendar(z):
    day = z[:,0].astype(int)//24
    ix = np.flatnonzero(z[:,0]%24==0)
    ix = ix[ix+23<len(z)]
    ix = ix[z[ix+23,0]-z[ix,0]==23]
    return pd.Series((z[ix+23,4]>z[ix,1]).astype(float),index=day[ix]+1)


def market():
    names = m.bridge.a.sample()["symbols"]
    daily = pd.concat([calendar(np.load(m.bridge.ROOT/(s+".npy"))) for s in names],axis=1)
    breadth = daily.mean(axis=1).where(daily.count(axis=1)>=20)
    d = pd.read_csv(m.OUT/"scores.csv")
    d["day"] = d.entry//24
    d["open"] = d.day.map(breadth)
    print("unknown breadth",d.open.isna().sum())
    d = d.dropna(subset=["open"])
    results = []
    for lo,hi in [(2019,2026),(2019,2023),(2024,2025),(2026,2026)]:
        raw = d[d.year.between(lo,hi)]
        for label,stream in [("raw",raw),("B",raw[raw.P6A | (raw.b>=.65)])]:
            for limit,s in [(0,stream),(2,first_two(stream))]:
                for gate,g in [(0,s),(1,s[s.open>.5])]:
                    results.append([lo,hi,label,limit,gate,len(g),g.day.nunique(),g.net.count(),
                                    100*g.net.mean(),len(m.legs(g[g.hit])),int((g.known&(g.leg<0)).sum())])
    table = pd.DataFrame(results,columns="start end feed limit gate alerts days closed mean cycles false".split())
    table.to_csv(ROOT/"market.csv",index=False)
    print(table.round(3).to_string(index=False))


def fit(seed):
    names = m.bridge.a.sample()["symbols"]
    arrays,legs = [],[]
    for sid in range(659):
        with np.load(ROOT/f"{sid}_{seed}.npz") as data:
            arrays.append(data["rows"])
            legs.extend(data["legs"])
    v = np.vstack(arrays)
    del arrays
    d = pd.DataFrame(v[:,:len(COL)],columns=COL)
    x = v[:,len(COL):]
    d["sym"] = np.asarray(names)[d.sid.to_numpy(int)]
    for col in ["known","hit","P6A"]:
        d[col] = d[col].astype(bool)
    d["day"] = d.entry.astype(int)//24
    dt = pd.to_datetime(d.day,unit="D")
    d["month"] = dt.dt.strftime("%Y-%m")
    d["year"] = dt.dt.year
    for y in YEARS:
        train = m.prior.train_mask(d,y).to_numpy() & ~d.P6A.to_numpy()
        test = (d.year==y).to_numpy() & ~d.P6A.to_numpy()
        d.loc[test,"b"] = m.rank(x,d.hit,train,test)
    d["keep"] = d.P6A | (d.b>=.65)
    d = d[d.year>=2019].copy()
    if seed==0:
        old = pd.read_csv(m.OUT/"scores.csv")
        assert len(d)==len(old)==284357
        assert np.array_equal(d.entry,old.entry) and np.array_equal(d.sym,old.sym)
        assert np.allclose(d.net,old.net,equal_nan=True) and np.array_equal(d.hit,old.hit)
        assert np.array_equal(d.keep,old.P6A | (old.b>=.65))
    results = []
    for lo,hi in [(2019,2026),(2020,2023),(2024,2025),(2026,2026)]:
        g = d[d.year.between(lo,hi)].copy()
        a = g[g.keep]
        raw = len(m.legs(g[g.hit]))
        fixed = len(m.legs(g[g.hit & g.P6A]))
        actual = len(m.legs(a[a.hit]))
        rand = m.prior.random_legs(g,g.hit,True)
        g["excess"] = g.net-g.groupby("day").net.transform("mean")
        top = first_two(g[g.keep])
        legcount = np.sum((np.array(legs)>=m.prior.jan(lo))&(np.array(legs)<m.prior.jan(hi+1)))
        eligible = g.known & g.leg.between(m.prior.jan(lo),m.prior.jan(hi+1)-1)
        results.append([seed,lo,hi,len(g),legcount,len(m.legs(g[eligible])),len(a),raw,fixed,actual,rand,
                        100*(actual-rand)/(raw-fixed) if raw>fixed else np.nan,
                        100*(actual-rand)/raw,top.net.count(),100*top.net.mean(),100*top.excess.mean()])
    return results


def evaluate():
    rows = []
    for seed in range(6):
        rows.extend(fit(seed))
        print(seed,rows[-4],flush=True)
        pd.DataFrame(rows,columns="seed start end alerts legs early kept raw fixed cycles random gain allGain closed2 net2 excess2".split()).to_csv(ROOT/"null.csv",index=False)


if __name__=="__main__":
    prepare(0,1)
    market()
    evaluate()
