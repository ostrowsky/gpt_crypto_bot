"""Frozen EXP-04 cross sections. Prices are inspected only after control selection."""
import ctypes
from functools import lru_cache
import os
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from scipy.spatial.distance import cdist

import exp04_features as f
from exp04_features import a,g
from exp04_endings import lever
from exp04_review import EXCLUDE

DEST = g.OUT/"deciles"
COSTS = Path("D:/Projects/claude_crypto_bot/trader/runtime/experiments/COST_CAL.json")
SCENARIOS = ("base","S2","S3")


def bins(n):
    return 10*np.arange(n)//n


def ranks(x):
    n = np.isfinite(x).sum(1,keepdims=True)
    return (rankdata(x,axis=1,nan_policy="omit")-1)/np.where(n>=2,n-1,np.nan)


def risk(v,k):
    threshold = -np.partition(-v,k-1,axis=1)[:,k-1,None]
    high, tie = v>threshold, v==threshold
    residual = k-high.sum(1,keepdims=True)
    weight = high+tie*residual/np.maximum(1,tie.sum(1,keepdims=True))
    weight[~np.isfinite(v).all(1)] = np.nan
    return weight


@lru_cache(maxsize=1)
def native():
    # Opt in with hash of an operator-built binary. Portable fallback below.
    expected = os.environ.get("EXP04_MATCH_SHA256")
    if not expected:
        return None
    p = g.OUT/"match.dll"
    a.verify(p,expected.lower())
    fn = ctypes.CDLL(str(p)).nearest
    fn.restype = None
    fn.argtypes = [ctypes.c_int]*3 + [ctypes.c_void_p]*4
    return fn


def match(x,top):
    x = np.ascontiguousarray(x,dtype=np.float64)
    top = np.ascontiguousarray(top,dtype=np.int32)
    m,n,w = x.shape
    a.require(w==4 and top.shape[0]==m and top.ndim==2 and
              (top>=0).all() and (top<n).all(), "control dimensions")
    out = np.full_like(top,-1)
    fn = native()
    if fn is not None:
        scratch = np.full(n,-1,np.int32)
        fn(m,n,top.shape[1],x.ctypes.data,top.ctypes.data,out.ctypes.data,scratch.ctypes.data)
    else:
        for i, group in enumerate(top):
            d = cdist(x[i,group],x[i],"sqeuclidean")
            d[~np.isfinite(d) | (cdist(x[i,group],x[i],"chebyshev")>.20)] = np.inf
            d[:,group] = np.inf
            out[i] = np.where(np.isfinite(d.min(1)),d.argmin(1),-1)
    return out


def compute(*,order,control,x,score,weights,cost,y,alt,stress,hybrid,btc,bcost,
            btc_marks=None, sizes=None):
    m,k = control.shape
    i = np.arange(m)[:,None]
    n = sizes if sizes is not None else np.full(m,order.shape[1])
    top = order[:,:k]
    head = order[:,0]
    valid = control>=0
    count = valid.sum(1)
    enough = count*5 >= k*4
    cnt = np.maximum(1,count)
    frequency = np.zeros_like(y)
    np.add.at(frequency,(i,control),valid)
    s = dict(n=n,k=np.full(m,k),p=count/k, hhi=np.where(count,(frequency**2).sum(1)/cnt**2,np.nan),
             max_weight=np.where(count,frequency.max(1)/cnt,np.nan),
             head_risk=weights[i[:,0],head], overlap=weights[i,top].sum(1)/k,
             vol=x[i[:,0],head,6], spread=np.nanstd(score,axis=1),
             score_gap=score[i[:,0],head]-score[i[:,0],order[:,1]])
    for h,name in enumerate(("15m","1","4","24")):
        past = x[i,order[:,:10],h]*10000.
        s["past"+name] = past[:,0]
        s["past"+name+"_rest"] = past[:,1:].mean(1)
        s["fall"+name] = (past[:,1:]<0).mean(1)
    # Boundary formula applies even when group sizes differ within the batch.
    ranked = y[i,order]
    totals = np.cumsum(np.nan_to_num(ranked),axis=1)
    holes = np.cumsum(~np.isfinite(ranked),axis=1)
    prev = prev_bad = 0
    for b in range(10):
        lo, hi = (b*n+9)//10, ((b+1)*n+9)//10
        value,bad = totals[i[:,0],hi-1],holes[i[:,0],hi-1]
        s[f"d{b+1}"] = np.where(bad==prev_bad,(value-prev)/(hi-lo),np.nan)
        prev,prev_bad = value,bad
    s["first"] = ranked[:,0]
    s["next9"] = ranked[:,1:10].mean(1)
    s["rest"] = ranked[:,1:k].mean(1) if k>1 else np.full(m,np.nan)
    s["cost"] = cost[i,top].mean(1)
    s["btc"] = btc
    for name,values in (("",y),("last",alt),("stress",stress),("hybrid",hybrid),("cal",y-cost)):
        g1 = values[i,top]
        gap = np.where(valid,g1-values[i,control],0).sum(1)/cnt
        avg = g1.mean(1)
        bench = (btc_marks or {}).get(name,btc)
        if name=="cal":
            bench = btc-bcost
        s[name+"top"] = avg
        s[name+"adv"] = np.where(enough & np.isfinite(avg+bench),gap,np.nan)
        s[name+"vs"] = avg-bench
        if not name:
            s["missing_ctrl"] = (valid & ~np.isfinite(values[i,control])).any(1)
    return s


def section(x, symbols, scores, features, outcomes, btc, costs):
    # Packed rows with padding (NaN), identical K, varying number of candidates.
    n = (symbols>=0).sum(1)
    k = int((n[0]+9)//10)
    a.require((n>=10).all() and ((n+9)//10==k).all(),"bad decile")
    z = np.stack([ranks(v) for v in (x[:,:,6],x[:,:,4],*features)],axis=2)
    # Padding has no mass. Exclude padding from the volatility validity test.
    v = np.where(symbols>=0,x[:,:,6],-1.)
    weights = risk(v,k)
    for score in scores:
        order = np.argsort(-score,axis=1,kind="stable")
        control = match(z,order[:,:k])
        yield compute(order=order,control=control,x=x,score=score,weights=weights,
                      cost=costs,y=outcomes[0],alt=outcomes[1],stress=outcomes[2],
                      hybrid=outcomes[3],btc=btc[0],bcost=btc[2],btc_marks=btc[1],sizes=n)

def pack(n,loc):
    row = np.repeat(np.arange(len(loc)),n[loc])
    start = np.cumsum(n)-n
    col = np.arange(len(row))-np.repeat(np.cumsum(n[loc])-n[loc],n[loc])
    return start[loc[row]]+col,row,col


def controls(shards):
    runid = f.tag()
    first,betas,ticks,marks,ends = [],[],[],[],[]
    for sid in range(len(shards)):
        p = f.DIR/(str(sid)+".npz")
        a.require(a.ready(p,runid),str(p))
        with np.load(p) as data:
            first.append(data["first"].item())
            betas.append(data["b"])
            ticks.append(data["e"].astype(np.int64)*1000+sid)
            marks.append(data["v"])
            ends.append(data["terminal"].astype(bool))
    times = np.concatenate(ticks)
    ix = np.argsort(times)
    return (np.array(first),betas,np.r_[times[ix],10**12],
            np.r_[np.concatenate(marks)[ix],np.nan],np.r_[np.concatenate(ends)[ix],False])


def market(t,ids,x,scores,labels,mask,left,right,control,special,cost,bench):
    times = t[mask]
    syms = ids[mask]
    size = np.bincount(times-left,minlength=right-left)
    result = {}
    for k in np.unique((size[size>=10]+9)//10):
        loc = np.flatnonzero(((size+9)//10==k)&(size>=10))
        index,row,col = pack(size,loc)
        sub = np.flatnonzero(mask)[index]
        m = len(loc)
        width = size[loc].max()
        def dense(v, fill=np.nan):
            values = np.full((m,width)+v.shape[1:],fill,dtype=v.dtype)
            values[row,col] = v
            return values
        symbols = dense(syms[index],-1)
        value = dense(x[sub].astype(float))
        quality = [dense(s[sub].astype(float)) for s in scores]
        age,beta,partial,final = control
        features = [dense(age[sub].astype(float)),dense(beta[sub])]
        # Use stable volume ordering within contemporaneous universe.
        turnover = value[:,:,4].copy()
        fixed = np.isin(symbols,special)
        turnover[fixed] = np.nan
        pos = np.argsort(np.argsort(-turnover,axis=1,kind="stable"),axis=1)
        fee = cost[np.where(fixed,0,np.where(pos<18,1,np.where(pos<98,2,3)))]
        y = dense(labels[sub,7].astype(float))
        last = np.where(np.isfinite(y),y,dense(partial[sub]))
        stress = np.where(np.isnan(y)&np.isfinite(last),-10000.,y)
        hybrid = np.where(dense(final[sub],False),stress,last)
        b,bl,bs,bh = [arr[loc] for arr in bench]
        benchmark = b,dict(last=bl,stress=bs,hybrid=bh),cost[0]
        for j,stats in enumerate(section(value,symbols,quality,features,(y,last,stress,hybrid),benchmark,fee)):
            if not result:
                result = {name:np.full((right-left,7),np.nan) for name in stats}
            for name,z in stats.items():
                result[name][loc,j] = z
    return result


def process(fold,shards,data,filters,special,cost,charge):
    start, stop = [a.tick(fold[x]) for x in ("test_from","test_end")]
    first,betas,times,marks,ends = data
    arrays = {}
    for left,right,t,ids,x,scores,labels in g.blocks(shards,fold):
        if not len(t):
            continue
        age = t*3-first[ids]
        day = f.hours(t*3-f.START)
        # Gather hourly covariates without a full symbol x time x method cube.
        panel = np.stack([v[day.min():day.max()+1] for v in betas])
        beta = panel[ids,day-day.min()]
        hit = t*3000+ids.astype(np.int64)
        ix = np.searchsorted(times,hit)
        use = (times[ix]==hit) & (t*3+289<=stop*3)
        approx = np.where(use,marks[ix],np.nan)
        b = np.full((4,right-left),np.nan)
        z = ids==special[0]
        u = labels[z,7].astype(float)
        alt = np.where(np.isfinite(u),u,approx[z])
        bad = np.where(np.isnan(u)&np.isfinite(alt),-10000.,u)
        b[:,t[z]-left] = np.stack([u,alt,bad,np.where(ends[ix[z]],bad,alt)])
        for sc,keeplist in enumerate(filters):
            values = market(t,ids,x,scores,labels,keeplist[ids],left,right,
                            (age,beta,approx,ends[ix]),special,cost,b)
            if not arrays and values:
                arrays = {key:np.full((3,stop-start,7),np.nan) for key in values}
            for key,values_t in values.items():
                arrays[key][sc,left-start:right-start] = values_t
        charge()
    return arrays


def run():
    charge = g.budget()
    status = a.get(g.OUT/"status.json")
    a.require(status["status"]=="PASS" and len(status["folds"])==29,"replay")
    shards, folds, info = g.inventory(charge)
    a.require(g.signature(info)==status["tag"],"replay inputs changed")
    DEST.mkdir(exist_ok=True)
    names = a.get(a.DATA/"symbols.json")
    universe = np.ones(len(names),bool)
    filters = [universe]+[np.array([s not in excluded for s in names]) for excluded in (EXCLUDE,lever(names))]
    special = [names.index(s+"USDT") for s in ("BTC","ETH")]
    source = a.get(COSTS)["tables"]["live"]
    cost = np.array([20+sum(source["B"+str(i)][side]["100"]["median"] for side in ("buy","sell"))
                     for i in range(1,5)])
    manifest = dict(replay=status["tag"],features=f.tag(),cost=a.sha(COSTS),costs=cost.tolist(),
                    analysis=a.sha(Path(__file__)),native=os.environ.get("EXP04_MATCH_SHA256"),
                    variants=[np.array(names)[~v].tolist() for v in filters])
    tag = g.signature(manifest)
    a.write(DEST/"inputs.json",manifest)
    data = controls(shards)
    for fold in folds:
        i = fold["fold"]
        out = DEST/f"{i:02}.npz"
        if not a.ready(out,tag):
            result = process(fold,shards,data,filters,special,cost,charge)
            a.checkpoint(out,tag,**result)
            del result
        print(i,charge(),flush=True)
    a.write(DEST/"complete.json",dict(tag=tag))
