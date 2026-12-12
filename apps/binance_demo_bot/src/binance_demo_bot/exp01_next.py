"""Cross-sectional residual returns, reversal and lagged entry forecasts."""
from pathlib import Path
import json
import hashlib
import os
import numpy as np
from exp01_rank import DEST, OUT, ROOT, tick

RESULT = ROOT/"continuation"
NAMES = ("growth","residual","fall","reverse","random")


def peers(x, groups):
    out = np.full(x.shape,np.nan)
    for group in range(3):
        use = groups==group
        values = x[:,use]
        other = np.isfinite(values).sum(axis=1,keepdims=True)-1
        total = np.nansum(values,axis=1,keepdims=True)
        out[:,use] = np.where(other>=3,(total-values)/np.maximum(1,other),np.nan)
    return out


def forecast(x, day):
    past = x[max(0,day-182):day-2] if day>=62 else np.array([])
    available = past[np.isfinite(past)]
    if len(available)<60:
        return np.nan,np.nan
    blocks = available[:len(available)//14*14].reshape(-1,14).mean(axis=1)
    return available.mean(),available.mean()-1.96*blocks.std(ddof=1)/np.sqrt(len(blocks))


def exit_price(op, high, low, stop, target, adverse):
    if op<=stop or op>=target:
        return op
    if low<=stop and (adverse or high<target):
        return stop
    if high>=target:
        return target
    return None


def clusters(vol, factors):
    valid = np.isfinite(vol)
    valid[factors] = False
    result = np.full(len(vol),-1)
    if valid.sum()>=4:
        result[valid] = np.searchsorted(np.quantile(vol[valid],[1/3,2/3]),vol[valid])
    return result


def design(x, groups, factors):
    btc,eth = factors
    return np.stack([np.ones_like(x),np.broadcast_to(x[:,btc,None],x.shape),
                     np.broadcast_to(x[:,eth,None],x.shape),peers(x,groups)],axis=-1)


def run():
    RESULT.mkdir(exist_ok=True)
    names = json.loads((DEST/"symbols.json").read_text())
    factors = [names.index(s) for s in ("BTCUSDT","ETHUSDT")]
    shards = []
    for name in names:
        path = OUT/(hashlib.sha256(name.encode()).hexdigest()+".npy")
        if hashlib.sha256(path.read_bytes()).hexdigest()!=json.loads(path.with_suffix(".json").read_text())["digest"]:
            raise ValueError(name)
        shards.append(np.load(path,mmap_mode="r"))
    for fold in json.loads((ROOT/"walk-forward.json").read_text())["folds"]:
        target = RESULT/(str(fold["fold"])+".npz")
        if target.exists():
            continue
        start,end = tick(fold["test_from"]),tick(fold["test_end"])
        offset = start-32*96
        x = np.full((end-offset,len(names)),np.nan,dtype=np.float32)
        vol = np.full((len(x)//96,len(names)),np.nan)
        for sid,a in enumerate(shards):
            lo,hi = np.searchsorted(a[:,0],np.array([offset,end],dtype=np.float32))
            b = a[lo:hi]
            t = b[:,0].astype(int)-offset
            x[t,sid] = b[:,4]
            midnight = t%96==0
            vol[t[midnight]//96,sid] = b[midnight,7]
        leaders = np.full((end-start,5),-1,dtype=np.int16)
        size = np.zeros(end-start,dtype=int)
        rng = np.random.default_rng(27011+fold["fold"])
        groups = [clusters(v,factors) for v in vol]
        history = np.concatenate([design(x[j*96:j*96+1],groups[j-1],factors)
                                  for j in range(1,len(vol))])
        for day in range(32,len(vol)):
            train = history[day-32:day-2]
            y = x[(day-31)*96:(day-1)*96:96]
            ok = np.isfinite(train).all(axis=2)&np.isfinite(y)
            z = np.where(ok[:,:,None],train,0.).astype(float)
            gram = np.einsum("tni,tnj->nij",z,z)+np.eye(4)*1e-8
            rhs = np.einsum("tni,tn->ni",z,np.where(ok,y,0.))
            beta = np.linalg.solve(gram,rhs[...,None])[...,0]
            actual = x[day*96:(day+1)*96]
            residual = actual-np.einsum("tni,ni->tn",design(actual,groups[day-1],factors),beta)
            valid = np.isfinite(residual)&(ok.sum(axis=0)>=20)
            loc = slice((day-32)*96,(day-31)*96)
            size[loc] = valid.sum(axis=1)
            for k,score in enumerate((actual,residual,-actual,-residual,rng.random(actual.shape))):
                selected = np.argmax(np.where(valid,score,-np.inf),axis=1)
                leaders[loc,k] = np.where(valid.any(axis=1),selected,-1)
        returns = np.full((len(leaders),5,9),np.nan,dtype=np.float32)
        for sid in np.unique(leaders):
            if sid<0:
                continue
            rows,cols = np.where(leaders==sid)
            a = shards[sid]
            idx = np.searchsorted(a[:,0],(rows+start).astype(np.float32))
            assert np.all(a[idx,0]==rows+start)
            returns[rows,cols] = a[idx,9:]
        tmp = target.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez_compressed(f,leaders=leaders,returns=returns,size=size,start=start)
        os.replace(tmp,target)
        print(target.name,int(size.sum()),flush=True)
