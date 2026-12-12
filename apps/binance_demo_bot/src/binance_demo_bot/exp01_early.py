"""EXP-01-E. Signal construction on closed bars, no forecast labels."""
import hashlib
import json
import os
import numpy as np
from exp01_h02 import load_pair, STEP
from exp01_h04 import ROOT

OUT = ROOT/"early"
BLOCK = 36*STEP


def features(a):
    t = a[:,0].astype(np.int64)
    ends = np.flatnonzero((t+STEP)%BLOCK==0)
    ends = ends[ends>=287]
    ends = ends[t[ends]-t[ends-287]==287*STEP]
    ends = ends[(a[ends,5]+a[ends-1,5]+a[ends-2,5])>0]
    out = np.full((len(ends),5),np.nan)
    for begin in range(0,len(ends),1024):
        i = ends[begin:begin+1024]
        w = a[i[:,None]+np.arange(-287,1)]
        ts,op,hi,lo,cl,q,buy = w.transpose(2,0,1)
        result = out[begin:begin+len(i)]
        result[:,0] = (ts[:,-1]+STEP)/BLOCK
        result[:,4] = cl[:,-1]/op[:,-36]-1
        current = q[:,-3:].sum(axis=1)
        previous = q[:,-6:-3].sum(axis=1)
        base = q[:,:-3].sum(axis=1)/95
        ok = (base>0)&(previous>0)&(current>=3*base)&(current>=2*previous)
        result[ok,1] = current[ok]/base[ok]
        ceiling = hi[:,-75:-3].max(axis=1)
        narrow = ceiling-lo[:,-75:-3].min(axis=1)
        prior = hi[:,:-75].max(axis=1)-lo[:,:-75].min(axis=1)
        ok = (narrow>0)&(2*narrow<=prior)&(cl[:,-1]>ceiling)
        result[ok,2] = cl[ok,-1]/ceiling[ok]-1
        valid = ((buy[:,-15:]>=0)&(buy[:,-15:]<=q[:,-15:]+1e-8)).all(axis=1)
        before = q[:,-15:-3].sum(axis=1)
        recent = buy[:,-3:].sum(axis=1)
        old = buy[:,-15:-3].sum(axis=1)
        share = recent/current
        change = share-old/np.where(before>0,before,np.nan)
        ok = valid&(old>0)&(share>=.65)&(change>=.15)&(recent>=old/2)&(np.abs(cl[:,-1]/op[:,-3]-1)<=.005)
        result[ok,3] = change[ok]
    return out


def neighbors(history):
    mask = np.isfinite(history).astype(float)
    x = np.nan_to_num(history).astype(float)
    n = mask.T@mask
    sums = x.T@mask
    var = (x*x).T@mask-sums*sums/np.maximum(n,1)
    scale = np.sqrt(np.maximum(var,0)*np.maximum(var.T,0))
    cov = x.T@x-sums*sums.T/np.maximum(n,1)
    corr = np.divide(cov,scale,out=np.full_like(n,-np.inf),where=(n>=160)&(scale>1e-12))
    np.fill_diagonal(corr,-np.inf)
    best = corr.max(axis=1)
    return np.where(best>=.6,corr.argmax(axis=1),-1),best


def spread(x,peer,corr):
    lead = x[:,peer]
    ok = (peer>=0)&(lead>=.02)&(x>=0)&(x<=.005)
    return np.where(ok,(lead-x)*np.where(peer>=0,corr,0),np.nan)


def build(worker,total):
    OUT.mkdir(exist_ok=True)
    for index in sorted((ROOT/"daily-index").glob("*.json"))[worker::total]:
        target = OUT/index.with_suffix(".npy").name
        if target.exists():
            continue
        bars = load_pair(ROOT,index,with_flow=True)
        a = features(bars)
        tmp = target.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.save(f,a)
        os.replace(tmp,target)
        with (OUT/f"worker{worker}.jsonl").open("a") as log:
            log.write(json.dumps(dict(symbol=json.loads(index.read_text())["symbol"],
                                      rows=len(a),sha=hashlib.sha256(target.read_bytes()).hexdigest()))+"\n")
