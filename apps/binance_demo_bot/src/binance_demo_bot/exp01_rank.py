"""Time-separated, grouped rank evaluation for EXP-01."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from catboost import CatBoostRegressor, CatBoostRanker, Pool
from exp01_h04 import ROOT, OUT, HORIZONS

SEED = 27011
METHODS = ("random","volume","momentum","ridge","rmse","query","lambda")
K = (1,3,5,10)
DEST = ROOT/"h04-results"


def sample_mask(times, begin, end, stride):
    return (times>=begin) & (times<end-192) & ((times-SEED)%(96*stride)==0)


def summarize(times, scores, labels, k, order=None):
    if order is None:
        order = np.lexsort((-scores,times))
    starts = np.r_[0,np.flatnonzero(np.diff(times))+1]
    counts = np.diff(np.r_[starts,len(times)])
    selection = starts[counts>=k,None]+np.arange(k)
    values = np.full((len(starts),labels.shape[1]),np.nan)
    values[counts>=k] = labels[order[selection]].mean(axis=1)
    return order[starts],values


def group_relevance(t, y):
    order = np.lexsort((y,t))
    start = np.r_[0,np.flatnonzero(np.diff(t))+1]
    counts = np.diff(np.r_[start,len(t)])
    ranks = np.empty(len(y))
    ranks[order] = np.arange(len(y))-np.repeat(start,counts)
    return np.floor(5*ranks/np.repeat(counts,counts))


def fit(train, tune, folder):
    x = train[:,1:9]
    mu = x.mean(axis=0,dtype=float)
    scale = np.maximum(x.std(axis=0,dtype=float),1e-10)
    z = (x-mu)/scale
    y = np.clip(train[:,16],-3000,3000)
    weights = np.linalg.solve(z.T@z+10*np.eye(8),z.T@(y-y.mean()))
    np.savez(folder/"ridge.npz",mu=mu,scale=scale,weights=weights,intercept=y.mean())
    models = []
    for name,loss in zip(METHODS[4:],("RMSE","QueryRMSE","LambdaMart:metric=NDCG;top=10")):
        def pool(a):
            t = a[:,0].astype(int)
            target = np.clip(a[:,16],-3000,3000)
            if name=="lambda":
                target = group_relevance(t,target)
            return Pool(a[:,1:9],target,group_id=t,thread_count=3)
        cls = CatBoostRegressor if name=="rmse" else CatBoostRanker
        model = cls(iterations=80,depth=5,learning_rate=.08,loss_function=loss,
                    random_seed=SEED,thread_count=3,verbose=False,allow_writing_files=False)
        model.fit(pool(train),eval_set=pool(tune),early_stopping_rounds=12,use_best_model=True)
        model.save_model(str(folder/(name+".cbm")))
        models.append(model)
    return mu,scale,weights,models


def sample(shards, begin, end, stride):
    pieces = []
    for a in shards:
        lo,hi = np.searchsorted(a[:,0],np.array([begin,end],dtype=np.float32))
        b = a[lo:hi]
        pieces.append(b[sample_mask(b[:,0],begin,end,stride)&np.isfinite(b[:,16])])
    x = np.concatenate(pieces)
    return x[np.argsort(x[:,0],kind="stable")]


def tick(date):
    return int(np.datetime64(date[:10],"D").astype(int))*96


def evaluate(shards,fold):
    folder = DEST/str(fold["fold"])
    folder.mkdir(exist_ok=True)
    if (folder/"done.json").exists():
        return
    begin,tune,start,end = [tick(fold[k]) for k in ("train_from","tune_from","test_from","test_end")]
    training = sample(shards,begin,tune,4)
    validation = sample(shards,tune,start,1)
    mu,scale,weights,models = fit(training,validation,folder)
    rng = np.random.default_rng(SEED+fold["fold"])
    gain = np.full((end-start,7,4,9),np.nan,dtype=np.float32)
    leaders = np.full((end-start,7),-1,dtype=np.int16)
    universe = np.zeros(end-start,dtype=int)
    equal = np.full((end-start,9),np.nan)
    for left in range(start,end,96*4):
        parts = []
        ids = []
        for sid,a in enumerate(shards):
            lo,hi = np.searchsorted(a[:,0],np.array([left,min(left+96*4,end)],dtype=np.float32))
            if hi>lo:
                parts.append(a[lo:hi])
                ids.append(np.full(hi-lo,sid,dtype=np.int16))
        if not parts:
            continue
        block = np.concatenate(parts)
        order = np.argsort(block[:,0],kind="stable")
        symbols = np.concatenate(ids)[order]
        block = block[order]
        times = block[:,0].astype(int)
        unique,first,counts = np.unique(times,return_index=True,return_counts=True)
        loc = unique-start
        universe[loc] = counts
        x = block[:,1:9]
        labels = block[:,9:].copy()
        labels[times[:,None]*15+5+HORIZONS>end*15] = np.nan
        equal[loc] = np.add.reduceat(labels,first,axis=0)/counts[:,None]
        scores = [rng.random(len(x)),x[:,4],x[:,3],((x-mu)/scale)@weights]
        scores.extend(m.predict(x,thread_count=3) for m in models)
        for j,score in enumerate(scores):
            rank = np.lexsort((-score,times))
            for col,k in enumerate(K):
                chosen,result = summarize(times,score,labels,k,rank)
                gain[loc,j,col] = result
            leaders[loc,j] = symbols[chosen]
    np.savez_compressed(folder/"test.npz",gain=gain,leaders=leaders,universe=universe,equal=equal,start=start)
    report = dict(fold=fold,train=len(training),validation=len(validation),
                  train_max=int(training[-1,0]),validation_max=int(validation[-1,0]),
                  trees=[m.tree_count_ for m in models],test_groups=int((universe>0).sum()),
                  candidates=int(universe.sum()),sha256=hashlib.sha256((folder/"test.npz").read_bytes()).hexdigest())
    tmp = folder/"done.tmp"
    tmp.write_text(json.dumps(report,indent=2))
    os.replace(tmp,folder/"done.json")
    print(folder.name,report["candidates"],flush=True)


def run():
    DEST.mkdir(exist_ok=True)
    files = sorted(OUT.glob("*.json"),key=lambda p:json.loads(p.read_text())["symbol"])
    if len(files)!=797:
        raise ValueError("Incomplete panel")
    names = []
    shards = []
    for p in files:
        item = json.loads(p.read_text())
        names.append(item["symbol"])
        file = p.with_suffix(".npy")
        if hashlib.sha256(file.read_bytes()).hexdigest()!=item["digest"]:
            raise ValueError(item["symbol"])
        if item["rows"]:
            shards.append(np.load(file,mmap_mode="r"))
        else:
            shards.append(np.empty((0,18)))
    (DEST/"symbols.json").write_text(json.dumps(names))
    for fold in json.loads((ROOT/"walk-forward.json").read_text())["folds"]:
        evaluate(shards,fold)


if __name__ == "__main__":
    run()
