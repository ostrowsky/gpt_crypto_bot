"""Read-only replay of H04 with original scores. No training or model selection."""
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback

import catboost
import numpy as np

import exp01_rank as rank
import exp04_audit as a

OUT = a.OUT.parent/"replay"
SRC = Path(__file__).parent
SPECS = a.APP.parents[1]/"docs"/"specs"
STEP = 384


def exact(name, expected, got, start):
    if expected.shape != got.shape or expected.dtype != got.dtype:
        raise ValueError((name, start, expected.shape, got.shape, expected.dtype, got.dtype))
    if not np.array_equal(expected,got,equal_nan=True):
        bad = (expected != got) & ~(np.isnan(expected) & np.isnan(got))
        i = tuple(np.argwhere(bad)[0])
        raise ValueError((name, int(start+i[0]), list(map(int,i)), expected[i], got[i]))


def censor(x, times, end):
    y = x.copy()
    y[times[:,None]*15+5+a.H>end*15] = np.nan
    return y


def baskets(t, ids, score, labels, start, end):
    leader = np.full(end-start, -1, np.int16)
    gain = np.full((end-start,4,9),np.nan,np.float32)
    if len(t):
        loc = np.unique(t)-start
        order = np.lexsort((-score,t))
        for c,k in enumerate(rank.K):
            first, returns = rank.summarize(t,score,labels,k,order)
            leader[loc] = ids[first]
            gain[loc,c] = returns
    return leader,gain


def panel(names, checkpoint):
    shards, hashes = [],{}
    for sid, sym in enumerate(names):
        key = hashlib.sha256(sym.encode()).hexdigest()
        src = a.ROOT/"h04"/(key+".npy")
        meta = a.get(src.with_suffix(".json"))
        a.require(meta["symbol"]==sym, sym)
        a.verify(src,meta["digest"])
        hashes[sym] = meta["digest"]
        m = np.load(src,mmap_mode="r")
        a.require(m.shape==(meta["rows"],18) and m.dtype==np.float32, sym)
        ticks = m[:,0].astype(np.int32)
        a.require(np.all(np.diff(ticks)>0) and np.all(ticks == m[:,0]), sym)
        shards.append(m)
        if sid%50==0:
            checkpoint()
    return shards,hashes


def blocks(shards, fold):
    i = fold["fold"]
    d = a.DATA/str(i)
    lo,hi = [rank.tick(fold[x]) for x in ("test_from","test_end")]
    rng = np.random.default_rng(rank.SEED+i)
    with np.load(d/"ridge.npz") as z:
        mu,scale,w = z["mu"],z["scale"],z["weights"]
    models = [catboost.CatBoost().load_model(str(d/(name+".cbm"))) for name in a.METHODS[4:]]
    # One vectorised search per symbol. Preserve order on ties.
    grid = np.r_[np.arange(lo,hi,STEP),hi]
    cuts = [np.searchsorted(m[:,0],grid.astype(np.float32)) for m in shards]
    for k, (left,right) in enumerate(zip(grid,grid[1:])):
        pieces = [m[b[k]:b[k+1]] for m,b in zip(shards,cuts)]
        sizes = [len(x) for x in pieces]
        ids = np.repeat(np.arange(len(cuts),dtype=np.int16),sizes)
        block = np.concatenate(pieces)
        order = np.argsort(block[:,0],kind="stable")
        block, ids = block[order],ids[order]
        t = block[:,0].astype(int)
        x = block[:,1:9]
        scores = [rng.random(len(x)),x[:,4],x[:,3],((x-mu)/scale)@w]
        scores.extend(model.predict(x,thread_count=3) if len(t) else np.array([]) for model in models)
        yield left,right,t,ids,x,scores,censor(block[:,9:],t,hi)


def replay(shards, fold, checkpoint):
    i = fold["fold"]
    lo = rank.tick(fold["test_from"])
    folder = a.DATA/str(i)
    with np.load(folder/"test.npz") as z:
        a.require(int(z["start"])==lo, "origin")
        u, leaders, gain = z["universe"], z["leaders"], z["gain"]
    a.require(len(u)==rank.tick(fold["test_end"])-lo,"period")
    count = 0
    for left,right,t,ids,_,scores,labels in blocks(shards,fold):
        sl = slice(left-lo,right-lo)
        exact("universe",u[sl],np.bincount(t-left,minlength=right-left).astype(u.dtype),left)
        for j,score in enumerate(scores):
            who, returns = baskets(t,ids,score,labels,left,right)
            exact("leaders/"+a.METHODS[j],leaders[sl,j],who,left)
            exact("gain/"+a.METHODS[j],gain[sl,j],returns,left)
        count += len(t)
        if (left-lo)%(STEP*6)==0:
            checkpoint()
    return dict(fold=i, rows=count, grid=len(u), leader_cells=leaders.size,
                gain_cells=gain.size, known=int(np.isfinite(gain).sum()), mismatches=0)


def signature(manifest):
    return hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()


def inventory(checkpoint):
    base = a.get(a.OUT/"inputs.json")["sources"]
    a.verify(a.DATA/"symbols.json",base["symbols.json"])
    a.verify(a.ROOT/"walk-forward.json",base["walk-forward.json"])
    names = a.get(a.DATA/"symbols.json")
    a.require(names==sorted(set(names)) and len(names)==797, "catalog")
    shards, hashes = panel(names, checkpoint)
    info = dict(panel=hashes,python=sys.version,numpy=np.__version__,catboost=catboost.__version__,
                files={},symbols=base["symbols.json"],split=base["walk-forward.json"])
    for path in (Path(__file__), Path(rank.__file__), Path(a.__file__), SRC/"exp01_h04.py",
                 SPECS/"binance-demo-exp04.md",SPECS/"binance-demo-exp04-review.md"):
        info["files"][path.name] = a.sha(path)
    folds = a.get(a.ROOT/"walk-forward.json")["folds"]
    a.require(len(folds)==29,"split count")
    for f in folds:
        i = f["fold"]
        d = a.DATA/str(i)
        a.verify(d/"done.json",base[f"{i}/done.json"])
        meta = a.get(d/"done.json")
        a.require(meta["fold"]==f, "fold")
        a.verify(d/"test.npz",meta["sha256"])
        for file in ("ridge.npz","rmse.cbm","query.cbm","lambda.cbm","test.npz","done.json"):
            info["files"][f"{i}/{file}"] = a.sha(d/file)
    return shards,folds,info


def budget():
    last = time.monotonic()
    def update():
        nonlocal last
        now = time.monotonic()
        elapsed = a.clock(a.OUT/"elapsed.json",now-last)
        last = now
        return elapsed
    update()
    return update


def run():
    OUT.mkdir(exist_ok=True)
    path = OUT/"status.json"
    a.write(path,dict(status="RUNNING"))
    check = budget()
    try:
        shards,folds,info = inventory(check)
        tag = signature(info)
        a.write(OUT/"inputs.json",info)
        stats = []
        for f in folds:
            p = OUT/("fold-%02d.npz"%f["fold"])
            if a.ready(p,tag):
                with np.load(p) as z:
                    row = json.loads(str(z["row"]))
            else:
                row = replay(shards,f,check)
                a.checkpoint(p,tag,row=json.dumps(row))
            stats.append(row)
            elapsed = check()
            print(row,flush=True)
        a.write(path,dict(status="PASS",tag=tag,seconds=elapsed,folds=stats))
    except BaseException:
        a.write(path,dict(status="FAIL",trace=traceback.format_exc()))
        raise
