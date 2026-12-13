"""EXP-02.2: market, peer and ML controls. Offline only."""
import csv
import hashlib
import json
from functools import lru_cache
import numpy as np
import exp02_execution as ex
from exp01_early import neighbors, spread, OUT
from exp01_seven import regime

ROOT = ex.ROOT/"controls"
SEEDS = range(47211,47231)
BTC,ETH = map(ex.SYMBOLS.index,("BTCUSDT","ETHUSDT"))


def match(x,sid):
    d = np.linalg.norm(x-x[sid],axis=1)
    d[sid] = np.inf
    ids = np.argsort(d,kind="stable")[:5]
    ids = ids[np.isfinite(d[ids])]
    return ids,d[ids]


def pick(y,peer,corr):
    score = spread(y,np.where(peer==np.arange(len(peer)),-1,peer),corr)
    chosen = np.argmax(np.where(np.isfinite(score),score,-np.inf),axis=1)
    return np.where(np.isfinite(score).any(1),chosen,-1)


def residual(hist,current,b,e):
    a = np.vstack((hist,current))
    x = np.column_stack((np.ones(len(a)),a[:,b],a[:,e]))
    out = np.full_like(a,np.nan)
    for j in np.flatnonzero(np.isfinite(hist).sum(0)>=160):
        if j in (b,e):
            continue
        valid = np.isfinite(x[:len(hist)]).all(1)&np.isfinite(hist[:,j])
        if valid.sum()>=160:
            beta = np.linalg.lstsq(x[:len(hist)][valid],hist[valid,j],rcond=None)[0]
            out[:,j] = a[:,j]-x@beta
    return out


def paired(base,other):
    return np.asarray(base)-np.mean(other,axis=1)


def grid():
    ROOT.mkdir(exist_ok=True)
    start = 1572566400//10800
    shape = (185*112+240,len(ex.SYMBOLS))
    ret = np.full(shape,np.nan)
    factors = np.full((*shape,2),np.nan,dtype=np.float32)
    stamps = {r["symbol"]:r["sha"] for p in OUT.glob("worker*.jsonl")
              for r in map(json.loads,p.read_text().splitlines())}
    for sid,sym in enumerate(ex.SYMBOLS):
        name = hashlib.sha256(sym.encode()).hexdigest()
        early = OUT/(name+".npy")
        panel = ex.SOURCE/"h04"/(name+".npy")
        assert hashlib.sha256(early.read_bytes()).hexdigest()==stamps[sym]
        assert hashlib.sha256(panel.read_bytes()).hexdigest()==json.loads(panel.with_suffix(".json").read_text())["digest"]
        a = np.load(early)
        idx = a[:,0].astype(int)-start+240
        valid = (idx>=0)&(idx<len(ret))
        ret[idx[valid],sid] = a[valid,4]
        a = np.load(panel,mmap_mode="r")
        ix = a[:,0].astype(int)
        ids = ix//12-start+240
        ok = (ix%12==0)&(ids>=0)&(ids<len(ret))
        factors[ids[ok],sid,0] = a[ok,5]
        factors[ids[ok],sid,1] = np.log(np.maximum(a[ok,7],1e-9))
    np.save(ROOT/"returns.npy",ret)
    np.save(ROOT/"factors.npy",factors)


def rng(i,seed,group):
    return np.random.default_rng([seed,i,group])


def signals(i,ret,factors):
    pos = 240+i*112
    hist,y = ret[pos-240:pos],ret[pos:pos+96]
    fac = factors[pos:pos+96]
    peer,corr = neighbors(hist)
    h = pick(y,peer,corr)
    src = json.loads((OUT/"E4"/f"{i:03}.json").read_text())
    assert np.array_equal(h,src["leaders"][:96])
    assert peer[h[h>=0]].tolist()==src["peers"][:sum(h>=0)]
    with np.load(ex.old.ROOT/f"{i:03}.npz") as p:
        b = np.where(ex.old.accept(p["p"],22,"base"),h,-1)
    z = residual(hist,y,BTC,ETH)
    g = pick(z[240:],*neighbors(z[:240]))
    chosen = dict(A=np.full(96,-1),B=b,E=np.where(b>=0,peer[b],-1),G=g,H=h)
    pool = np.flatnonzero(peer>=0)
    candidates = np.full(96,-1)
    gen = rng(i,47211,4)
    for j in range(96):
        ids = pool[np.isfinite(y[j,pool])&np.isfinite(y[j,peer[pool]])]
        if len(ids):
            candidates[j] = gen.choice(ids)
    distances = np.full((96,len(SEEDS)),np.nan)
    choices = {}
    for j in np.flatnonzero(b>=0):
        x = np.where(np.isfinite(y[j,:,None]),fac[j],np.nan)
        ids,d = match(x,b[j])
        lag = np.flatnonzero((y[j]>=0)&(y[j]<=.005)&(np.arange(len(peer))!=b[j]))
        choices[j] = ids,d,lag
    for col,seed in enumerate(SEEDS):
        c,f = np.full(96,-1),np.full(96,-1)
        rc,rf = rng(i,seed,1),rng(i,seed,2)
        for j,(ids,d,lag) in choices.items():
            if len(ids):
                idx = rc.integers(len(ids))
                c[j],distances[j,col] = ids[idx],d[idx]
            if len(lag):
                f[j] = rf.choice(lag)
        perm = peer.copy()
        perm[pool] = rng(i,seed,3).permutation(peer[pool])
        chosen[f"C{seed}"],chosen[f"F{seed}"] = c,f
        chosen[f"D{seed}"] = pick(y,perm,corr)
    np.savez(ROOT/f"signals{i:03}.npz",**chosen,distances=distances,
             candidates=candidates,peer=peer,origin=src["origin"])


def select(worker,total):
    a,b = [np.load(ROOT/f"{k}.npy",mmap_mode="r") for k in ("returns","factors")]
    for i in range(worker,185,total):
        signals(i,a,b)
        if i%40==worker:
            print(i,flush=True)


def setup(i):
    with np.load(ROOT/f"signals{i:03}.npz") as f:
        ids = {k:f[k] for k in f.files if k[0] in "ABCDEFGH"}
        return int(f["origin"]),ids,f["candidates"],f["peer"]


def predict_other(i,origin,candidates,peer,models):
    if models is None:
        return candidates.copy(),np.ones(96)
    x = np.full((96,9),np.nan)
    for j in np.flatnonzero(candidates>=0):
        tick = origin*3+j*36
        btc = ex.bars(BTC,tick-289,289)[:,3]
        x[j,:2] = regime(btc[::12])
        for col,sid in enumerate((candidates[j],peer[candidates[j]],BTC)):
            closes = ex.bars(sid,tick-13,13)[:,3]
            x[j,2+col*2:4+col*2] = closes[-1]/closes[[-4,-13]]-1
        x[j,8] = tick%288/288
    scores = ex.old.predict(models,x)
    return np.where(scores.mean(0)>.0022,candidates,-1),scores.mean(0)


def strict_trade(sid,origin,t):
    r = ex.trade(ex.bars(sid,origin*3+t,600),"C")
    if r["net"] is None and len(r["marks"])==600:
        r = ex.trade(ex.bars(sid,origin*3+t,4032-t),"C")
    return r


def process(i,origin,choices,cache,capital=None):
    out = {}
    for name,ids in choices.items():
        def lookup(j):
            sid = int(ids[j])
            key = f"{sid}/{j}"
            if key not in cache:
                t = 36*j+1
                result = strict_trade(sid,origin,t)
                cache[key] = result
                if result["net"] is None:
                    result = ex.trade(ex.bars(sid,origin*3+t,4032-t),"C",True)
                    cache[key+"/resume"] = result
            if capital is not None:
                return cache.get(key+"/resume",cache[key])
            return cache[key]
        cash = 100. if capital is None else capital.get(name,100.)
        if cash is None:
            continue
        r = ex.policy(name,origin,ids,ids>=0,lookup,cash,0,"C")
        if name=="B":
            source = json.loads((ex.ROOT/f"{i:03}.json").read_text())["logs"]
            assert r==source["base/C/strict" if capital is None else "base/C/resume/0"]
        out[name] = r
        if capital is not None:
            capital[name] = r["daily"][-1] if r["net"] is not None else None
    return out


def publish(path,data):
    import gzip
    from uuid import uuid4
    tmp = path.with_suffix("."+uuid4().hex+".tmp")
    try:
        with gzip.open(tmp,"wt",compresslevel=1) as f:
            json.dump(data,f,allow_nan=False)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def replay(worker,total):
    ex.archive = lru_cache(350)(ex.archive.__wrapped__)
    pool = np.load(ex.old.ROOT/"pool.npy")
    for cut in range(worker*10,185,total*10):
        origin,_,_,_ = setup(cut)
        data = pool[pool[:,0]<origin*3]
        models = ex.old.fit(data) if len(data)>=200 else None
        for i in range(cut,min(cut+10,185)):
            origin,choices,candidates,peer = setup(i)
            if models:
                _,_,_,x = ex.old.inputs(i)
                with np.load(ex.old.ROOT/f"{i:03}.npz") as p:
                    np.testing.assert_allclose(ex.old.predict(models,x),p["p"],atol=1e-6)
            choices["I"],score = predict_other(i,origin,candidates,peer,models)
            cache = {}
            results = process(i,origin,choices,cache)
            publish(ROOT/f"cache{i:03}.gz",cache)
            record = dict(origin=origin,cut=cut,I=choices["I"].tolist(),score=score.tolist(),results=results)
            (ROOT/f"strict{i:03}.json").write_text(json.dumps(record,allow_nan=False))
        print(cut,flush=True)


def continuous():
    import gzip
    capital = {}
    for i in range(185):
        origin,choices,_,_ = setup(i)
        record = json.loads((ROOT/f"strict{i:03}.json").read_text())
        choices["I"] = np.array(record["I"])
        with gzip.open(ROOT/f"cache{i:03}.gz","rt") as f:
            cache = json.load(f)
        for key,r in list(cache.items()):
            if key.count("/")==1 and r["net"] is None and len(r["marks"])==600:
                sid,j = map(int,key.split("/"))
                cache[key] = strict_trade(sid,origin,36*j+1)
        assert process(i,origin,choices,cache)==record["results"]
        logs = process(i,origin,choices,cache,capital)
        (ROOT/f"continuous{i:03}.json").write_text(json.dumps(logs,allow_nan=False))
        if i%30==0:
            print(i,flush=True)


def save(name,header,rows):
    with (ROOT/name).open("w",newline="") as f:
        w = csv.writer(f)
        w.writerow(header.split())
        w.writerows(rows)


def report():
    rows,distances,paths = [],[],{}
    blocks = []
    for i in range(185):
        record = json.loads((ROOT/f"strict{i:03}.json").read_text())
        origin,choices,_,_ = setup(i)
        choices["I"] = np.array(record["I"])
        assert record["origin"]==origin==1572566400//900+i*1344
        with np.load(ROOT/f"signals{i:03}.npz") as f:
            distances.extend(f["distances"][choices["B"]>=0].ravel())
        logs = json.loads((ROOT/f"continuous{i:03}.json").read_text())
        results = record["results"]
        assert len(results)==66 and set(results)==set(choices)
        blocks.append(results)
        for k,r in results.items():
            path = paths.setdefault(k,[100.])
            c = logs.get(k)
            if c:
                assert len(path)==1+i*14
                path.extend(c["daily"])
            for item in (r,c):
                if item and item["net"] is not None:
                    assert abs(sum(o["net"] for o in item["orders"])-item["net"])<1e-7
                    for o in item["orders"]:
                        assert ex.SYMBOLS[choices[k][o["j"]]]==o["symbol"]
            rows.append([i,ex.date(origin*3),k,int(sum(choices[k]>=0)),r["net"],r["count"],
                         r["unknown"],c and c["net"],c and sum(o["gaps"] for o in c["orders"])])
    save("windows.csv","block date policy signals net orders unknown continuous_net gaps",rows)
    d = np.array(distances)
    print("C matches",np.isfinite(d).sum(),len(d),"median/p95",np.nanpercentile(d,[50,95]))
    summary,individual,matrix = [],[],{}
    for group in "ABCDEFGHI":
        keys = sorted(k for k in paths if k.startswith(group))
        mat = np.array([[b[k]["net"] for k in keys] for b in blocks],float)
        matrix[group] = mat
        strict = mat.mean(1)
        available = mat[np.isfinite(mat).any(1)]
        complete = []
        for k in keys:
            a = np.array(paths[k])
            net = a[-1]-100 if len(a)==2591 else None
            if net is not None:
                complete.append(net)
            individual.append([k,len(a)-1,net,100*np.max(1-a/np.maximum.accumulate(a))])
        summary.append([group,len(keys),np.isfinite(strict).sum(),np.nanmean(strict),
                        np.nanmedian(strict),len(available),np.nanmean(available,1).mean(),
                        np.isfinite(mat).sum()/mat.size,len(complete),np.mean(complete) if complete else None])
    save("paths.csv","policy days net observed_daily_drawdown_pct",individual)
    save("summary.csv","group seeds strict_n mean median available_n available_mean coverage full_paths full_mean",summary)
    starts = np.random.default_rng(27011).integers(185,size=(10000,47))
    draws = ((starts[:,:,None]+np.arange(4))%185).reshape(10000,-1)[:,:185]
    comparisons = []
    for l,r in ["B"+k for k in "ACDEFGHI"]+["HD","GH"]:
        delta = paired(matrix[l][:,0],matrix[r])
        boot = np.nanmean(delta[draws],1)
        lo,hi = np.percentile(boot,[2.5,97.5])
        comparisons.append([l+"-"+r,np.isfinite(delta).sum(),np.nanmean(delta),
                            np.nanmedian(delta),lo,hi])
    save("paired.csv","comparison n mean median low high",comparisons)
    files = sorted(p for p in ROOT.iterdir() if p.name.startswith(("strict","continuous","signals"))
                   or p.suffix in (".csv",".npy"))
    (ROOT/"sha256.txt").write_text("".join(hashlib.sha256(p.read_bytes()).hexdigest()+"  "+p.name+"\n" for p in files))
