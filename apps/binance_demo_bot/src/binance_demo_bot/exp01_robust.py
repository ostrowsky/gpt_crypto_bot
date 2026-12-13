"""E4C offline tests and frozen estimators."""
import json
import sys
import numpy as np
from exp01_risk import ROOT as PRIOR, OLD, inputs, exit_at, Gate, run_block, path_exit
from exp01_boost import save as unused_save

ROOT = PRIOR.parent/"robust"
DAYS = (30,90,180,365,730)
MODELS = ("cat","light","xgb")


def weights(errors):
    if not errors:
        return np.ones(3)/3
    w = 1/np.maximum(np.mean(errors[-10:],axis=0),1e-6)
    return w/w.sum()


def accept(p,c,name):
    if name.startswith("vote"):
        return (p>c/10000).sum(0)>=int(name[-1])
    ok = p.mean(0)>c/10000
    if name.startswith("sd"):
        ok &= p.std(0)<=int(name[2:])/10000
    return ok


def recent(t,now,days):
    t = np.asarray(t)
    return (t>=now-days*288)&(t<now)


def allocation(value,peak,pct):
    return 15 if value<=peak*(1-pct/100) else 30


def timely(t,now):
    return t<=now<t+300


def fit(d):
    sys.path.insert(0,str(PRIOR/"deps"))
    import lightgbm as lgb
    import xgboost as xgb
    from catboost import CatBoostRegressor
    x,y = d[:,1:-1],d[:,-1]
    cat = CatBoostRegressor(iterations=60,depth=4,learning_rate=.05,
        random_seed=27011,thread_count=2,allow_writing_files=False,verbose=False)
    cat.fit(x,y)
    light = lgb.train(dict(objective="regression",max_depth=4,num_leaves=16,
        learning_rate=.05,num_threads=2,verbosity=-1,seed=27011),
        lgb.Dataset(x,label=y),num_boost_round=60)
    booster = xgb.train(dict(objective="reg:squarederror",max_depth=4,
        eta=.05,nthread=2,seed=27011),xgb.DMatrix(x,label=y,nthread=2),60)
    return cat,light,booster


def predict(models,x):
    import xgboost as xgb
    cat,light,booster = models
    return np.array([cat.predict(x),light.predict(x,num_threads=2),
                     booster.predict(xgb.DMatrix(x,nthread=2))])


def train():
    ROOT.mkdir(exist_ok=True)
    pool,errors,models = [],[],{}
    for i in range(185):
        origin,ids,a,x = inputs(i)
        with np.load(PRIOR/f"{i:03}.npz") as f:
            p = np.array([f[k] for k in MODELS])
        trained = json.loads((OLD/f"ml{i:03}.json").read_text())["cat"]
        if i%10==0 and trained:
            d = np.array(pool)
            for days in DAYS:
                rows = d[recent(d[:,0],origin*3,days)]
                models[days] = fit(rows) if len(rows)>=50 else None
        scores = {str(k):predict(models[k],x) if models.get(k) else p for k in DAYS}
        np.savez(ROOT/f"{i:03}.npz",p=p,w=weights(errors),trained=trained,
                 fitted=[models.get(k) is not None for k in DAYS],**scores)
        err = []
        for j in np.flatnonzero(ids>=0):
            path = a[j,:576]
            u,price = exit_at(path,8)
            if np.isfinite(price):
                y = price/path[0,0]-1
                pool.append(np.r_[origin*3+j*36+1+u,x[j],y])
                if trained:
                    err.append(abs(p[:,j]-y))
        if err:
            errors.append(np.mean(err,axis=0))
    np.save(ROOT/"pool.npy",np.array(pool))


def policies(f,c):
    p = f["p"]
    ok = accept(p,c,"base")
    yield "base",ok,48,8,0
    yield "weighted",f["w"]@p>c/10000,48,8,0
    for name in ("vote2","vote3","sd25","sd50","sd100"):
        yield name,accept(p,c,name),48,8,0
    for h in (12,24,36,48):
        for k in (4,6,8,10,12):
            if (h,k)!=(48,8):
                yield f"h{h}s{k}",ok,h,k,0
    for days in DAYS:
        yield f"win{days}",accept(f[str(days)],c,"base"),48,8,0
    for pct in (5,10,15):
        yield f"half{pct}",ok,48,8,pct


def run(c):
    states = {}
    for i in range(185):
        origin,ids,a,x = inputs(i)
        with np.load(ROOT/f"{i:03}.npz") as f:
            data = dict(f)
        logs = {}
        for name,mask,h,k,pct in policies(data,c):
            def block(day,cash,peak,mode):
                chosen = np.where(mask,ids,-1)
                chosen[:day*8] = -1
                def scale(v,p):
                    return allocation(v,max(peak,p),pct)
                return run_block((origin,chosen,a,x,{}),"day3",c,Gate("day3",cash),
                                 cash,mode,hours=h,trail=k,scale=scale if pct else None)
            logs[name] = block(0,100.,100.,False)
            for stamp in (0,1640995200,1704067200):
                day = max(0,(stamp-origin*900)//86400)
                if day>=14:
                    continue
                tag = f"{name}/{stamp}"
                cash,peak,strict = states.get(tag,(100.,100.,True))
                r = block(day,cash,peak,"loss")
                assert r["net"] is not None
                if strict and r["gaps"]:
                    strict = False
                    gap = block(day,cash,peak,False)
                    assert gap["net"] is None
                    logs[tag+"/gap"] = gap["unknown"]
                logs[tag] = [r["daily"][day:],r["gaps"],sum(t[4]==0 for t in r["trades"])]
                states[tag] = r["daily"][-1],max(peak,max(r["daily"])),strict
        prev = json.loads((PRIOR.parent/"boost"/f"{c}-{i:03}.json").read_text())["blocks"]
        assert logs["base"]==prev["mean3"]
        for stamp in (0,1640995200,1704067200):
            if f"base/{stamp}" in logs:
                assert logs[f"base/{stamp}"][0]==prev[f"mean3/{stamp}/loss"][0]
        (ROOT/f"{c}-{i:03}.json").write_text(json.dumps(logs,allow_nan=False))
        if i%40==0:
            print(i,flush=True)


def report():
    import csv
    from collections import defaultdict
    draws = np.random.default_rng(27011).integers(185,size=(10000,47))
    draws = ((draws[:,:,None]+np.arange(4))%185).reshape(10000,-1)[:,:185]
    summary,paths = [],[]
    for c in (22,44):
        items = defaultdict(list)
        gaps = {}
        for i in range(185):
            for key,r in json.loads((ROOT/f"{c}-{i:03}.json").read_text()).items():
                if key.endswith("/gap"):
                    gaps[key[:-4]] = (i,r)
                else:
                    items[key].append(r)
        base = np.array([v["net"] for v in items["base"]],float)
        for key,rows in items.items():
            if "/" not in key:
                assert len(rows)==185
                x = np.array([v["net"] for v in rows],float)
                v = np.sort(x[np.isfinite(x)])
                d = x-base
                summary.append([key,c,len(v),185-len(v),sum(v>0),v.mean(),np.median(v),
                                v[:-3].mean(),sum(len(r["trades"]) for r in rows if r["net"] is not None),
                                sum(np.isfinite(d)),np.nanmean(d),
                                *np.percentile(np.nanmean(d[draws],axis=1),[2.5,97.5])])
                continue
            name,stamp = key.split("/")
            equity = np.array([100.]+[v for row in rows for v in row[0]])
            n = len(equity)-1
            assert n=={0:2590,1640995200:1798,1704067200:1068}[int(stamp)]
            strict = n
            if key in gaps:
                i,tick = gaps[key]
                strict = i*14+tick//288-(2590-n)
            paths.append([name,c,{0:2019,1640995200:2022,1704067200:2024}[int(stamp)],
                          n,equity[-1]-100,sum(np.diff(equity)>0),
                          100*np.max(1-equity/np.maximum.accumulate(equity)),
                          sum(r[1] for r in rows),sum(r[2] for r in rows),strict,equity[strict]-100])
    for file,header,rows in [
        ("summary","name cost known unknown wins mean median without_top3 trades pairs delta lo hi",summary),
        ("paths","name cost year days net wins dd_pct gaps writeoffs strict_days strict_net",paths)]:
        with (ROOT/f"{file}.csv").open("w",newline="") as f:
            w = csv.writer(f)
            w.writerow(header.split())
            w.writerows(rows)
