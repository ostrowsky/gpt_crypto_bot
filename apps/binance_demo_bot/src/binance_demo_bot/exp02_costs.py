"""EXP-02.3. Frozen E4 predictions, portfolio replay only."""
import csv
import hashlib
import json
from functools import lru_cache
from itertools import product
import numpy as np
import exp02_execution as ex

ROOT = ex.ROOT/"costs"
COSTS = (22,35,44,60,80)
THRESHOLDS = (*COSTS,100)
GRID = tuple(product(THRESHOLDS,COSTS))


def mask(p,threshold):
    return ex.old.accept(p,threshold,"base")


def reserve(cost):
    return max(30.1,30+30*cost/20000)


def reprice(raw,cost):
    if cost==22:
        return raw
    changes = np.zeros(len(raw["marks"]))
    fills = []
    for t,price,qty,fee,volume in raw["fills"]:
        new = abs(price*qty)*cost/20000
        changes[t] += new-fee
        fills.append([t,price,qty,new,volume])
    net = None if raw["net"] is None else float(raw["net"]-changes.sum())
    return dict(raw,fills=fills,marks=(raw["marks"]-changes.cumsum()).tolist(),net=net)


def common(a):
    return np.where(np.isfinite(a).all(1,keepdims=True),a,np.nan)


def crossings(values):
    result = []
    for j,x in enumerate(values):
        if x==0:
            result.append(str(COSTS[j]))
        elif j and x*values[j-1]<0:
            result.append(f"{COSTS[j-1]}-{COSTS[j]}")
    return result


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(name,fields,rows):
    with (ROOT/name).open("w",newline="") as f:
        w = csv.writer(f)
        w.writerow(fields.split())
        w.writerows(rows)


def block(i,balances):
    origin,ids,_,_ = ex.old.inputs(i)
    assert origin==1572566400//900+i*1344
    sources = [ex.old.ROOT/f"{i:03}.npz",ex.ROOT/f"{i:03}.npz",
               ex.ROOT/f"{i:03}.json",ex.ROOT/"controls"/f"signals{i:03}.npz"]
    with np.load(sources[0]) as p:
        scores = p["p"]
    with np.load(sources[3]) as s:
        assert origin==s["origin"]
        np.testing.assert_equal(np.where(mask(scores,22),ids,-1),s["B"])
        np.testing.assert_equal(ids,s["H"])
    with np.load(sources[1]) as f:
        data = {int(k):f[k] for k in f.files}
    baseline = json.loads(sources[2].read_text())["logs"]
    extended = {}

    @lru_cache(None)
    def raw(j,resume):
        path = data[j]
        r = ex.trade(path,"C",resume)
        if r["net"] is None and len(r["marks"])==len(path):
            if j not in extended:
                t = 36*j+1
                extended[j] = ex.bars(ids[j],origin*3+t,4032-t)
                np.testing.assert_equal(extended[j][:len(path)],path)
            r = ex.trade(extended[j],"C",resume)
        return r

    @lru_cache(None)
    def adjusted(j,resume,cost):
        return reprice(raw(j,resume),cost)

    logs = {}
    for threshold,cost in GRID:
        accepted = mask(scores,threshold)
        for resume in (False,True):
            key = f"{threshold}/{cost}/"+("continuous" if resume else "strict")
            cash = balances.get(key,100.)
            if cash is None:
                continue
            r = ex.policy(key,origin,ids,accepted,lambda j: adjusted(j,resume,cost),
                          cash,0,"C",minimum=reserve(cost))
            if threshold==cost==22:
                assert r==baseline["base/C/resume/0" if resume else "base/C/strict"]
            if resume:
                balances[key] = r["daily"][-1] if r["net"] is not None else None
            logs[key] = r
    raw.cache_clear()
    adjusted.cache_clear()
    return dict(origin=origin,inputs={str(p.name)+":"+str(k):digest(p) for k,p in enumerate(sources)},
                extra={str(j):hashlib.sha256(a.tobytes()).hexdigest() for j,a in extended.items()},
                logs=logs)


def run():
    ROOT.mkdir(exist_ok=True)
    balances = {}
    for i in range(185):
        record = block(i,balances)
        (ROOT/f"{i:03}.json").write_text(json.dumps(record,allow_nan=False))
        if i%30==0:
            print(i,flush=True)


def report():
    a = np.full((185,len(GRID)),np.nan)
    equity = [[100.] for _ in GRID]
    trades = np.zeros(len(GRID),int)
    rows = []
    for i in range(185):
        rec = json.loads((ROOT/f"{i:03}.json").read_text())
        assert rec["origin"]==1572566400//900+i*1344
        for col,(t,c) in enumerate(GRID):
            key = f"{t}/{c}/"
            r = rec["logs"][key+"strict"]
            q = rec["logs"].get(key+"continuous")
            a[i,col] = r["net"]
            for item in (r,q):
                if item and item["net"] is not None:
                    cost = flow = 0.
                    for order in item["orders"]:
                        for _,p,z,fee,_ in order["fills"]:
                            assert abs(fee-abs(p*z)*c/20000)<1e-9
                            cost += fee
                            flow -= p*z
                    assert abs(flow-cost-item["net"])<1e-7
            if q:
                path = equity[col]
                assert len(path)==1+i*14
                if q["net"] is not None:
                    assert len(q["daily"])==14 and abs(q["daily"][-1]-path[-1]-q["net"])<1e-7
                path.extend(q["daily"])
                trades[col] += sum(o["bought"]>0 and o["net"] is not None for o in q["orders"])
            rows.append([i,ex.date(rec["origin"]*3),t,c,r["net"],r["unknown"],q and q["net"],
                         q and sum(o["gaps"]>0 for o in q["orders"])])
    save("windows.csv","block date threshold cost strict unknown continuous gaps",rows)
    x = common(a)
    n = np.isfinite(x[:,0]).sum()
    assert n>0
    mean = np.nanmean(x,0)
    starts = np.random.default_rng(27011).integers(185,size=(10000,47))
    draws = ((starts[:,:,None]+np.arange(4))%185).reshape(10000,-1)[:,:185]
    summary = []
    full = []
    for j,(t,c) in enumerate(GRID):
        v = np.array(equity[j])
        days = len(v)-1
        net = v[-1]-100 if days==2590 else None
        full.append(net if net is not None else np.nan)
        dd = 100*np.max(1-v/np.maximum.accumulate(v))
        low,high = np.percentile(np.nanmean(x[:,j][draws],1),[2.5,97.5])
        summary.append([t,c,np.isfinite(a[:,j]).sum(),n,mean[j],np.nanmedian(x[:,j]),
                        low,high,days,net,None if net is None else net/days,dd,trades[j]])
    save("summary.csv","threshold cost known common mean median low high days net daily observed_dd_pct closed",summary)
    for t,u,v in zip(THRESHOLDS,mean.reshape(6,5),np.reshape(full,(6,5))):
        print(t,n,u.round(4),v.round(2),crossings(u),crossings(v))
    files = sorted(list(ROOT.glob("???.json"))+list(ROOT.glob("*.csv")))
    (ROOT/"sha256.txt").write_text("".join(digest(p)+"  "+p.name+"\n" for p in files))
