"""Offline E4 extended exits."""
import json
import numpy as np
from exp01_fixed import OUT, bar, replay, PERIOD

ROOT = OUT/"extended"
HOURS = (6,8,10,12,16,24,36,48)
GRID = [(x,k) for x,ks in enumerate((range(3,16),range(1,6),(5,10,15),
                                     range(1,6),(0,),(0,)),1) for k in ks]


def prepare(worker,total):
    ROOT.mkdir(exist_ok=True)
    for i in range(worker,185,total):
        src = json.loads((OUT/"E4"/f"{i:03}.json").read_text())
        origin = src["origin"]
        ids = src["leaders"]
        peers = iter(src["peers"])
        a = np.full((104,576,4),np.nan)
        lead = np.full((104,48),np.nan)
        for j,sid in enumerate(ids):
            if sid<0:
                continue
            peer = next(peers)
            assert peer>=0
            start = origin*3+36*j+1
            for t in range(min(576,PERIOD*3-36*j-1)):
                row = bar(sid,start+t)
                if row is not None:
                    a[j,t] = row
            for h in range(48 if j<96 else 0):
                op = bar(peer,start+h*12)
                cl = bar(peer,start+h*12+11)
                if op is not None and cl is not None:
                    lead[j,h] = cl[3]/op[0]-1
        def fetch(sid,t):
            j = current[0]
            row = a[j,t-origin*3-36*j-1]
            return None if np.isnan(row[0]) else tuple(map(float,row))
        old = json.loads((OUT/"trail"/f"{i:03}.json").read_text())
        assert old["origin"]==origin
        for cost in (22,44):
            current = [0]
            def lookup(sid,t):
                j,offset = divmod(t-origin*3-1,36)
                if offset==0 and ids[j]==sid:
                    current[0] = j
                return fetch(sid,t)
            r = replay(ids,origin,480,cost,500,1,lookup,True)
            assert r==old["records"][f"E4/{cost}/480/500/1"]
        np.savez_compressed(ROOT/f"{i:03}.npz",origin=origin,ids=ids[:96],
                            a=a[:96],lead=lead[:96])
        if i%40==worker:
            print(i,flush=True)


def levels(a,x,k,cost):
    op = a[0,0]
    high = np.maximum.accumulate(np.r_[op,a[:-1,1]])
    stop = high*(1-(k if x==1 else 5)/100)
    if x==0:
        return np.zeros(len(a))
    if x==2:
        stop[high<op*(1+k/100)] = 0
    if x==3:
        prev = np.r_[op,a[:-1,3]]
        tr = np.maximum(a[:,1],prev)-np.minimum(a[:,2],prev)
        avg = np.convolve(tr,np.ones(12)/12,'valid')[:-1]
        stop[12:] = high[12:]*(1-np.clip(k*avg/prev[12:],.01,.15))
    if x==4:
        stop = np.maximum(stop,np.where(high>=op*(1+k/100),op*(1+cost/10000),0))
    return np.maximum.accumulate(stop)


def exit_tick(scores):
    hits = np.flatnonzero(scores<0)
    return int(hits[0])*12+13 if len(hits) else 576


def fit(rows):
    if len(rows)<1000:
        return None
    x,y = rows[:,:4],rows[:,4]
    m,s = x.mean(0),np.maximum(x.std(0),1e-8)
    z = (x-m)/s
    b = np.linalg.solve(z.T@z+100*np.eye(4),z.T@(y-y.mean()))/s
    return np.r_[b,y.mean()-m@b]


def features(a):
    hours = a.reshape(-1,12,4)
    cl = hours[:,-1,3]
    high = hours[:,:,1].max(1)
    f = np.column_stack((cl/hours[:,0,0]-1,cl/np.maximum.accumulate(high)-1,
                         cl/a[0,0]-1,high/hours[:,:,2].min(1)-1))
    f[np.maximum.accumulate(~np.isfinite(hours).all(axis=(1,2)))] = np.nan
    return f


def models():
    pool = []
    for i in range(185):
        b = fit(np.concatenate(pool) if pool else [])
        np.save(ROOT/f"coef{i:03}.npy",np.full(5,np.nan) if b is None else b)
        with np.load(ROOT/f"{i:03}.npz") as pack:
            for a in pack["a"]:
                if np.isfinite(a[0,0]):
                    f = features(a)
                    rows = np.column_stack((f[:-1],f[1:,0]))
                    pool.append(rows[np.isfinite(rows).all(1)])


def simulate(ids,origin,a,stops,ticks,h,c):
    from exp01_holds import audit
    cash = peak = 100.
    busy = missing = 0
    unknown = None
    stopped = False
    trades = []
    for j,sid in enumerate(ids):
        if stopped:
            break
        entry = origin*3+36*j+1
        if sid<0 or entry<busy:
            continue
        path = a[j,:h*12]
        op = float(path[0,0])
        if not np.isfinite(op):
            missing += 1
            continue
        qty = int(30/op*1e12)/1e12
        debit = qty*op
        fee = debit*c/20000
        if debit<5 or debit+fee>cash:
            continue
        cash -= debit+fee
        stop = stops[j][:len(path)]
        hit = np.flatnonzero((path[:,2]<=stop)|~np.isfinite(path[:,0]))
        t = min(int(hit[0]) if len(hit) else len(path)-1,ticks[j])
        if not np.isfinite(path[t,0]):
            unknown = entry+t
            break
        if t==ticks[j]:
            price = path[t,0]
        elif path[t,2]<=stop[t]:
            price = min(path[t,0],stop[t])
        else:
            price = path[t,3]
        marks = cash+path[:t+1,3]*qty
        cash = float(cash+price*qty-fee)
        marks[-1] = cash
        peaks = np.maximum.accumulate(np.maximum(peak,marks))
        stopped = bool(np.any((peaks-marks>=1)|(marks<=99)))
        peak = peaks[-1]
        busy = entry+t+1
        trades.append([int(sid),entry,busy,op,float(price),qty,2*fee,cash])
    r = dict(trades=trades,stopped=stopped,unknown=unknown,missing=missing,
             net=cash-100 if unknown is None else None)
    audit(r)
    return r


def run(worker,total):
    for i in range(worker,185,total):
        with np.load(ROOT/f"{i:03}.npz") as pack:
            origin,ids,a,lead = int(pack["origin"]),pack["ids"],pack["a"],pack["lead"]
        b = np.load(ROOT/f"coef{i:03}.npy")
        records = {}
        for x,k in [(0,0)]+GRID:
            ticks = [576]*96
            if x==5:
                ticks = [exit_tick(r) for r in lead]
            if x==6 and np.isfinite(b).all():
                ticks = [exit_tick(features(path)@b[:4]+b[4]) for path in a]
            for c in (22,44):
                stops = [levels(path,x,k,c) if sid>=0 else None for sid,path in zip(ids,a)]
                for h in HOURS:
                    r = simulate(ids,origin,a,stops,ticks,h,c)
                    records[f"{x}/{k}/{c}/{h}"] = r
                    if (x,k,h)==(1,5,8):
                        def fetch(sid,t):
                            row = bar(int(sid),t)
                            return None if row is None else tuple(map(float,row))
                        ref = replay(ids.tolist(),origin,480,c,500,1,fetch,True)
                        assert all(r[key]==ref[key] for key in r)
        (ROOT/f"{i:03}.json").write_text(json.dumps(dict(origin=origin,records=records),
                                                    allow_nan=False))
        if i%40==worker:
            print(i,flush=True)


def report():
    import csv
    from collections import defaultdict
    series = defaultdict(list)
    for i in range(185):
        ep = json.loads((ROOT/f"{i:03}.json").read_text())
        assert ep["origin"]==json.loads((OUT/"E4"/f"{i:03}.json").read_text())["origin"]
        assert len(ep["records"])==464
        for key,r in ep["records"].items():
            series[key].append(r)
    def save(file,header,rows):
        with (ROOT/file).open("w",newline="") as stream:
            w = csv.writer(stream)
            w.writerow(header.split())
            w.writerows(rows)
    nets = {key:np.array([r["net"] for r in rs],float) for key,rs in series.items()}
    summaries,labels,deltas = [],[],[]
    for key,rs in series.items():
        assert len(rs)==185
        x,k,c,h = map(int,key.split("/"))
        a = nets[key]
        v = np.sort(a[np.isfinite(a)])
        complete = [r for r in rs if r["net"] is not None]
        summaries.append([x,k,c,h,len(v),185-len(v),sum(v>0),v.mean(),np.median(v),
                          v[0],v[-1],v[:-3].mean(),sum(len(r["trades"]) for r in complete),
                          sum(r["stopped"] for r in complete),sum(r["missing"] for r in rs)])
        if x:
            refs = dict(cash=np.zeros(185),time=nets[f"0/0/{c}/{h}"])
            if (x,k)!=(1,5):
                refs["base"] = nets[f"1/5/{c}/{h}"]
            for ref,b in refs.items():
                labels.append([x,k,c,h,ref])
                deltas.append(a-b)
    save("summary.csv","phase parameter cost hours known unknown wins mean median worst best without_top3 trades stopped missing",summaries)
    assert len(deltas)==1328
    starts = np.random.default_rng(27011).integers(185,size=(50000,47))
    draws = ((starts[:,:,None]+np.arange(4))%185).reshape(50000,-1)[:,:185]
    counts = np.array([np.bincount(row,minlength=185) for row in draws],float)
    d = np.array(deltas).T
    means = np.nanmean(d,axis=0)
    lo,hi,p = np.empty((3,len(means)))
    for j in range(0,len(means),64):
        s = slice(j,j+64)
        block = d[:,s]
        boot = (counts@np.nan_to_num(block))/(counts@np.isfinite(block).astype(float))
        lo[s],hi[s] = np.percentile(boot,[2.5,97.5],axis=0)
        p[s] = (1+(boot-means[s]>=means[s]-1e-14).sum(axis=0))/50001
    order = np.argsort(p)
    adj = np.empty_like(p)
    adj[order] = np.minimum(1,np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)))
    save("paired.csv","phase parameter cost hours ref pairs delta lo hi p holm",
         [label+[np.isfinite(d[:,i]).sum(),means[i],lo[i],hi[i],p[i],adj[i]]
          for i,label in enumerate(labels)])
