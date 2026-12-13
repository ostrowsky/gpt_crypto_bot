"""Offline E4S. No live execution."""
import csv
import json
import numpy as np
from exp01_e4 import ROOT as OLD, OUT, features, fit, bar
from exp01_next_replay import SYMBOLS

ROOT = OUT/"seven"
HOURS = (48,60,72,96,120,168)


def regime(cl):
    return cl[-1]/cl[0]-1,np.std(np.diff(np.log(cl)))


def outside(start):
    return start+14*86400<=1609459200 or start>=1640995200


def cutoff(i):
    return i//10*10


def prepare(worker,total):
    ROOT.mkdir(exist_ok=True)
    btc = SYMBOLS.index("BTCUSDT")
    for i in range(worker,185,total):
        with np.load(OLD/f"{i:03}.npz") as p:
            origin,ids = int(p["origin"]),p["ids"]
            a = np.full((96,2016,4),np.nan)
            a[:,:576] = p["a"]
        src = json.loads((OUT/"E4"/f"{i:03}.json").read_text())
        assert src["origin"]==origin and src["leaders"][:96]==ids.tolist()
        peers = iter(src["peers"])
        x = np.full((96,9),np.nan)
        for j,sid in enumerate(ids):
            if sid<0:
                continue
            peer = next(peers)
            tick = origin*3+j*36
            if j<56:
                for t in range(576,2016):
                    row = bar(int(sid),tick+1+t)
                    if row is not None:
                        a[j,t] = row
            def close(sym,lag):
                r = bar(sym,tick-1-lag)
                return np.nan if r is None else r[3]
            x[j,:2] = regime(np.array([close(btc,k) for k in range(288,-1,-12)]))
            for col,sym in enumerate((int(sid),peer,btc)):
                for offset,k in enumerate((3,12)):
                    x[j,2+col*2+offset] = close(sym,0)/close(sym,k)-1
            x[j,8] = tick%288/288
        np.savez_compressed(ROOT/f"{i:03}.npz",a=a,x=x,ids=ids,origin=origin)
        if i%40==worker:
            print(i,flush=True)


def exit_at(a,k):
    op,hi,lo,cl = a.T
    stops = np.maximum.accumulate(np.r_[op[0],hi[:-1]])*(1-k/100)
    hit = np.flatnonzero((lo<=stops)|~np.isfinite(op))
    if not len(hit):
        return len(a)-1,float(cl[-1])
    t = int(hit[0])
    return t,float(min(op[t],stops[t])) if np.isfinite(op[t]) else np.nan


def continue_rows(a):
    f = features(a)[:-1]
    end,price = exit_at(a,8)
    ticks = np.arange(len(f))*12+13
    return f,np.where(ticks<end,price/a[ticks,0]-1,np.nan)


def port(ids,a,c,slots=1,h=48,k=8,mask=None,early=None,capital=100.,peak=None):
    equity = np.full(4032,float(capital))
    trades = []
    active = {}
    stopped = False
    missing = 0
    peak = capital if peak is None else peak
    checked = 0
    def gate(end):
        nonlocal peak,checked,stopped
        v = equity[checked:end]
        if len(v):
            peaks = np.maximum.accumulate(np.maximum(peak,v))
            stopped |= bool(np.any((peaks-v>=1)|(v<=capital-1)))
            peak = float(peaks[-1])
        checked = end
    for j,sid in enumerate(ids):
        if sid<0 or (mask is not None and not mask[j]):
            continue
        t = 36*j+1
        gate(t)
        if stopped:
            break
        active = {s:e for s,e in active.items() if e>t}
        if len(active)>=slots or sid in active:
            continue
        path = a[j,:12*h]
        op = float(path[0,0])
        if not np.isfinite(op):
            missing += 1
            continue
        qty = int(30/slots/op*1e12)/1e12
        debit = qty*op
        fee = debit*c/20000
        if debit<5 or capital<30.1:
            continue
        u,price = exit_at(path,k)
        if early is not None and early[j]<=u:
            u = int(early[j])
            price = float(path[u,0])
        if not np.isfinite(price):
            return dict(net=None,unknown=t+u,trades=trades,missing=missing,
                        daily=equity[287:t+u:288].tolist())
        end = t+u+1
        assert end<=4032
        active[int(sid)] = end
        equity[t:end-1] += qty*path[:u,3]-debit-fee
        profit = qty*(price-op)-2*fee
        equity[end-1:] += profit
        trades.append([int(sid),t,end,op,price,qty,2*fee,profit])
    gate(4032)
    net = float(equity[-1]-capital)
    assert abs(net-sum(r[-1] for r in trades))<1e-7
    return dict(net=net,stopped=stopped,peak=peak,missing=missing,
                trades=trades,daily=equity[287::288].tolist())


def inputs(i):
    with np.load(ROOT/f"{i:03}.npz") as p:
        return int(p["origin"]),p["ids"],p["a"],p["x"]


def stages():
    for i in range(185):
        origin,ids,a,x = inputs(i)
        old = json.loads((OLD/f"{i:03}.json").read_text())
        records = {}
        for c in (22,44):
            def add(name,**kw):
                records[f"{name}/{c}"] = port(ids,a,c,**kw)
            for h in HOURS:
                for k in range(8,12):
                    add(f"S1-{h}-{k}",mask=np.arange(96)<56,h=h,k=k)
            add("base")
            ref = old["records"][f"1/8/{c}/48"]
            check = records[f"base/{c}"]
            assert ((check["net"] is None and ref["net"] is None) or
                    abs(check["net"]-ref["net"])<1e-7), (i,c,check["net"],ref["net"])
            for name,mask in zip(("up","down","high","low"),
                                 (x[:,0]>0,x[:,0]<=0,x[:,1]>=.01,x[:,1]<.01)):
                add("S2-"+name,mask=mask)
            # S3 uses unchanged base, with calendar masks applied in the report.
            for n in range(2,6):
                add(f"S4-{n}",slots=n)
        (ROOT/f"stage{i:03}.json").write_text(json.dumps(records,allow_nan=False))


def learn():
    from catboost import CatBoostRegressor
    pool,targets = [],[]
    model = b = None
    for i in range(185):
        origin,ids,a,x = inputs(i)
        if cutoff(i)==i:
            if len(pool)>=200:
                data = np.asarray(pool)
                model = CatBoostRegressor(iterations=60,depth=4,learning_rate=.05,
                    loss_function="RMSE",random_seed=27011,thread_count=2,
                    allow_writing_files=False,verbose=False)
                model.fit(data[:,:-1],data[:,-1])
            if targets:
                b = fit(np.concatenate(targets))
        score = model.predict(x) if model is not None else np.full(96,1.)
        early = np.full(96,576)
        for j in np.flatnonzero(ids>=0):
            path = a[j,:576]
            if not np.isfinite(path[0,0]):
                continue
            _,price = exit_at(path,8)
            if np.isfinite(price):
                pool.append(np.r_[x[j],price/path[0,0]-1])
            f,y = continue_rows(path)
            valid = np.isfinite(y)&np.isfinite(f).all(1)
            targets.append(np.column_stack((f[valid],y[valid])))
            if b is not None:
                hits = np.flatnonzero(f@b[:4]+b[4]<0)
                if len(hits):
                    early[j] = int(hits[0])*12+13
        records = {}
        for c in (22,44):
            records[f"S5/{c}"] = port(ids,a,c,mask=score>c/10000)
        for c in (22,44):
            records[f"S6/{c}"] = port(ids,a,c,early=early)
        (ROOT/f"ml{i:03}.json").write_text(json.dumps(dict(records=records,
            cutoff=cutoff(i),cat=model is not None,ridge=b is not None,
            score=score.tolist(),early=early.tolist()),allow_nan=False))


def save(name,header,rows):
    with (ROOT/name).open("w",newline="") as stream:
        w = csv.writer(stream)
        w.writerow(header.split())
        w.writerows(rows)


def report():
    from collections import defaultdict
    from datetime import datetime,timezone
    data = defaultdict(list)
    starts = []
    for i in range(185):
        origin,ids,a,x = inputs(i)
        starts.append(origin*900)
        ml = json.loads((ROOT/f"ml{i:03}.json").read_text())
        records = json.loads((ROOT/f"stage{i:03}.json").read_text())|ml["records"]
        for key,r in records.items():
            data[key].append(r)
    assert np.all(np.diff(starts)==14*86400)
    draws = np.random.default_rng(27011).integers(185,size=(10000,47))
    draws = ((draws[:,:,None]+np.arange(4))%185).reshape(10000,-1)[:,:185]
    counts = np.array([np.bincount(row,minlength=185) for row in draws],float)
    rows = []
    for key,rs in data.items():
        name,c = key.split("/")
        ref = ("S1-48-8" if name.startswith("S1") else "base")+"/"+c
        masks = {name:np.ones(185,bool)}
        if name=="base":
            masks["S3-start"] = np.array([datetime.fromtimestamp(s,timezone.utc).year!=2021 for s in starts])
            masks["S3-strict"] = np.array([outside(s) for s in starts])
        for label,mask in masks.items():
            v = np.array([r["net"] for r in rs],float)
            v[~mask] = np.nan
            delta = v-np.array([r["net"] for r in data[ref]],float)
            a = np.sort(v[np.isfinite(v)])
            def interval(z):
                return np.percentile((counts@np.nan_to_num(z))/(counts@np.isfinite(z).astype(float)),[2.5,97.5])
            rows.append([label,c,sum(mask),len(a),sum(mask)-len(a),sum(a>0),a.mean(),
                         np.median(a),a[:-3].mean(),*interval(v),sum(np.isfinite(delta)),
                         np.nanmean(delta),*interval(delta),
                         sum(len(r["trades"]) for r,ok in zip(rs,np.isfinite(v)) if ok)])
    save("summary.csv","name cost eligible known unknown wins mean median without_top3 lo hi pairs delta delta_lo delta_hi trades",rows)
    daily = []
    for c in (22,44):
        for reset in (False,True):
            cash = peak = 100.
            stopped = False
            for i,start in enumerate(starts):
                origin,ids,a,x = inputs(i)
                if reset:
                    stopped,peak = False,cash
                r = port([] if stopped else ids,a,c,capital=cash,peak=peak)
                for day,balance in enumerate(r["daily"]):
                    date = datetime.fromtimestamp(start+day*86400,timezone.utc).date()
                    daily.append([c,int(reset),date,balance,balance-cash,
                                  sum(t[1]//288==day for t in r["trades"])])
                    cash = balance
                if r["net"] is None:
                    print("incomplete",c,reset,i,r["unknown"])
                    break
                stopped,peak = latched(stopped,r),r["peak"]
    save("daily.csv","cost block_reset date equity pnl entries",daily)


def terminal(r):
    if r["net"] is None:
        return "gap"
    return "halt" if r["stopped"] else "end"


def rolling():
    rows = []
    for i in range(185):
        base = json.loads((ROOT/f"stage{i:03}.json").read_text())
        ml = json.loads((ROOT/f"ml{i:03}.json").read_text())
        for c in (22,44):
            for key in ("base","S5"):
                r = (base if key=="base" else ml["records"])[f"{key}/{c}"]
                j = i
                n = len(r["trades"])
                while terminal(r)=="end" and j<184:
                    j += 1
                    _,ids,a,x = inputs(j)
                    mask = None
                    if key=="S5":
                        scores = json.loads((ROOT/f"ml{j:03}.json").read_text())["score"]
                        mask = np.array(scores)>c/10000
                    r = port(ids,a,c,capital=r["daily"][-1],peak=r["peak"],mask=mask)
                    n += len(r["trades"])
                net = None if r["net"] is None else r["daily"][-1]-100
                rows.append([i,key,c,j,terminal(r),n,net])
    save("rolling.csv","start strategy cost last_block status closed net",rows)


def latched(previous,current):
    return previous or current["stopped"]
