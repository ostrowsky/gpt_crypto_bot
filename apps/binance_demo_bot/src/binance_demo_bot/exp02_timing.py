"""EXP-02.4 offline timing sensitivity."""
import hashlib
import json
from itertools import product
from functools import lru_cache
import numpy as np
import exp02_execution as ex
from exp01_early import load_pair, STEP, neighbors
from exp02_controls import pick, BTC, regime
from exp02_costs import digest

ROOT = ex.ROOT/"timing"
START = 1572566400//300
N = 185*112
GRID = tuple(product(range(0,36,6),range(1,7),(22,35)))


def ends(a):
    t = a[:,0].astype(np.int64)//STEP
    i = np.flatnonzero((t+1)%6==0)
    i = i[i>=287]
    return i[(t[i]-t[i-287]==287)&(a[i,5]+a[i-1,5]+a[i-2,5]>0)]


def returns(a):
    i = ends(a)
    return a[i,0].astype(np.int64)//STEP+1,a[i,4]/a[i-35,1]-1


def build(worker,total):
    ROOT.mkdir(exist_ok=True)
    for sid in range(worker,len(ex.SYMBOLS),total):
        name = hashlib.sha256(ex.SYMBOLS[sid].encode()).hexdigest()
        a = load_pair(ex.SOURCE,ex.SOURCE/"daily-index"/(name+".json"),with_flow=True)
        t,r = returns(a)
        i = ends(a)
        u = (t-START)//6+1440
        valid = (u>=0)&(u<(N+240)*6)
        idx = i[valid]
        np.savez(ROOT/f"s{sid}.npz",u=u[valid].astype(np.int32),r=r[valid],
                 x=a[idx,None,4]/a[idx[:,None]-[3,12],4]-1)
        if sid==BTC:
            np.save(ROOT/"btc.npy",a[:,[0,4]])
        if sid%100==worker:
            print(sid,flush=True)



def allowed(t,end):
    return t+577<=end


def simulate(ids,shift,delay,lookup,carry,origin=START,initial=100.):
    task = portfolio(ids,shift,delay,carry,origin,initial)
    try:
        j = next(task)
        while True:
            j = task.send(lookup(j))
    except StopIteration as done:
        return done.value


def portfolio(ids,shift,delay,carry,origin=START,initial=100.,step=36,minimums=None):
    length = len(ids)*step
    gate = ex.Gate("day3",initial)
    equity = np.empty(length)
    orders = []
    last = busy = 0
    cash = initial
    unknown = None
    for j in np.flatnonzero(ids>=0).tolist():
        decision = j*step+shift
        t = decision+delay
        if decision<busy or (not carry and decision%4032>=3456) or not allowed(t,length):
            continue
        equity[busy:decision] = cash
        gate.advance(origin+last,equity[last:decision])
        last = decision
        minimum = 30.1 if minimums is None else minimums[j]
        if gate.blocked or cash<minimum:
            continue
        result = yield j
        orders.append(dict(j=j,symbol=ex.SYMBOLS[ids[j]],entry=t,
                           **{k:v for k,v in result.items() if k!="marks"}))
        equity[decision:t] = cash
        busy = t+len(result["marks"])
        assert busy<=length
        equity[t:busy] = cash+np.array(result["marks"])
        if result["net"] is None:
            unknown = busy
            break
        cash += result["net"]
    equity[busy:] = cash
    end = length if unknown is None else unknown
    net = cash-initial if unknown is None else None
    if net is not None:
        assert abs(sum(o["net"] for o in orders)-net)<1e-7
    return dict(net=net,orders=orders,unknown=unknown,count=len(orders),
                daily=equity[287:end:288].tolist())


def construct():
    # Map each timestamp to a row ordered by phase, then by time.
    shape = (6,N+240,len(ex.SYMBOLS))
    ret = np.full(shape,np.nan)
    for sid in range(shape[2]):
        with np.load(ROOT/f"s{sid}.npz") as f:
            u = f["u"]
            ret[u%6,u//6,sid] = f["r"]
    np.testing.assert_equal(ret[0],np.load(ex.ROOT/"controls"/"returns.npy"))
    ids = np.full((6,N),-1)
    peers = ids.copy()
    for phase in range(6):
        for i in range(185):
            j = i*112
            a = ret[phase,j:j+352]
            peer,corr = neighbors(a[:240])
            selected = pick(a[240:],peer,corr)
            ids[phase,j:j+112] = selected
            peers[phase,j:j+112] = np.where(selected>=0,peer[selected],-1)
        print("phase",phase,flush=True)
    del ret
    x = np.full((6,N,9),np.nan)
    for sid in range(shape[2]):
        with np.load(ROOT/f"s{sid}.npz") as f:
            u = f["u"]
            pair = np.full(((N+240)*6,2),np.nan)
            pair[u] = f["x"]
        for k,arr in ((2,ids),(4,peers)):
            p,j = np.where(arr==sid)
            x[p,j,k:k+2] = pair[(j+240)*6+p]
    btc = np.load(ROOT/"btc.npy")
    stamps = btc[:,0].astype(np.int64)//STEP
    cl = np.full(START+N*36-stamps[0],np.nan)
    ok = stamps<START+N*36
    cl[stamps[ok]-stamps[0]] = btc[ok,1]
    for p,j in zip(*np.where(ids>=0)):
        tick = START+j*36+p*6
        h = tick-stamps[0]
        assert h>=289
        x[p,j,:2] = regime(cl[h-289:h:12])
        x[p,j,6:8] = cl[h-1]/cl[[h-4,h-13]]-1
        x[p,j,8] = tick%288/288
    np.savez(ROOT/"panel.npz",ids=ids,peers=peers,x=x)


def score():
    with np.load(ROOT/"panel.npz") as panel:
        ids,x = panel["ids"],panel["x"]
    pool = np.load(ex.old.ROOT/"pool.npy")
    scores = np.ones_like(ids,float)
    for i in range(185):
        origin,base,_,old_x = ex.old.inputs(i)
        assert origin*3==START+4032*i
        j = i*112
        np.testing.assert_equal(ids[0,j:j+96],base)
        np.testing.assert_allclose(x[0,j:j+96],old_x,atol=1e-12)
        if i%10==0:
            train = pool[pool[:,0]<origin*3]
            models = ex.old.fit(train) if len(train)>=200 else None
        pred = np.ones((3,6,112))
        if models:
            pred = ex.old.predict(models,x[:,j:j+112].reshape(-1,9)).reshape(3,6,112)
        with np.load(ex.old.ROOT/f"{i:03}.npz") as f:
            np.testing.assert_allclose(pred[:,0,:96],f["p"],atol=1e-6)
            pred[:,0,:96] = f["p"]
        scores[:,j:j+112] = pred.mean(0)
    np.save(ROOT/"scores.npy",scores)



def verify(i,threshold,strict,cont):
    ref = json.loads((ex.ROOT/"costs"/f"{i:03}.json").read_text())["logs"]
    assert strict==ref[f"{threshold}/22/strict"],(i,threshold,"strict")
    prior = ref[f"{threshold}/22/continuous"]
    base = 4032*i
    orders = [dict(o,j=o["j"]-112*i,entry=o["entry"]-base) for o in cont["orders"]
              if base<=o["entry"]<base+4032]
    assert orders==prior["orders"] and cont["daily"][14*i:14*i+14]==prior["daily"],(i,threshold)


def phase_run(phase):
    import heapq
    with np.load(ROOT/"panel.npz") as f:
        ids = f["ids"][phase]
    scores = np.load(ROOT/"scores.npy")[phase]
    shift = phase*6
    queue,results = [],{}
    checks = {}

    def advance(key,task,offset,reply=None):
        try:
            j = task.send(reply)
            heapq.heappush(queue,(j+offset,key,task,offset))
        except StopIteration as done:
            results[key] = done.value

    for delay,threshold in product(range(1,7),(22,35)):
        selected = np.where(scores>threshold/10000,ids,-1)
        selected[-16:] = -1
        for mode in ("carry","fixed"):
            advance((delay,threshold,mode,-1),portfolio(selected,shift,delay,mode=="carry"),0)
        for i in range(185):
            a = selected[i*112:i*112+112]
            advance((delay,threshold,"strict",i),portfolio(a,shift,delay,False,START+i*4032),i*112)

    previous = -1
    while queue:
        j,key,task,offset = heapq.heappop(queue)
        delay,_,mode,_ = key
        if j!=previous:
            assert j>previous
            previous = j
            tick = 36*j+shift
            path = ex.bars(ids[j],START+tick, min(612,N*36-tick))
            checks[j] = hashlib.sha256(path.tobytes()).hexdigest()
            cache = {}
        resume = mode!="strict"
        end = (offset+112)*36 if not resume else N*36
        if (delay,resume) not in cache:
            n = end-tick
            segment = path[delay:n]
            r = ex.trade(segment,"C",resume)
            if r["net"] is None and len(r["marks"])==len(segment) and n>len(path):
                extended = ex.bars(ids[j],START+tick,min(n,4032))
                while True:
                    r = ex.trade(extended[delay:],"C",resume)
                    if r["net"] is not None or len(r["marks"])<len(extended)-delay or len(extended)==n:
                        break
                    extended = ex.bars(ids[j],START+tick,min(n,len(extended)*2))
                checks[f"{j}/{delay}/{mode}"] = hashlib.sha256(extended.tobytes()).hexdigest()
            cache[delay,resume] = r
        advance(key,task,offset,cache[delay,resume])
    for d,t in product(range(1,7),(22,35)):
        strict = [results[d,t,"strict",i] for i in range(185)]
        fixed = results[d,t,"fixed",-1]
        if phase==0 and d==1:
            for i,r in enumerate(strict):
                verify(i,t,r,fixed)
        record = dict(strict=strict,fixed=fixed,carry=results[d,t,"carry",-1])
        (ROOT/f"run-{phase}-{d}-{t}.json").write_text(json.dumps(record,allow_nan=False))
    (ROOT/f"bars-{phase}.json").write_text(json.dumps(checks))
    print("done",phase,flush=True)


def replay(worker,total):
    ex.archive = lru_cache(250)(ex.archive.__wrapped__)
    for phase in range(worker,6,total):
        phase_run(phase)



def delta(current,reference):
    return None if current is None or reference is None else current-reference


def report():
    data = {}
    windows = []
    for shift,d,t in GRID:
        r = json.loads((ROOT/f"run-{shift//6}-{d}-{t}.json").read_text())
        data[shift,d,t] = r
        assert len(r["strict"])==185
        for i,item in enumerate(r["strict"]):
            windows.append([i,ex.date(START+4032*i),shift*5,d*5,t,item["net"],item["unknown"]])
        for item in [*r["strict"],r["fixed"],r["carry"]]:
            if item["net"] is None:
                continue
            flow = 0.
            for o in item["orders"]:
                assert o["entry"]==o["j"]*36+shift+d
                for _,p,z,fee,_ in o["fills"]:
                    assert abs(fee-abs(p*z)*.0011)<1e-9
                    flow -= p*z+fee
            assert abs(flow-item["net"])<1e-6
    a = np.array([[v["net"] for v in r["strict"]] for r in data.values()],float)
    known = np.isfinite(a).all(0)
    assert known.any()
    rows = []
    for k,((shift,d,t),r) in enumerate(data.items()):
        for mode in ("fixed","carry"):
            q = r[mode]
            path = np.array([100.]+q["daily"])
            net = q["net"]
            if net is not None:
                assert len(path)==2591 and abs(path[-1]-100-net)<1e-7
            orders = q["orders"]
            rows.append([shift*5,d*5,t,mode,np.isfinite(a[k]).sum(),known.sum(),
                         a[k,known].mean(),np.median(a[k,known]),len(path)-1 if net is not None else None,net,
                         net/2590 if net is not None else None,
                         100*np.max(1-path/np.maximum.accumulate(path)) if net is not None else None,
                         sum(o["bought"]>0 and o["net"] is not None for o in orders),
                         sum(o["gaps"]>0 for o in orders),
                         sum(o["j"]%112>=96 and o["bought"]>0 for o in orders),
                         orders[-1]["symbol"] if net is None else None,
                         delta(net,r["fixed"]["net"]) if mode=="carry" else None])
    def save(name,header,values):
        import csv
        with (ROOT/name).open("w",newline="") as f:
            w = csv.writer(f)
            w.writerow(header.split())
            w.writerows(values)
    save("windows.csv","block date shift delay threshold strict unknown",windows)
    save("summary.csv","shift delay threshold mode known common mean median days net daily observed_dd_pct closed gaps late_entries unresolved carry_minus_fixed",rows)
    print("common",known.sum())
    for mode,t in product(("fixed","carry"),(22,35)):
        group = [r for r in rows if r[3]==mode and r[2]==t]
        net = np.array([r[9] for r in group],float)
        print(mode,t,"full",np.isfinite(net).sum(),"positive",sum(net>0),
              "median",np.nanmedian(net),"strict median",np.median([r[6] for r in group]))
        print(net.reshape(6,6).round(2))
    files = sorted(p for p in ROOT.iterdir() if p.suffix in (".npz",".npy",".csv",".json"))
    (ROOT/"sha256.txt").write_text("".join(digest(p)+"  "+p.name+"\n" for p in files))
