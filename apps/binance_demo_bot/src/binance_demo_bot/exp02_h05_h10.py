"""EXP-02 H05-H10. Offline only."""
import hashlib
import json
from functools import lru_cache
import numpy as np
import exp02_h01_h04 as prev
from exp02_h01_h04 import START,N,d,ex,infer

ROOT = ex.ROOT/"management"
NAMES = ("Clean35","H05","H06","H07","H08","H09","H10")


def write(name,header,rows):
    import csv
    with (ROOT/name).open("w",newline="",encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(header.split())
        for row in rows:
            w.writerow([None if isinstance(x,(float,np.floating)) and not np.isfinite(x) else x for x in row])


def prepare(worker,total):
    ROOT.mkdir(exist_ok=True)
    ex.archive = lru_cache(260)(ex.archive.__wrapped__)
    stamps = prev.checksum(d.ROOT)
    with np.load(prev.ROOT/"features.npz") as f:
        ids,js = f["ids"],f["js"]
    for i in range(worker,185,total):
        file = d.ROOT/f"{i:03}.json"
        assert prev.digest(file)==stamps[file.name]
        rows = json.loads(file.read_text())
        paths = {}
        for j in js[js//112==i]:
            row = rows[str(j)]
            n = row["bars"]
            tick = j*36+1
            length = min(910,N*36-tick)
            a = ex.bars(ids[j],START+tick,max(n,length))
            assert row["symbol"]==ex.SYMBOLS[ids[j]]
            assert hashlib.sha256(a[:n].tobytes()).hexdigest()==row["sha256"]
            paths[str(j)] = a[:length]
        np.savez(ROOT/f"bars{i:03}.npz",**paths)
        if i%30==worker:
            print(i,flush=True)



def reentry(switch,r,events):
    if events.get("changed") and r["net"] is not None and len(r["marks"])==switch+1:
        return switch+2
    return None


def stop(vol):
    return float(np.clip(vol*1.6,.04,.12)) if np.isfinite(vol) else .08


def amount(score,low,high):
    if not np.isfinite(score):
        return 30.
    return 15. if score<low else (30. if score<high else 45.)


def mature(j,cut):
    return j*36+1+864<cut*36


def expected(a,y,b):
    positive = y>0
    p = prev.predict(a,positive,b)
    med = np.nanmedian(a,axis=0)
    x = np.where(np.isfinite(a),a,med)
    scale = x.std(0)
    scale[scale<1e-10] = 1
    def design(z):
        return np.column_stack((np.ones(len(z)),(np.where(np.isfinite(z),z,med)-x.mean(0))/scale))
    train,test = design(a),design(b)
    def size(keep):
        h = train[keep]
        penalty = np.diag([0.]+[10.]*a.shape[1])
        w = np.linalg.solve(h.T@h+penalty,h.T@np.abs(y[keep]))
        return np.maximum(0,test@w)
    gain,loss = size(positive),size(~positive)
    return np.column_stack([p,gain,loss,p*gain-(1-p)*loss])


def inputs():
    stamps = prev.checksum(prev.ROOT)
    for f in ("features.npz","prob.npz","Clean35.json"):
        assert prev.digest(prev.ROOT/f)==stamps[f]
    with np.load(prev.ROOT/"features.npz") as f:
        ids,js,x,base,p = f["ids"],f["js"],f["x"],f["Clean35"],f["aux"][:,0]
    with np.load(prev.ROOT/"prob.npz") as f:
        prob,prior = f["prob"],f["prior"]
    trained = []
    for i in range(185):
        with np.load(ex.old.ROOT/f"{i:03}.npz") as f:
            trained.append(bool(f["trained"]))
    scores = np.where(np.repeat(trained,112),p,np.nan)
    vol = np.full(N,np.nan)
    vol[js] = np.exp(x[:,12])
    size = np.full((2,N),30.)
    size[0,js] = [amount(v,.005,.01) for v in scores[js]]
    size[1,js] = [amount(v,t,2*t) for v,t in zip(prob,prior)]
    return ids,js,x,base,scores,vol,size


@lru_cache(185)
def bars(i):
    with np.load(ROOT/f"bars{i:03}.npz") as data:
        return {int(k):data[k] for k in data.files}


def learn(js,x,base):
    outcomes = np.full(len(js),np.nan)
    for n,j in enumerate(js):
        path = bars(j//112)[j][:864]
        if len(path)==864:
            r = ex.trade(path,"C")
            if r["net"] is not None:
                outcomes[n] = r["net"]
    mask = base.copy()
    forecasts = np.full((len(js),4),np.nan)
    prior = np.full(len(js),np.nan)
    fits = []
    for i in range(185):
        cut = i*112
        train = mature(js,cut)&np.isfinite(outcomes)
        test = (js>=cut)&(js<cut+112)
        count = int(train.sum())
        pos = sum(outcomes[train]>0)
        enabled = count>=500 and min(pos,count-pos)>=20
        fits.append([i,cut*36,js[train][-1]*36+865 if count else None,count,pos,enabled])
        if enabled and test.any():
            forecasts[test] = expected(x[train],outcomes[train],x[test])
            prior[test] = outcomes[train].mean()
            mask[js[test]] = forecasts[test,3]>0
    write("fits.csv","block cutoff latest_maturity count wins enabled",fits)
    write("expected.csv","j net p gain loss ev prior accept",
          ([j,outcomes[k],*forecasts[k],prior[k],int(mask[j])] for k,j in enumerate(js)))
    return mask



def path(j,offset,limit,sid,**params):
    data = bars(j//112)[j]
    n = min(len(data),limit)
    while True:
        events = {}
        r = ex.trade(data[offset:n],"C",events=events,**params)
        if r["net"] is not None or n==limit or len(r["marks"])<n-offset:
            return r,events
        n = min(limit,n*4)
        data = ex.bars(sid,START+j*36+1,n)


def portfolio(name,mode,signals,inputs,start=0):
    ids,_,_,_,scores,vol,sizes = inputs
    length = 4032 if mode=="strict" else N*36
    origin = START+start*36
    gate = ex.Gate("day3",100.)
    eq = np.empty(length)
    cash,last,busy = 100.,0,0
    orders,actions = [],[]
    unknown = pending = None
    eligible = signals[start:start+length//36].copy()
    eligible[-16:] = False
    if mode!="carry":
        eligible.reshape(-1,112)[:,96:] = False
    for index in np.flatnonzero(eligible).tolist():
        j = start+index
        sid = int(ids[j])
        mark = index*36
        decision = busy if pending==index else mark
        if decision<busy or decision+578>length:
            continue
        stake = float(sizes[int(name=="H09"),j]) if name in ("H08","H09") else 30.
        eq[busy:decision] = cash
        gate.advance(origin+last,eq[last:decision])
        last = decision
        if gate.blocked or cash<stake+.1:
            continue
        t = decision+1
        offset = decision-mark
        def rival(elapsed):
            signal = t+elapsed-1
            if signal%36 or signal+580>length:
                return False
            k = signal//36
            return (eligible[k] and sid!=ids[start+k]
                    and scores[start+k]>=scores[j]+.0035)
        trail = stop(vol[j]) if name=="H06" else .08
        r,events = path(j,offset,length-mark-1,sid,reopen=mode!="strict",
                        stake=stake,trail=trail,extend=name=="H07" and t+865<=length,
                        switch_at=rival if name=="H05" else None)
        actions.append(dict(j=j,stake=stake,trail=trail,replaced=pending==index,**events))
        pending = None
        if "switch" in events and reentry(events["switch"],r,events) is not None:
            pending = (t+events["switch"]-1)//36
        orders.append(dict(j=index*6,symbol=ex.SYMBOLS[sid],entry=t,
                           **{k:v for k,v in r.items() if k!="marks"}))
        eq[decision:t] = cash
        busy = t+len(r["marks"])
        assert busy<=length
        eq[t:busy] = cash+np.asarray(r["marks"])
        if r["net"] is None:
            unknown = busy
            break
        assert abs(sum(p*z+fee for _,p,z,fee,_ in r["fills"])+r["net"])<1e-7
        cash += r["net"]
    eq[busy:] = cash
    end = length if unknown is None else unknown
    result = dict(net=cash-100 if unknown is None else None,orders=orders,unknown=unknown,
                  count=len(orders),daily=eq[287:end:288].tolist())
    return result,actions


def run():
    args = inputs()
    for name in NAMES:
        mask = learn(args[1],args[2],args[3]) if name=="H10" else args[3]
        out,log = {},{}
        for mode in ("carry","fixed"):
            out[mode],log[mode] = portfolio(name,mode,mask,args)
        strict = [portfolio(name,"strict",mask,args,i*112) for i in range(185)]
        out["strict"],log["strict"] = map(list,zip(*strict))
        if name=="Clean35":
            assert out==json.loads((prev.ROOT/"Clean35.json").read_text())
        (ROOT/(name+".json")).write_text(json.dumps(out,allow_nan=False))
        (ROOT/(name+"-actions.json")).write_text(json.dumps(log,allow_nan=False))
        print(name,out["carry"]["net"],out["fixed"]["net"],flush=True)



def report():
    import csv
    before = prev.digest(prev.ROOT/"sha256.txt")
    with (ROOT/"fits.csv").open() as f:
        fits = list(csv.DictReader(f))
    assert all(not r["latest_maturity"] or int(r["latest_maturity"])<int(r["cutoff"]) for r in fits)
    cut = int(next(r["block"] for r in fits if r["enabled"]=="True"))*14
    with (prev.ROOT/"fits.csv").open() as f:
        cut9 = int(next(r["block"] for r in csv.DictReader(f) if r["enabled"]=="True"))*14
    with (ROOT/"expected.csv").open() as f:
        estimates = np.array([[float(r[k]) for k in ("net","ev","prior","accept")]
                              for r in csv.DictReader(f) if r["net"] and r["ev"] and int(r["j"])<N-16])
    actual,ev,prior,passed = estimates.T
    write("errors.csv","n mae prior_mae rmse prior_rmse selected selected_net rejected_net",
          [[len(actual),abs(actual-ev).mean(),abs(actual-prior).mean(),
            np.sqrt(np.mean((actual-ev)**2)),np.sqrt(np.mean((actual-prior)**2)),
            int(passed.sum()),actual[passed==1].mean(),actual[passed==0].mean()]])
    years = np.array([ex.date(START+i*288)[:4] for i in range(2590)])
    totals,annual,actions,strict,carry = [],[],[],[],[]
    for name in NAMES:
        out = json.loads((ROOT/(name+".json")).read_text())
        log = json.loads((ROOT/(name+"-actions.json")).read_text())
        strict.append([v["net"] for v in out["strict"]])
        for mode in ("carry","fixed"):
            q = out[mode]
            orders = [o for o in q["orders"] if o["bought"]>0]
            turnover = sum(o["bought"] for o in orders)
            net = q["net"]
            daily = efficiency = dd = after9 = after10 = None
            if net is not None:
                path = np.array([100.]+q["daily"])
                assert len(path)==2591 and abs(path[-1]-100-net)<1e-7
                assert abs(sum(o["net"] for o in orders)-net)<1e-7
                daily = net/2590
                efficiency = net*1000/turnover if turnover else None
                dd = 100*max(1-path/np.maximum.accumulate(path))
                after9,after10 = path[-1]-path[cut9],path[-1]-path[cut]
                for y in sorted(set(years)):
                    v = np.diff(path)[years==y]
                    annual.append([name,mode,y,len(v),v.sum(),sum(v>0)])
                if mode=="carry":
                    carry.append(np.diff(path[::14]))
            totals.append([name,mode,net,daily,dd,len(orders),turnover,efficiency,
                           sum(o["gaps"]>0 for o in q["orders"]),after9,after10,
                           orders[-1]["symbol"] if net is None else None])
            logs = log[mode]
            assert len(logs)==len(q["orders"])
            actions.append([name,mode,len(logs),sum(v.get("changed",False) for v in logs),
                            sum(v["replaced"] and o["bought"]>0 for v,o in zip(logs,q["orders"])),
                            sum(v.get("extended",False) for v in logs),
                            *[sum(v["stake"]==n for v in logs) for n in (15,30,45)],
                            np.median([v["trail"] for v in logs])])
    write("annual.csv","policy mode year days net positive_days",annual)
    write("summary.csv","policy mode net daily dd orders buys per_1000 gaps after_H09 after_H10 unresolved",totals)
    write("actions.csv","policy mode orders switches replacements extensions small normal large median_stop",actions)
    arrays = {"strict":np.array(strict,float).T}
    if len(carry)==7:
        arrays["carry"] = np.array(carry).T
    tests = []
    for mode,a in arrays.items():
        assert a.shape==(185,7)
        write(mode+".csv","block start "+" ".join(NAMES),
              ([i,ex.date(START+i*4032),*row] for i,row in enumerate(a)))
        common = np.isfinite(a).all(1)
        for length in (4,2,8):
            delta = a[:,1:]-a[:,[0]]
            z = infer(delta,6,length)
            for i,name in enumerate(NAMES[1:]):
                v = delta[common,i]
                tests.append([mode,length,name,len(v),a[common,0].mean(),a[common,i+1].mean(),
                              v.mean(),sum(v>0),sum(v<0),z["raw"][i],z["adjusted"][i],z["lower"][i]])
    write("tests.csv","mode length policy n base mean delta wins losses p maxT lower",tests)
    files = sorted(f for f in ROOT.iterdir() if f.suffix in (".json",".csv",".npz"))
    (ROOT/"sha256.txt").write_text("".join(prev.digest(f)+"  "+f.name+"\n" for f in files))
    assert before==prev.digest(prev.ROOT/"sha256.txt")
    assert all(prev.digest(prev.ROOT/k)==v for k,v in prev.checksum(prev.ROOT).items())


def blocked(symbol,tick):
    from datetime import datetime,timezone
    announced = datetime(2022,6,27,8,tzinfo=timezone.utc).timestamp()//300
    halt = datetime(2022,7,4,4,tzinfo=timezone.utc).timestamp()//300
    return symbol=="RAMPUSDT" and tick>=announced and tick+577>=halt


def sensitivity():
    from exp02_inference import holm
    args = inputs()
    mask = args[3].copy()
    excluded = []
    for j in np.flatnonzero(mask):
        if blocked(ex.SYMBOLS[args[0][j]],START+j*36):
            mask[j] = False
            excluded.append(int(j))
    out = dict(excluded=excluded)
    for mode in ("fixed","carry"):
        out[mode] = portfolio("H05",mode,mask,args)[0]
    out["strict"] = [portfolio("H05","strict",mask,args,i*112)[0] for i in range(185)]
    (ROOT/"notice.json").write_text(json.dumps(out,allow_nan=False))
    print("notice",excluded,out["carry"]["net"],out["fixed"]["net"],
          sum(r["net"] is not None for r in out["strict"]),flush=True)
    complete = {}
    for name in NAMES:
        q = json.loads((ROOT/(name+".json")).read_text())["carry"]
        if q["net"] is not None:
            complete[name] = np.diff(np.r_[100.,q["daily"][13::14]])
    control = complete.pop("Clean35")
    assert len(complete)==5
    x = np.column_stack(list(complete.values()))-control[:,None]
    rows = []
    for length in (4,2,8):
        r = infer(x,5,length)
        adj = holm(np.r_[r["raw"],1.])
        for j,name in enumerate(complete):
            rows.append([name,length,x[:,j].mean(),sum(x[:,j]>0),sum(x[:,j]<0),r["raw"][j],adj[j]])
    write("carry_tests.csv","policy length delta wins losses p holm6",rows)
    write("carry_complete.csv","start Clean35 "+" ".join(complete),
          ([ex.date(START+4032*i),control[i],*[v[i] for v in complete.values()]] for i in range(185)))
    report()
