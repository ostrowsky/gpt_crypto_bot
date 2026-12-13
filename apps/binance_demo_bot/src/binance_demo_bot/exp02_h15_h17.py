"""H15-H17 portfolio sizing, retrospective simulation only."""
import csv
import json
import numpy as np
from exp02_h05_h10 import START,N,prev,ex,infer
import exp02_h05_h10 as m
import exp02_h11_h14 as v

ROOT = ex.ROOT/"sizing"
NAMES = ("H09","H15","H16","H17")


def continuous(ratio):
    return np.where(np.isfinite(ratio),np.clip(7.5+15*ratio,15,45),30.)


def forecast(a):
    weights = np.isfinite(a)*(.8**np.arange(7))
    return np.sqrt(np.divide(np.nansum(weights*a*a,axis=1),weights.sum(1),
                             out=np.full(len(a),np.nan),where=(weights>0).sum(1)>=5))


def sim(ids,size,trade,slots,carry,origin=START):
    if size.max()*slots>45:
        raise ValueError("nominal exposure")
    gate = ex.Gate("day3",100.)
    length = len(ids)*36
    eq = np.empty(length)
    cash,last,peak = 100.,0,0.
    active,orders = [],[]
    unknown = None

    def advance(end):
        nonlocal last,cash
        eq[last:end] = cash
        for item in active.copy():
            sid,stake,entry,result = item
            stop = entry+len(result["marks"])
            lo,hi = max(entry,last),min(stop,end)
            if hi>lo:
                eq[lo:hi] += result["marks"][lo-entry:hi-entry]
            if stop<=end and result["net"] is not None:
                eq[stop:end] += result["net"]
                cash += result["net"]
                active.remove(item)
        gate.advance(origin+last,eq[last:end])
        last = end

    for j in np.flatnonzero(ids>=0).tolist():
        decision = 36*j
        if unknown is not None and decision>=unknown:
            break
        if not carry and j%112>=96:
            continue
        advance(decision)
        sid = int(ids[j])
        if gate.blocked or len(active)>=slots or any(a[0]==sid for a in active):
            continue
        stake = float(size[j])
        reserved = sum(a[1] for a in active)
        if cash<reserved+stake+.1*(len(active)+1):
            continue
        peak = max(peak,reserved+stake)
        entry = decision+1
        r = trade(j,stake)
        assert entry+len(r["marks"])<=length
        active.append((sid,stake,entry,r))
        orders.append(dict(j=j,symbol=ex.SYMBOLS[sid],entry=entry,
                           **{k:z for k,z in r.items() if k!="marks"}))
        if r["net"] is None:
            unknown = min(unknown if unknown is not None else length,entry+len(r["marks"]))
    advance(length if unknown is None else unknown)
    net = cash-100 if unknown is None else None
    if net is not None:
        assert not active and abs(net-sum(o["net"] for o in orders))<1e-7
        assert abs(cash-eq[-1])<1e-7
    return dict(net=net,orders=orders,unknown=unknown,count=len(orders),daily=eq[287:last:288].tolist()),peak


def inputs():
    ids,mask,h09,paths = v.load(0)
    with np.load(v.ROOT/"plan.npz") as f:
        prob = f["prob"][0]
    with np.load(prev.ROOT/"features.npz") as f:
        js = f["js"]
    with np.load(prev.ROOT/"prob.npz") as f:
        ratio = np.full(N,np.nan)
        ratio[js] = prob[js]/f["prior"]
    factors = ex.ROOT/"controls"/"factors.npy"
    assert prev.digest(factors)==prev.checksum(factors.parent)[factors.name]
    raw = np.load(factors,mmap_mode="r")
    volatility = forecast(np.exp(raw[240+np.arange(N)[:,None]-8*np.arange(7),ids[:,None],1]))
    adj = np.where(np.isfinite(volatility)&np.isfinite(ratio),
                   np.clip(h09*.05/np.maximum(volatility,1e-9),15,45),h09)
    sizes = dict(H09=h09,H15=continuous(ratio),H16=adj,H17=h09/2)
    np.savez(ROOT/"plan.npz",ids=ids,mask=mask,volatility=volatility,ratio=ratio,**sizes)
    return np.where(mask,ids,-1),paths,sizes


def run():
    ROOT.mkdir(exist_ok=True)
    ids,paths,sizes = inputs()
    peakrows = []
    for name,size in sizes.items():
        slots = 2 if name=="H17" else 1
        def one(mode,i=0):
            lo = i*112
            end = lo+112 if mode=="strict" else N
            def trade(j,stake):
                k = lo+j
                limit = (end-k)*36-1
                a = paths[k][:limit]
                while True:
                    r = ex.trade(a,"C",mode!="strict",stake=stake)
                    if r["net"] is not None or len(a)==limit or len(r["marks"])<len(a):
                        return r
                    a = ex.bars(ids[k],START+k*36+1,min(len(a)*4,limit))
            q,peak = sim(ids[lo:end],size[lo:end],trade,slots,mode=="carry",START+lo*36)
            peakrows.append([name,mode,i,peak])
            return q
        record = dict(carry=one("carry"),fixed=one("fixed"),strict=[one("strict",i) for i in range(185)])
        if name=="H09":
            v.verify(record,name)
        (ROOT/(name+".json")).write_text(json.dumps(record,allow_nan=False))
        print(name,record["carry"]["net"],record["fixed"]["net"],flush=True)
    write("peak.csv","policy mode start nominal",peakrows)


def write(name,header,rows):
    with (ROOT/name).open("w",encoding="utf8",newline="") as f:
        w = csv.writer(f)
        w.writerow(header.split())
        for row in rows:
            w.writerow([None if isinstance(z,(float,np.floating)) and not np.isfinite(z) else z for z in row])



def report():
    strict,carry,totals,annual = [],[],[],[]
    years = np.array([ex.date(START+i*288)[:4] for i in range(2590)])
    for name in NAMES:
        rec = json.loads((ROOT/(name+".json")).read_text())
        strict.append([r["net"] for r in rec["strict"]])
        for mode in ("carry","fixed"):
            q = rec[mode]
            totals.append([name,mode,*v.metrics(q)])
            if q["net"] is not None:
                daily = np.diff(np.r_[100.,q["daily"]])
                for y in sorted(set(years)):
                    x = daily[years==y]
                    annual.append([name,mode,y,len(x),x.sum(),sum(x>0)])
                if mode=="carry":
                    carry.append(np.diff(np.r_[100.,q["daily"][13::14]]))
    write("summary.csv","policy mode net daily dd buys trades unresolved",totals)
    write("annual.csv","policy mode year days net positive_days",annual)
    tests = []
    for mode,paths in (("strict",strict),("carry",carry)):
        if len(paths)!=len(NAMES):
            continue
        x = np.array(paths,float).T
        assert x.shape==(185,4)
        write(mode+".csv","block date "+" ".join(NAMES),
              ([i,ex.date(START+4032*i),*r] for i,r in enumerate(x)))
        for length in (4,2,8):
            delta = x[:,1:]-x[:,[0]]
            q = infer(delta,3,length)
            common = np.isfinite(x).all(1)
            for i,name in enumerate(NAMES[1:]):
                vals = delta[common,i]
                tests.append([mode,length,name,len(vals),x[common,0].mean(),vals.mean(),
                              sum(vals>0),sum(vals<0),q["raw"][i],q["adjusted"][i],q["lower"][i]])
    write("tests.csv","mode length policy n h09 delta wins losses raw maxT lower",tests)
    files = sorted(f for f in ROOT.iterdir() if f.suffix in (".npz",".json",".csv"))
    (ROOT/"sha256.txt").write_text("".join(prev.digest(f)+"  "+f.name+"\n" for f in files))
