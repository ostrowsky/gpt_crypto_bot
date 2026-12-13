"""Frozen EXP-01-EF portfolio replays. No order adapter."""
import json
import math
from functools import lru_cache
import numpy as np
from exp01_holds import H, NAMES, DEST, OUT, PERIOD, audit, load, bar
from exp01_next import exit_price

RESULT = OUT/"fixed"
TARGETS = (50,100,200,300)


def trail(row, high, bps, mode):
    op,hi,lo,cl = row
    factor = 1-bps/10000
    stop = high*factor
    if op<=stop:
        return op
    if mode==1:
        return stop if lo<=stop else None
    if mode==2:
        first = max(high,op)*factor
        if lo<=first:
            return first
        raised = max(high,hi)*factor
        return raised if cl<=raised else None
    if mode==3:
        raised = max(high,hi)*factor
        return raised if lo<=raised else None
    raise ValueError(mode)


def replay(ids, origin, minutes, cost, target, adverse, fetch, trailing=False):
    cash = peak = 100.
    busy = missing = 0
    stopped = False
    unknown = None
    trades, peaks, reasons = [], [], []
    for i,sid in enumerate(ids):
        entry = origin*3+36*i+1
        if stopped or unknown is not None:
            break
        if sid<0 or entry<busy:
            continue
        first = fetch(sid,entry)
        if first is None:
            missing += 1
            continue
        op = float(first[0])
        qty = math.floor(30/op*1e12)/1e12
        debit = qty*op
        fee = debit*cost/20000
        if debit<5 or debit+fee>cash:
            continue
        cash -= debit+fee
        high = op
        end = entry+minutes//5
        for t in range(entry,end):
            row = fetch(sid,t)
            if row is None:
                unknown = t
                break
            price = None
            if trailing:
                price = trail(row,high,target,adverse)
            elif target:
                price = exit_price(*row[:3],op*.995,op*(1+target/10000),adverse)
            value = cash+qty*row[3]
            if price is not None or t==end-1:
                reasons.append("time" if price is None else "stop" if trailing or price<op else "tp")
                price = row[3] if price is None else price
                busy = t+1
                cash = (cash+qty*price)-fee
                value = cash
                trades.append([sid,entry,busy,op,price,qty,2*fee,cash])
                peaks.append((high/op-1)*100)
            peak = max(peak,value)
            stopped |= peak-value>=1 or value<=99
            if price is not None:
                break
            high = max(high,row[1])
    r = dict(net=None if unknown is not None else cash-100,unknown=unknown,
             stopped=stopped,missing=missing,trades=trades,peak=peaks,reasons=reasons)
    audit(r)
    return r


def run(worker=0,total=1,trailing=False):
    folder = OUT/"trail" if trailing else RESULT
    folder.mkdir(exist_ok=True)
    groups = load()
    random = np.concatenate([g[1][:,4] for g in groups])
    for i in range(worker,185,total):
        filename = f"{i:03}.json"
        base = json.loads((DEST/filename).read_text())
        origin = base["origin"]
        assert origin==groups[0][0]+i*PERIOD
        records = {}

        @lru_cache(None)
        def fetch(sid,t):
            row = bar(sid,t)
            return None if row is None else tuple(map(float,row))

        for name in NAMES:
            if name=="random":
                ids = random[i*PERIOD:i*PERIOD+1248:12].tolist()
            else:
                e = json.loads((OUT/name/filename).read_text())
                assert e["origin"]==origin
                ids = e["leaders"]
            assert len(ids)==104
            for c in (22,44):
                check = replay(ids,origin,1440,c,0,True,fetch)
                old = base["records"][f"{name}/{c}/1440"]
                assert all(check[k]==old[k] for k in ("trades","unknown","missing","stopped"))
                for h in H:
                    for target in (range(50,501,50) if trailing else TARGETS):
                        for adverse in ((1,2,3) if trailing else (True,False)):
                            key = f"{name}/{c}/{h}/{target}/{int(adverse)}"
                            records[key] = replay(ids,origin,h,c,target,adverse,fetch,trailing)
        tmp = folder/f"{i:03}.tmp"
        tmp.write_text(json.dumps(dict(origin=origin,records=records),allow_nan=False))
        tmp.replace(folder/filename)
        fetch.cache_clear()
        if i%20==worker:
            print(i,flush=True)


def report(trailing=False):
    folder = OUT/"trail" if trailing else RESULT
    param = "trail_bps" if trailing else "target_bps"
    scenario = "mode" if trailing else "adverse"
    import csv
    from collections import defaultdict, Counter
    nets, baseline = defaultdict(list), defaultdict(list)
    stats = defaultdict(Counter)
    for i in range(185):
        file = f"{i:03}.json"
        ep = json.loads((folder/file).read_text())
        ref = json.loads((DEST/file).read_text())
        assert ep["origin"]==ref["origin"] and len(ep["records"])==(2400 if trailing else 640)
        for key,r in ref["records"].items():
            baseline[key].append(r["net"])
        for key,r in ep["records"].items():
            audit(r)
            nets[key].append(r["net"])
            if r["net"] is not None:
                s = stats[key]
                s.update(r["reasons"])
                s["stopped"] += r["stopped"]
                s["missing"] += r["missing"]
                s["peak"] += sum(r["peak"])
    rows, labels, diffs = [], [], []
    for key,values in nets.items():
        assert len(values)==185
        name,c,h,t,adverse = key.split("/")
        x = np.array(values,float)
        v = x[np.isfinite(x)]
        s = stats[key]
        count = s["tp"]+s["stop"]+s["time"]
        rows.append([name,c,h,t,adverse,len(v),185-len(v),sum(v>0),v.mean(),
                     np.median(v),v.min(),v.max(),count,s["tp"],s["stop"],s["time"],
                     s["stopped"],s["missing"],s["peak"]/count if count else None])
        if adverse=="1" and name!="random":
            controls = dict(cash=np.zeros(185),time=baseline[f"{name}/{c}/{h}"],
                            random=nets[f"random/{c}/{h}/{t}/1"])
            for label,base in controls.items():
                labels.append([name,c,h,t,label])
                diffs.append(x-np.array(base,float))
    assert len(diffs)==(1920 if trailing else 768)
    with (folder/"summary.csv").open("w",newline="") as stream:
        w = csv.writer(stream)
        w.writerow(f"name cost minutes {param} {scenario} known unknown wins mean median worst best trades tp stop time stopped missing mean_pre_exit_peak_pct".split())
        w.writerows(rows)
    n = 50000 if trailing else 10000
    starts = np.random.default_rng(27011).integers(185,size=(n,47))
    draws = ((starts[:,:,None]+np.arange(4))%185).reshape(n,-1)[:,:185]
    counts = np.array([np.bincount(row,minlength=185) for row in draws],float)
    a = np.array(diffs).T
    means = np.nanmean(a,axis=0)
    lo,hi,p = np.empty((3,len(means)))
    for j in range(0,len(means),64):
        span = slice(j,j+64)
        block = a[:,span]
        boot = (counts@np.nan_to_num(block))/(counts@np.isfinite(block).astype(float))
        lo[span],hi[span] = np.percentile(boot,[2.5,97.5],axis=0)
        p[span] = (1+(boot-means[span]>=means[span]-1e-14).sum(axis=0))/(n+1)
    order = np.argsort(p)
    adj = np.empty_like(p)
    adj[order] = np.minimum(1,np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)))
    with (folder/"paired.csv").open("w",newline="") as stream:
        w = csv.writer(stream)
        w.writerow(f"name cost minutes {param} ref pairs delta lo hi p holm".split())
        for i,label in enumerate(labels):
            w.writerow(label+[np.isfinite(a[:,i]).sum(),means[i],lo[i],hi[i],p[i],adj[i]])
