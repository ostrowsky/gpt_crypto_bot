from functools import lru_cache
from datetime import datetime, timezone
import csv
import io
import json
import os
import zipfile
import hashlib
import numpy as np
from exp01_next import ROOT, DEST, RESULT, NAMES, exit_price, forecast
from exp01_rank import HORIZONS
from exp01_leaders import simulate

SYMBOLS = json.loads((DEST/"symbols.json").read_text())


@lru_cache(maxsize=80)
def archive(key, kind):
    digest = hashlib.sha256(key.encode()).hexdigest()
    path = ROOT/(kind+"-5m")/digest[:2]/(digest+".zip")
    if not path.exists():
        return {}
    with zipfile.ZipFile(path) as z:
        lines = z.read(z.namelist()[0]).splitlines()
    a = np.loadtxt(io.BytesIO(b"\n".join(dict.fromkeys(lines))),delimiter=",",usecols=range(9),ndmin=2)
    unit = np.where(a[:,0]>=1e15,1000,1)
    t = a[:,0]/unit
    _,op,hi,lo,cl,v,end,q,n = a.T
    ok = ((t%300000==0)&(end==(t+300000)*unit-1)&np.isfinite(a).all(axis=1)
          &(lo>0)&(lo<=np.minimum(op,cl))&(hi>=np.maximum(op,cl))&(np.minimum(v,q)>=0)&(n>=0))
    return {int(t[i]//300000):a[i,1:5] for i in np.flatnonzero(ok)}


def bar(sid,t):
    sym = SYMBOLS[sid]
    date = datetime.fromtimestamp(t*300,timezone.utc).date().isoformat()
    for kind,period in (("monthly",date[:7]),("daily",date)):
        key = f"data/spot/{kind}/klines/{sym}/5m/{sym}-5m-{period}.zip"
        values = archive(key,kind)
        if values:
            return values.get(t)
    return None


def quote(sid,t):
    row = bar(sid,t)
    return None if row is None else (float(row[0]),float(row[3]))


def protected(ids,start,params,adverse,cost,paths=None,early=False,hold_bars=288):
    end = 3*(start+len(ids))
    cash = peak = 100.
    curve = np.full(len(ids)//96,100.)
    busy = 0
    trades = []
    stopped = False
    missing = 0
    unknown = None
    for i in range(0,len(ids),12):
        entry = (start+i)*3+1
        sid = int(ids[i])
        if stopped:
            break
        if entry<busy or sid<0:
            continue
        levels = adaptive(paths,i//96) if paths is not None else None
        if paths is not None and levels is None:
            continue
        if levels is not None and levels[0] > .15 / 5:
            continue
        history = [bar(sid,j) for j in range(entry-16,entry-1)]
        current = bar(sid,entry)
        if current is None or any(x is None for x in history):
            missing += 1
            continue
        op = float(current[0])
        a = np.array(history)
        atr = (np.maximum(a[1:,1],a[:-1,3])-np.minimum(a[1:,2],a[:-1,3])).mean()
        if atr<=0:
            continue
        sl,tp = (op*.005,op*.005) if params is None else (params[0]*atr,params[1]*atr)
        shorten = False
        if paths is not None:
            sl,tp = levels[0]*op,levels[1]*op
            shorten = early and levels[2]
            if min(sl,tp)<=0:
                continue
        qty = np.floor(min(30/op,.15/sl)*1e12)/1e12
        if qty*op<5 or sl>=op:
            continue
        fee = qty*op*cost/20000
        cash -= qty*op+fee
        for j in range(entry,entry+hold_bars):
            row = bar(sid,j) if j<end else None
            if row is None:
                unknown = j
                break
            price = exit_price(*row[:3],op-sl,op+tp,adverse)
            if shorten and j==entry+49:
                price = row[0]
            if price is None and j==entry+hold_bars-1:
                price = row[3]
            value = cash+qty*row[3]
            if price is not None:
                busy = j+1
                cash += qty*price-fee
                value = cash
                trades.append([sid,entry,busy,op,price,qty,2*fee,cash])
                curve[(busy-start*3)//288:] = cash
            peak = max(peak,value)
            stopped = bool(stopped or peak-value>=1 or value<=99)
            if (j+1)%288==0:
                curve[(j-start*3)//288] = value
            if price is not None:
                break
        if unknown is not None:
            break
    return dict(net=cash-100 if unknown is None else None,stopped=stopped,
                trades=trades,curve=curve.tolist(),missing=missing,unknown=unknown)


def load():
    groups = []
    for i in range(1,30):
        with np.load(RESULT/f"{i}.npz") as f:
            groups.append((int(f["start"]),f["leaders"],f["returns"],f["size"]))
    return groups


def run():
    groups = load()
    start = groups[0][0]
    leaders = np.concatenate([g[1] for g in groups])
    returns = np.concatenate([g[2] for g in groups])
    for k,name in enumerate(NAMES):
        path = RESULT/(name+".json")
        if path.exists():
            continue
        ids = leaders[:,k]
        daily = returns[:,k,7].reshape(-1,96).mean(axis=1,dtype=float)
        estimates = np.array([forecast(daily,i) for i in range(len(daily))])
        results = {}
        for cost in (22,44,12,35,50,80):
            results[f"base/{cost}"] = simulate(ids,start,1440,cost,quote)
            if k==4:
                continue
            for multiple in (1,1.5,2,"lower"):
                ok = estimates[:,1]>cost if multiple=="lower" else estimates[:,0]>cost*multiple
                selected = np.where(ok.repeat(96),ids,-1)
                results[f"gate{multiple}/{cost}"] = simulate(selected,start,1440,cost,quote)
            for code,params in (("fixed",None),("atr15",(1,1.5)),("atr2",(1,2)),("atr3",(1.5,3))):
                for order in (True,False):
                    results[f"{code}-{int(order)}/{cost}"] = protected(ids,start,params,order,cost)
        episodes = [simulate(g[1][:,k],g[0],1440,22,quote) for g in groups[:-1]]
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(results=results,episodes=episodes)))
        os.replace(tmp,path)
        print(name,flush=True)

def adaptive(paths,day):
    if day<62:
        return None
    past = paths[max(day-182,0):day-2]
    rows = past[np.isfinite(past).all(axis=1)]
    if len(rows)<60:
        return None
    return np.median(rows[:,0]),np.median(rows[:,1]),bool(rows[:,2].mean()<0)


def extra(destination=RESULT):
    groups = load()
    start = groups[0][0]
    leaders = np.concatenate([g[1] for g in groups])
    for k,name in enumerate(NAMES[:4]):
        target = destination/(name+"-path.json")
        if target.exists():
            continue
        ids = leaders[:,k]
        paths = np.full((len(ids)//96,3),np.nan)
        selected = {}
        for early in (False,True):
            for adverse in (True,False):
                for cost in (22,44,12,35,50,80):
                    selected[f"{int(early)}-{int(adverse)}/{cost}"] = (early,adverse,cost)
        cached = destination/(name+"-paths.npy")
        if cached.exists():
            paths = np.load(cached)
        for i in range(0 if cached.exists() else len(paths)-1):
            sid = int(ids[i*96])
            if sid<0:
                continue
            entry = start*3+i*288+1
            rows = [bar(sid,j) for j in range(entry,entry+288)]
            if any(r is None for r in rows):
                continue
            a = np.array(rows)
            paths[i] = [1-a[:,2].min()/a[0,0],a[:,1].max()/a[0,0]-1,a[-1,3]/a[49,0]-1]
        np.save(destination/(name+"-paths.npy"),paths)
        results = {key:protected(ids,start,None,adverse,cost,paths,early)
                   for key,(early,adverse,cost) in selected.items()}
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(results))
        os.replace(tmp,target)
        print(name,[(k,len(v["trades"]),v["net"]) for k,v in results.items() if k.endswith("/22")],flush=True)
