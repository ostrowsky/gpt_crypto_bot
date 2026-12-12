"""Replay preselected leaders with causal entry and a single marked position."""
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import io
import json
import math
import os
import zipfile

import numpy as np
from exp01_rank import DEST, METHODS, ROOT, HORIZONS


def simulate(leaders, start, horizon, cost, quote):
    end = (start+len(leaders))*3
    cash = peak = 100.
    stopped = False
    missing = 0
    trades = []
    unknown = None
    curve = np.full(len(leaders)//96,100.)
    next_free = start*3
    for tick in range(start,start+len(leaders),12):
        entry = tick*3+1
        if stopped:
            break
        sid = int(leaders[tick-start])
        if entry < next_free or sid < 0:
            continue
        point = quote(sid,entry)
        if point is None:
            missing += 1
            continue
        price = point[0]
        qty = math.floor(30/price*1e12)/1e12
        debit = price*qty
        fee = debit*cost/20000
        if debit < 5 or debit+fee > cash:
            continue
        cash -= debit+fee
        next_free = entry+horizon//5
        for i in range(entry,next_free):
            mark = quote(sid,i) if i < end else None
            if mark is None:
                unknown = i
                break
            value = cash+qty*mark[1]
            if i+1 == next_free:
                cash = value-fee
                value = cash
                trades.append([sid,entry,next_free,price,mark[1],qty,2*fee,cash])
            peak = max(peak,value)
            stopped |= peak-value >= 1 or value <= 99
            if (i+1)%288 == 0:
                curve[(i-start*3)//288] = value
        if unknown is not None:
            break
        curve[(next_free-start*3)//288:] = cash
    return dict(trades=trades,curve=curve.tolist(),unknown=unknown,missing=missing,
                stopped=stopped,net=None if unknown is not None else cash-100)


@lru_cache(maxsize=128)
def prices(key,folder):
    digest = hashlib.sha256(key.encode()).hexdigest()
    path = ROOT/folder/digest[:2]/(digest+".zip")
    if not path.exists():
        return {}
    with zipfile.ZipFile(path) as stream:
        lines = stream.read(stream.namelist()[0]).splitlines()
    a = np.loadtxt(io.BytesIO(b"\n".join(dict.fromkeys(lines))),delimiter=",",usecols=range(9),ndmin=2)
    unit = np.where(a[:,0]>=1e15,1000,1)
    t = a[:,0]/unit
    _,op,hi,lo,cl,v,end,q,n = a.T
    valid = ((t%300000==0)&(end==(t+300000)*unit-1)&np.isfinite(a).all(axis=1)
             &(lo>0)&(lo<=np.minimum(op,cl))&(hi>=np.maximum(op,cl))&(np.minimum(v,q)>=0)&(n>=0))
    return {int(t[i]//300000):(float(op[i]),float(cl[i])) for i in np.flatnonzero(valid)}


def run():
    names = json.loads((DEST/"symbols.json").read_text())
    def quote(sid,t):
        sym = names[sid]
        date = datetime.fromtimestamp(t*300,timezone.utc).date().isoformat()
        for kind,period in (("monthly",date[:7]),("daily",date)):
            key = f"data/spot/{kind}/klines/{sym}/5m/{sym}-5m-{period}.zip"
            values = prices(key,kind+"-5m")
            if values:
                return values.get(t)
        return None

    groups = []
    for i in range(1,30):
        with np.load(DEST/str(i)/"test.npz") as pack:
            groups.append((int(pack["start"]),pack["leaders"]))
    all_rows = np.concatenate([rows for _,rows in groups])
    for j,name in enumerate(METHODS):
        path = DEST/(name+"-portfolio.json")
        if path.exists():
            continue
        main = {}
        episodes = {}
        for cost in (22,44,12,35,50,80):
            for h in HORIZONS.tolist():
                main[f"{cost}/{h}"] = simulate(all_rows[:,j],groups[0][0],h,cost,quote)
            if cost in (22,44):
                episodes[str(cost)] = [simulate(rows[:,j],start,1440,cost,quote) for start,rows in groups[:-1]]
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(main=main,episodes=episodes)))
        os.replace(tmp,path)
        print(name,main["22/1440"]["net"],flush=True)
