"""Offline signal diagnostics using local public spot history, no bot imports."""
import hashlib
import io
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

APP = Path(__file__).resolve().parents[2]
ROOT = APP/".runtime/exp01-economic"
OUT = APP/".runtime/signal-overlap"
START, END = [int(pd.Timestamp(d,tz="UTC").timestamp()) for d in ("2026-04-01","2026-12-10")]
TREND = {"trend","strong_trend","alignment"}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def extract():
    OUT.mkdir(exist_ok=True)
    sources = {}
    events = set()
    for bot,root in [("G",APP.parents[1]),("C",APP.parents[2]/"claude_crypto_bot")]:
        p = root/"files/bot_events.jsonl"
        sha = hashlib.sha256()
        with p.open("rb") as log:
            for line in log:
                sha.update(line)
                if b'"entry"' not in line:
                    continue
                e = json.loads(line)
                if e.get("event")=="entry":
                    ts = int(datetime.fromisoformat(e["ts"].replace("Z","+00:00")).timestamp())
                    if START<=ts<END and e["sym"].endswith("USDT"):
                        events.add((ts,e["sym"],bot,e.get("mode","other"),e.get("tf","")))
        sources[bot] = sha.hexdigest()
    (OUT/"entries.json").write_text(json.dumps(sorted(events)))
    print("events",len(events),flush=True)
    cache = OUT/"bars"
    cache.mkdir(exist_ok=True)

    def prices(sym):
        chunks,hashes = [],{}
        for folder,src in [("monthly","archive"),("daily","daily")]:
            index = ROOT/(src+"-index")/(digest(sym.encode())+".json")
            if not index.exists():
                continue
            for key,size,_ in json.loads(index.read_bytes())["objects"]:
                date = key.split("-5m-")[-1][:7]
                if not "2026-03"<=date<="2026-12":
                    continue
                h = digest(key.encode())
                p = ROOT/(folder+"-5m")/h[:2]/h
                raw = p.with_suffix(".zip").read_bytes()
                hashes[key] = digest(raw)
                if len(raw)!=size or hashes[key]!=json.loads(p.with_suffix(".json").read_bytes())["sha256"]:
                    raise ValueError(key)
                with ZipFile(io.BytesIO(raw)) as z:
                    body = z.read(z.namelist()[0])
                a = pd.read_csv(io.BytesIO(body),header=None,usecols=[0,1,7]).drop_duplicates().values
                a[:,0] /= np.where(a[:,0]>=1e15,300000000,300000)
                if not (np.isfinite(a).all() and (a[:,0]%1==0).all() and (a[:,1]>0).all() and (a[:,2]>=0).all()):
                    raise ValueError(key)
                chunks.append(a)
        b = np.concatenate(chunks) if chunks else np.empty((0,3))
        if not (np.diff(b[:,0])>0).all():
            raise ValueError(sym)
        np.save(cache/(digest(sym.encode())+".npy"),b)
        return hashes

    with ThreadPoolExecutor(5) as pool:
        for result in pool.map(prices,sorted({e[1] for e in events}|{"BTCUSDT"})):
            sources.update(result)
    (OUT/"inputs.json").write_text(json.dumps(sources,indent=2))
    print("sources",len(sources),flush=True)


def confirm(rows):
    pending = {}
    for row in rows:
        t,s,b,m,tf = row
        prev = pending.get(s)
        if prev and prev[2]!=b and t-prev[0]<=3600:
            del pending[s]
            yield t,s,prev[2]+b,prev[3]+"+"+m,tf
        else:
            pending[s] = row


def pause(rows):
    last = {}
    for row in rows:
        t,s = row[:2]
        if t-last.get(s,-14400)>=14400:
            last[s] = t
            yield row


def entry(ts):
    return ts//300+2


def measure(b,t):
    i = b[:,0].searchsorted(t)
    fail = (False,np.nan,np.nan,np.nan,np.nan)
    if i<12 or b[i-12,0]!=t-12 or b[i-1,0]!=t-1:
        return fail
    v = b[i-12:i,2]
    if v.min()<1000 or v.sum()<60000:
        return fail
    def bp(k):
        j = i+k*12
        if j>=len(b) or b[i,0]!=t or b[j,0]!=t+k*12 or min(b[i,2],b[j,2])<=0:
            return np.nan
        return 10000*(b[j,1]/b[i,1]-1)
    x = np.array([bp(k) for k in (1,2,3,4)])
    hit = float(x[-1]>22 and (x>22).sum()>=3) if np.isfinite(x).all() else np.nan
    return True,hit,x[-1],x[0],bp(24)


def wait_price(b,t):
    i = b[:,0].searchsorted(t)
    start = np.flatnonzero(b[i:i+7,2]>0)
    if not len(start):
        return None
    j = i+start[0]
    end = np.flatnonzero(b[j+48:j+55,2]>0)
    if not len(end):
        return None
    k = j+48+end[0]
    if b[i,0]!=t or b[k,0]!=t+k-i:
        return None
    return int(b[j,0]),int(b[k,0]),10000*(b[k,1]/b[j,1]-1)


def book(rows,cost):
    active,out = [],[]
    cash = 100.
    for t,v,btc,*exit_tick in rows:
        cash += sum(10+p for end,p in active if end<=t)
        active = [(end,p) for end,p in active if end>t]
        if len(active)>=10 or cash<10-1e-9:
            continue
        if not np.isfinite(v):
            return None
        cash -= 10
        pnl = (v-cost)/1000
        release = exit_tick[0] if exit_tick else t+48
        active.append((release,pnl))
        out.append((release,pnl,(btc-cost)/1000))
    return sorted(out,key=lambda x:x[0])


def interval(x):
    rng = np.random.default_rng(27011)
    n = len(x)
    v = np.r_[0,np.cumsum(np.tile(x,2))]
    k,r = divmod(n,14)
    ix = rng.integers(n,size=(19999,k+1))
    sums = (v[ix[:,:k]+14]-v[ix[:,:k]]).sum(1)+v[ix[:,k]+r]-v[ix[:,k]]
    return np.percentile(sums/n,[2.5,97.5])


def summarize(g):
    z = g[g.liquid]
    r = z.bp.dropna()-22
    return dict(n=len(g),eligible=len(z),known=len(r),hit_n=z.hit.count(),
                hits=z.hit.sum(),positive=(r>0).sum(),mean=r.mean(),median=r.median(),
                mean1=z.bp1.mean()-22,n1=z.bp1.count(),mean24=z.bp24.mean()-22,n24=z.bp24.count())


def run():
    events = json.loads((OUT/"entries.json").read_bytes())
    joint = list(confirm(events))
    streams = {"union":events,"both":joint,"both_trend":[e for e in joint if TREND.intersection(e[3].split("+"))]}
    for bot in ("G","C"):
        streams[bot] = [e for e in events if e[2]==bot]
        streams[bot+"_trend"] = [e for e in streams[bot] if e[3] in TREND]
    bars = {}
    def quote(s,t):
        if s not in bars:
            bars[s] = np.load(OUT/"bars"/(digest(s.encode())+".npy"))
        return measure(bars[s],t)
    results,groups,daily,wait = [],[],{},[]
    for name,rows in streams.items():
        points = []
        for ts,s,bot,mode,tf in pause(rows):
            t = entry(ts)
            btc = quote("BTCUSDT",t)
            points.append((ts,s,bot,mode,tf,t,*quote(s,t),btc[2] if btc[0] else np.nan))
        g = pd.DataFrame(points,columns="ts sym bot mode tf t liquid hit bp bp1 bp24 btc".split())
        g["period"] = pd.to_datetime(g.ts,unit="s").dt.quarter
        g.to_csv(OUT/(name+".csv"),index=False)
        row = dict(stream=name,raw=len(rows),**summarize(g))
        if name=="union":
            seen = defaultdict(list)
            for ts,s,*_ in streams["both"]:
                seen[s].append(ts)
            row["confirmed_hits"] = sum(any(ts<=v<=ts+3600 for v in seen[s])
                                        for ts,s in g.loc[g.liquid & (g.hit==1),["ts","sym"]].values)
        for key in ("period","mode","bot"):
            for val,part in g.groupby(key):
                groups.append(dict(stream=name,key=key,value=val,**summarize(part)))
        z = g[g.liquid].sort_values(["t","sym"])
        trades = list(z[["t","bp","btc"]].itertuples(index=False,name=None))
        row["primary"] = "complete" if book(trades,22) is not None else "unknown"
        delayed = []
        for t,s in z[["t","sym"]].itertuples(index=False,name=None):
            fill = wait_price(bars[s],t)
            if fill is None:
                delayed.append((t,np.nan,np.nan,t+48))
                continue
            start,exit_t,v = fill
            btc = bars["BTCUSDT"]
            i,j = btc[:,0].searchsorted([start,exit_t])
            control = np.nan
            if (j<len(btc) and btc[i,0]==start and btc[j,0]==exit_t and
                    j-i==exit_t-start and min(btc[i,2],btc[j,2])>0 and quote("BTCUSDT",t)[0]):
                control = (btc[j,1]/btc[i,1]-1)*10000
            delayed.append((t,v,control,exit_t))
        wait.append(dict(stream=name,eligible=len(z),unpriced=sum(np.isnan(x[1]) for x in delayed),
                         shifted=sum(x[3]>x[0]+48 for x in delayed)))
        for cost in (22,40):
            out = book(delayed,cost)
            if out is None:
                continue
            a = np.array(out)
            row["net"+str(cost)] = a[:,1].sum()
            if cost==22:
                eq = np.r_[0,np.cumsum(a[:,1])]
                row.update(count=len(a),btc=a[:,2].sum(),drawdown=(np.maximum.accumulate(eq)-eq).max())
                days = np.arange(START//86400,END//86400+1)
                pnl = np.zeros(len(days))
                np.add.at(pnl,a[:,0].astype(int)//288-days[0],a[:,1])
                daily[name] = pnl
                row["low"],row["high"] = interval(pnl)
        results.append(row)
    if "union" in daily:
        for row in results:
            if row["stream"] in daily:
                row["diff_low"],row["diff_high"] = interval(daily[row["stream"]]-daily["union"])
    pd.DataFrame(groups).to_csv(OUT/"groups.csv",index=False)
    pd.DataFrame(wait).to_csv(OUT/"wait.csv",index=False)
    pd.DataFrame(daily).to_csv(OUT/"daily.csv",index=False)
    table = pd.DataFrame(results)
    table.to_csv(OUT/"s4-summary.csv",index=False)
    print(table.round(4).to_string(index=False))
