"""EXP-F01: read-only frozen signal and USD-M simulation, UTC 15m ticks."""
import asyncio
import hashlib
import io
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZipFile

import aiohttp
import numpy as np
import pandas as pd
from catboost import CatBoost
from scipy.stats import rankdata

APP = Path(__file__).resolve().parents[2]
C = APP.parents[2]/"claude_crypto_bot/trader/runtime"
W = APP/".runtime/exp-f01"
R = W.parent/"exp01-economic"
M = R/"h04-results"
BH = C/"history_bh"
T = 900000
LO, CUT = [int(pd.Timestamp(d,tz="UTC").timestamp()/900) for d in ("2020-01-01","2026-10-22")]
GRID = np.arange(LO,CUT,16)
H = (4,12,24,48)


def read(p):
    return json.loads(p.read_bytes())


def save(p, obj):
    (W/p).write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf8")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def include(name, start, end):
    m = re.search(r"-(\d{4}-\d\d)\.zip$",name)
    return bool(m and f"{start}-01" <= m[1] <= min(f"{end}-12","2026-10"))


def catalog():
    cat = set()
    for n in ("catalog.xml","catalog2.xml"):
        xml = ET.parse(W/n)
        cat.update(x.text.split("/")[-2] for x in xml.findall(".//{*}CommonPrefixes/{*}Prefix"))
    if xml.findtext("{*}IsTruncated") != "false":
        raise ValueError("partial catalog")
    return cat


def sources():
    cat = catalog()
    for era, folder, mp, start, end in [
            ("bh",BH/"perp",BH/"perp_mapping.json",2020,2022),
            ("um",C/"perp_history",C/"funding/mapping.json",2023,2026)]:
        mapping = read(mp)
        seen = set()
        for s in sorted(read(M/"symbols.json")):
            info = mapping.get(s,{})
            name = info.get("perp") or s
            p = folder/(s+"_15m.npz")
            if not p.exists() and name not in cat:
                continue
            if name in seen:
                raise ValueError(("duplicate",name))
            seen.add(name)
            yield era,s,name,p,folder.parent/"funding"/(s+"_funding.npz"),start,end


async def fetch():
    jobs = []
    for era,s,name,p,f,a,b in sources():
        for key, file in [("klines",p),("fundingRate",f)]:
            if not file.exists():
                jobs.append((era,s,name,key,a,b))
    print("lists",len(jobs),flush=True)
    cache = W/"archive"
    cache.mkdir(exist_ok=True)
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=12)) as session:
        async def get(url):
            for i in range(4):
                try:
                    async with session.get(url,timeout=35) as res:
                        res.raise_for_status()
                        return await res.read()
                except (aiohttp.ClientError,asyncio.TimeoutError):
                    if i==3:
                        raise
                    await asyncio.sleep(2**i)

        async def listing(j):
            era,s,name,key,a,b = j
            sub = "15m/" if key=="klines" else ""
            prefix = f"data/futures/um/monthly/{key}/{name}/{sub}"
            xml = ET.fromstring(await get("https://s3-ap-northeast-1.amazonaws.com/data.binance.vision?prefix="+prefix))
            if xml.findtext("{*}IsTruncated") != "false":
                raise ValueError(prefix)
            return [(x.findtext("{*}Key"),x.findtext("{*}ETag").strip('"'))
                    for x in xml.findall("{*}Contents") if include(x.findtext("{*}Key"),a,b)]

        todo = dict(pair for group in await asyncio.gather(*map(listing,jobs)) for pair in group)
        save("downloads.json",todo)
        print("archives",len(todo),flush=True)

        async def download(key):
            out = cache/Path(key).name
            if not out.exists() or hashlib.md5(out.read_bytes()).hexdigest()!=todo[key]:
                data = await get("https://data.binance.vision/"+key)
                if hashlib.md5(data).hexdigest()!=todo[key]:
                    raise ValueError(key)
                out.write_bytes(data)
        for i in range(0,len(todo),200):
            await asyncio.gather(*map(download,list(todo)[i:i+200]))
            print(i,flush=True)


def signals():
    ref = W.parent/"exp04/replay"
    frozen = read(ref/"inputs.json")
    status = read(ref/"status.json")
    if status["status"]!="PASS" or len(status["folds"])!=29 or any(
            x["mismatches"] for x in status["folds"]) or sha(M/"symbols.json")!=frozen["symbols"]:
        raise ValueError("H04 replication")
    pieces = []
    for i,s in enumerate(read(M/"symbols.json")):
        p = R/"h04"/(hashlib.sha256(s.encode()).hexdigest()+".npy")
        if sha(p)!=frozen["panel"][s]:
            raise ValueError(s)
        m = np.load(p,mmap_mode="r")
        if len(m):
            tick = m[:,0].astype(int)
            ix = np.flatnonzero((tick>=LO)&(tick<CUT)&(tick%16==0))
            pieces.append(np.column_stack([tick[ix],np.full(len(ix),i),
                                           m[ix,:9][:,1:],tick[ix]-tick[0]]))
    a = np.concatenate(pieces)
    a = a[a[:,0].argsort(kind="stable")]
    scores = np.full(len(a),np.nan)
    for i in range(1,30):
        d = M/str(i)
        for name in ["query.cbm","done.json"]:
            if sha(d/name)!=frozen["files"][f"{i}/{name}"]:
                raise ValueError(name)
        fold = read(d/"done.json")["fold"]
        start,end,tune = [int(pd.Timestamp(fold[k]).timestamp()/900)
                          for k in ("test_from","test_end","tune_labels_available_before")]
        if tune>start:
            raise ValueError("future")
        l,u = np.searchsorted(a[:,0],[start,end])
        if u>l:
            model = CatBoost().load_model(str(d/"query.cbm"))
            scores[l:u] = model.predict(a[l:u,2:10].astype("f4"),thread_count=3)
    if not np.isfinite(scores).all():
        raise ValueError("missing score")
    np.save(W/"signals.npy",np.column_stack([a[:,[0,1,8,5,6,10]],scores]))
    print("H04 inputs",sha(ref/"inputs.json"),len(a),flush=True)


def liquid(t, q, ft, grid):
    if len(t)<4 or not len(ft):
        return np.zeros(len(grid),bool)
    j = np.searchsorted(t,grid)
    k = np.searchsorted(ft,grid)-1
    bars = q[j[:,None]-np.arange(1,5)]
    return ((j>=4)&(t[j-4]==grid-4)&(bars.min(1)>=25000)&(bars.sum(1)>=250000)
            &(k>=0)&(grid-ft[k]<=32))


def match(vol, score, ranks, ok):
    n = len(vol)//10
    v, weak = [np.argsort(x,kind="stable")[:n] for x in (-vol,score)]
    a = weak[np.isin(weak,v)]
    b = v[~np.isin(v,weak)]
    short, control = a[ok[a]],b[ok[b]]
    counts = len(a),len(short),len(b),len(control)
    for i in short:
        delta = np.abs(ranks[control]-ranks[i])
        allowed = (delta<=.20).all(1)
        if allowed.any():
            j = np.where(allowed,(delta**2).sum(1),np.inf).argmin()
            return i,control[j],*counts
    return -1,-1,*counts


def path(data, entry, length, usd, sign):
    t,o,hi,lo,q,ft,rate = data
    i,j = np.searchsorted(t,[entry,entry+length])
    if j>=len(t) or j-i!=length or t[i]!=entry or t[j]!=entry+length or min(q[i],q[j])<=0:
        return None
    l = np.searchsorted(ft,entry,side="right")-1
    u = np.searchsorted(ft,entry+length)
    if l<0 or u>=len(ft) or np.any(np.diff(ft[l:u+1])>32):
        return None
    size = usd/o[i]
    price = np.r_[0.,sign*size*np.diff(o[i:j+1])]
    fund = np.zeros_like(price)
    k = np.searchsorted(ft,entry)
    ix = ft[k:u]-entry
    fund[ix] = -sign*size*o[i+ix]*rate[k:u]
    cost = np.zeros_like(price)
    cost[[0,-1]] = .001*size*o[[i,j]]
    cap = (1000*cost[[0,-1]] > .01*q[[i,j]]).any()
    adverse = hi[i:j].max()/o[i]-1 if sign<0 else 1-lo[i:j].min()/o[i]
    return price,fund,cost,cap,adverse>=.90


def arrays(file,name,start,end,funding,archives,hashes):
    if file.exists():
        raw = file.read_bytes()
        hashes[str(file)] = hashlib.sha256(raw).hexdigest()
        with np.load(io.BytesIO(raw)) as z:
            return [z[k] for k in (["t","rate"] if funding else ["t","o","h","l","v"])]
    parts = []
    kind = "fundingRate" if funding else "15m"
    for p in archives.get((name,kind),[]):
        if not include(p.name,start,end):
            continue
        raw = p.read_bytes()
        hashes[p.name] = hashlib.sha256(raw).hexdigest()
        with ZipFile(io.BytesIO(raw)) as z:
            body = z.read(z.namelist()[0])
        ix = [0,2] if funding else [0,1,2,3,5]
        parts.append(pd.read_csv(io.BytesIO(body),header=None,skiprows=int(not body[:1].isdigit()),
                                 usecols=ix).values)
    if parts:
        return np.concatenate(parts).T
    return [np.array([])]*(2 if funding else 5)


def market():
    from collections import defaultdict
    archives = defaultdict(list)
    for key,etag in sorted(read(W/"downloads.json").items()):
        p = W/"archive"/Path(key).name
        if hashlib.md5(p.read_bytes()).hexdigest()!=etag:
            raise ValueError(key)
        archives[tuple(p.name.rsplit("-",3)[:2])].append(p)
    hashes, pool, records = {},defaultdict(list),[]
    for era,s,name,p,f,start,end in sources():
        for k,file in enumerate((p,f)):
            raw = arrays(file,name,start,end,k,archives,hashes)
            t = np.asarray(raw[0],dtype="int64")
            a,b = (LO,1672531200000//T) if era=="bh" else (1672531200000//T,CUT+int(k))
            use = (t>=a*T)&(t<b*T)
            records.append((era,s,name,k,file.exists(),int(use.sum())))
            if not use.any():
                continue
            ms = t[use]
            if np.any(ms%T>60000*k):
                raise ValueError((s,k,"time",ms[ms%T>60000*k][:3]))
            values = [np.asarray(x[use],float) for x in raw[1:]]
            if not k:
                values[-1] *= values[-2]
            pool[s,k].append([ms//T,*values])
    data = {}
    for s in read(M/"symbols.json"):
        if pool[s,0] and pool[s,1]:
            series = []
            for k in (0,1):
                a = [np.concatenate(v) for v in zip(*pool.pop((s,k)))]
                if not (np.diff(a[0])>0).all() or not all(np.isfinite(x).all() for x in a):
                    raise ValueError((s,k,"invalid"))
                if not k and (min(x.min() for x in a[1:4])<=0 or a[4].min()<0):
                    raise ValueError((s,k,"price"))
                series.extend(a)
            data[s] = series
    pd.DataFrame(records,columns="era spot contract funding local rows".split()).to_csv(W/"universe.csv",index=False)
    save("market.json",hashes)
    return data


def blocks(x, size):
    y = x[:len(x)//size*size].reshape(-1,size,x.shape[1])
    return y[np.isfinite(y).all((1,2))].mean(1)


def holm(p):
    order = np.argsort(p)
    adjusted = np.maximum.accumulate(np.asarray(p)[order]*np.arange(len(p),0,-1))
    return np.minimum(1,adjusted[np.argsort(order)])


def statistics(x, size):
    y = blocks(x,size)
    result = {"blocks":len(y)}
    if len(y)<2:
        return result
    rng = np.random.default_rng(27011)
    boot = np.concatenate([y[rng.integers(len(y),size=(n,len(y)))].mean(1)
                           for n in [500]*39+[499]])
    mean = y.mean(0)
    p = (1+((boot-mean)>=mean).sum(0))/20000
    lo,hi,upper = np.quantile(boot,[.025,.975,1-.05/16],axis=0)
    result.update(mean=mean.tolist(),p=p.tolist(),lo=lo.tolist(),hi=hi.tolist(),
                  upper=upper.tolist())
    return result


def select(a, names, data):
    ok = np.zeros((len(GRID),len(names)),bool)
    for i,s in enumerate(names):
        if s in data:
            t,_,_,_,q,ft,_ = data[s]
            ok[:,i] = liquid(t,q,ft,GRID)
    edges = np.searchsorted(a[:,0],np.r_[GRID,CUT])
    rows = []
    for i,(l,u) in enumerate(zip(edges,edges[1:])):
        sub = a[l:u]
        ids = sub[:,1].astype(int)
        ranks = rankdata(sub[:,2:6],axis=0)/max(1,len(ids)-1)
        active = ok[i,ids]
        for kind,score in [("query",sub[:,6]),("growth",-sub[:,3])]:
            j,k,*n = match(sub[:,2],score,ranks,active)
            rows.append((GRID[i],kind,len(ids),active.sum(),*n,
                         names[ids[j]] if j>=0 else "",names[ids[k]] if k>=0 else ""))
    return pd.DataFrame(rows,columns="tick rule spot liquid D eligible_D B eligible_B short long".split())


def simulate(picks, data, h):
    n = (CUT-LO)//96
    daily = np.zeros((n,5))
    miss = np.zeros(n,bool)
    tickets = []
    for tick,s,b,names in picks[["tick","short","long","spot"]].itertuples(index=False,name=None):
        entry = tick+1
        end = entry+h*4
        if end>=CUT:
            continue
        if not names:
            miss[(entry-LO)//96:(end-LO)//96+1] = True
        if not s:
            continue
        usd = 2500*4/h
        exists = [path(data[sym],entry,h*4,usd,sign) for sym,sign in [(s,-1),(b,1)]]
        ix = np.arange(entry,end+1)-LO
        days = ix//96
        marks = (ix-1)//96
        if None is exists[0] or None is exists[1]:
            miss[days] = True
            tickets.append((tick,s,b,"unknown",None,None,None,None,None))
            continue
        p,f,c = [a+b_ for a,b_ in zip(exists[0][:3],exists[1][:3])]
        cap, risk = [any(x[k] for x in exists) for k in (3,4)]
        np.add.at(daily[:,0],marks,p)
        np.add.at(daily[:,1],days,f)
        np.add.at(daily[:,2],days,c)
        daily[np.unique(days),3] = 1
        daily[days[0],4] += 1
        tickets.append((tick,s,b,"known",p.sum(),f.sum(),c.sum(),cap,risk))
    daily[miss,:3] = np.nan
    z = pd.DataFrame(daily,columns=["price","fund","cost","active","entries"])
    z["net"] = z.price+z.fund-z.cost
    z["stress"] = z.net-z.cost
    z["date"] = pd.date_range("2020-01-01",periods=n)
    return z,pd.DataFrame(tickets,columns="tick short long state price fund cost capacity risk".split())


def describe(z,t):
    x = z.net
    draw = [0.]
    for _,part in x.groupby(x.isna().cumsum()):
        eq = np.r_[0,part.dropna().cumsum()]
        draw.append(float((np.maximum.accumulate(eq)-eq).max()))
    return dict(days=len(z),known=int(x.count()),active=int(((z.active>0)&x.notna()).sum()),
                wins=int((x>0).sum()),tickets=len(t),unknown=int(t.state.eq("unknown").sum()),
                capacity=int(t.capacity.sum()),risk=int(t.risk.sum()),drawdown=max(draw),
                **{k:float(z[k].sum()) for k in ("price","fund","cost","net","stress")})


def analyse(picks,data):
    results = []
    yearly, phases = [],[]
    for h in H:
        daily = {}
        d = {"h":h}
        for rule,g in picks.groupby("rule"):
            z,t = simulate(g,data,h)
            daily[rule] = z
            d[rule] = describe(z,t)
            z.to_csv(W/f"daily-{rule}-{h}.csv",index=False)
            t.to_csv(W/f"tickets-{rule}-{h}.csv",index=False)
            for year,y in z.groupby(z.date.dt.year):
                yearly.append((h,rule,year,len(y),y.net.count(),y.net.sum(),y.stress.sum()))
            for hour,v in t.groupby((t.tick%96)//4):
                phases.append((h,rule,hour,len(v),v.price.count(),(v.price+v.fund-v.cost).sum()))
        a,b = daily["query"],daily["growth"]
        x = np.column_stack([a.net,a.stress,a.net-b.net,a.net+a.cost])
        d["recent"] = float(a.net[a.date.dt.year==2026].sum())
        for size in (14,28,56):
            d[str(size)] = statistics(x,size)
        results.append(d)
    ps = [max(d["14"]["p"]) if d["14"]["blocks"]>=30 else 1 for d in results]
    for d,p in zip(results,holm(ps)):
        d["holm"] = float(p)
        d["decision"] = "INCONCLUSIVE"
        if d["14"]["blocks"]>=30:
            if min(d["14"]["upper"])<0:
                d["decision"] = "REJECT_OBSERVED"
            elif (p<.05 and d["recent"]>0 and all(min(d[str(k)].get("lo",[-1]))>0 for k in (28,56))
                  and not any(d[r][key] for r in ("query","growth") for key in ("unknown","risk","capacity"))):
                d["decision"] = "FORWARD_RESEARCH_ONLY"
        print(d["h"],d["decision"],d["query"],d["14"],flush=True)
    for name,items,cols in [("years",yearly,"h rule year days known net stress"),
                            ("phases",phases,"h rule hour tickets known net")]:
        pd.DataFrame(items,columns=cols.split()).to_csv(W/(name+".csv"),index=False)
    save("results.json",results)


def run():
    data = market()
    print("markets",len(data),flush=True)
    picks = select(np.load(W/"signals.npy"),read(M/"symbols.json"),data)
    picks.to_csv(W/"picks.csv",index=False)
    save("manifest.json",{str(p):sha(p) for p in [
        Path(__file__),W/"market.json",W/"signals.npy",W/"picks.csv",
        C/"funding/mapping.json",BH/"perp_mapping.json",W/"downloads.json",
        W/"catalog.xml",W/"catalog2.xml",W.parent/"exp04/replay/inputs.json",
        APP.parents[1]/"docs/specs/binance-demo-exp-f01.md"]})
    analyse(picks,data)
