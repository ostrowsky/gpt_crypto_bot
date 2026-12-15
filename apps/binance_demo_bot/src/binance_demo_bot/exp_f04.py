"""Frozen F01 futures attribution, in USDT. No live or exchange APIs."""
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import exp_f01 as f

OUT = f.W.parent/"exp-f04"
SIDES = ("short","long")
N = (f.CUT-f.LO)//96


def save(name, obj):
    (OUT/name).write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf8")


def check(actual, expected):
    for k,v in actual.items():
        if expected.get(k)!=v:
            raise ValueError("digest mismatch "+k)


def verified():
    files = f.read(f.W/"checksums.json")
    manifest = f.read(f.W/"manifest.json")
    check({str(p):f.sha(p) for p in map(Path,manifest)},manifest)
    keys = ["manifest.json","picks.csv","results.json","market.json"]
    for h in f.H:
        for r in ("growth","query"):
            keys.extend(f"{kind}-{r}-{h}.csv" for kind in ("tickets","daily"))
    check({k:f.sha(f.W/k) for k in keys},files)
    return pd.read_csv(f.W/"picks.csv",keep_default_na=False)


def assemble():
    """Only read F01 inputs, cache selected symbols under this experiment."""
    OUT.mkdir(exist_ok=True)
    picks = verified()
    selected = (set(picks.short)|set(picks.long)|{"BTCUSDT"})-{""}
    archives, src = defaultdict(list),defaultdict(list)
    for key in sorted(f.read(f.W/"downloads.json")):
        p = f.W/"archive"/Path(key).name
        archives[tuple(p.name.rsplit("-",3)[:2])].append(p)
    for rec in f.sources():
        if rec[1] in selected:
            src[rec[1]].append(rec)
    expected = f.read(f.W/"market.json")
    folder = OUT/"data"
    folder.mkdir(exist_ok=True)

    def one(s):
        parts = [[],[]]
        hashes = {}
        for era,_,name,p,r,start,end in src[s]:
            for k,file in enumerate((p,r)):
                raw = f.arrays(file,name,start,end,k,archives,hashes)
                t = np.asarray(raw[0],dtype="int64")
                mid = 1672531200000//f.T
                a,b = (f.LO,mid) if era=="bh" else (mid,f.CUT+k)
                use = (t>=a*f.T)&(t<b*f.T)
                if use.any():
                    values = [np.asarray(x[use],float) for x in raw[1:]]
                    if not k:
                        values[-1] *= values[-2]
                    parts[k].append([t[use]//f.T,*values])
        check(hashes,expected)
        series = [np.concatenate(v) for piece in parts for v in zip(*piece)]
        if len(series)!=7 or any(np.any(np.diff(series[j])<=0) for j in (0,5)):
            raise ValueError(s)
        target = folder/(s+".npz")
        np.savez(target,*series)
        return s,f.sha(target),hashes

    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(one,sorted(selected)))
    save("sources.json",{k:v for _,_,hashes in rows for k,v in hashes.items()})
    save("cache.json",{s:d for s,d,_ in rows})
    print("verified contracts",len(rows),flush=True)


def admit(t,q,ft,tick):
    i = t.searchsorted(tick)
    k = ft.searchsorted(tick)
    if i<4 or k==0 or tick-ft[k-1]>32:
        return False
    v = q[i-4:i]
    return bool(t[i-4]==tick-4 and v.min()>=25000 and v.sum()>=250000)


def leg(data,entry,length,usd,sign):
    result = f.path(data,entry,length,usd,sign)
    if result is None:
        return None
    price,fund,cost,_,risk = result
    i = data[0].searchsorted(entry)
    ratio = cost[[0,-1]]*1000/data[4][[i,i+length]]
    return price,fund,cost,*ratio,risk


def post(day,offset,values):
    ix = np.arange(offset,offset+len(values[0]))
    for j,v in enumerate(values[:3]):
        np.add.at(day[:,j],(ix-int(j==0))//96,v)


def same(x,y):
    np.testing.assert_allclose(x,y,rtol=0,atol=1e-7,equal_nan=True)


def mask(x,size):
    n = len(x)//size*size
    keep = np.zeros(len(x),bool)
    keep[:n] = np.repeat(np.isfinite(x[:n]).all(1).reshape(-1,size).all(1),size)
    return keep


def decision(primary,btc,p):
    rows = [row for series in (primary,btc) for row in series.values()]
    if min(row["blocks"] for row in rows)<30:
        return "INCONCLUSIVE"
    if p<.05 and all(min(series[k]["lo"])>0 for series in (primary,btc) for k in (28,56)):
        return "FUTURE_STUDY_ONLY"
    return "NOT_SHOWN"


def load(s):
    with np.load(OUT/"data"/(s+".npz")) as z:
        return s,tuple(z[k] for k in z.files)


def eligible(data,t):
    return admit(data[0],data[4],data[5],t)


def series(arr):
    price,fund,cost = arr.T
    return np.column_stack([price,fund,cost,price+fund-cost,price+fund-2*cost])


def replay(h,rule,picks,data):
    length,usd = 4*h,10000/h
    ref = pd.read_csv(f.W/f"tickets-{rule}-{h}.csv")
    grid = picks[(picks.rule==rule)&(picks.tick+1+length<f.CUT)]
    chosen = grid[grid.short!=""]
    keys = ["tick","short","long"]
    pd.testing.assert_frame_equal(chosen[keys].reset_index(drop=True),ref[keys])
    day = np.zeros((2,N,3))
    btc = np.zeros((N,3))
    tickets, fills = [],[]
    for tick in grid.loc[grid.spot==0,"tick"]:
        j = tick+1-f.LO
        day[:,j//96:(j+length)//96+1] = np.nan
    for row in ref.itertuples(index=False):
        t = row.tick
        start = t+1
        offset = start-f.LO
        span = slice(offset//96,(offset+length)//96+1)
        paths = []
        for side,sgn in zip(SIDES,(-1,1)):
            symbol = getattr(row,side)
            v = data[symbol]
            if not eligible(v,t):
                raise ValueError(("ineligible",symbol,t))
            paths.append(leg(v,start,length,usd,sgn))
        known = all(v is not None for v in paths)
        if known!=(row.state=="known"):
            raise ValueError(("state",t))
        if not known:
            day[:,span] = np.nan
            tickets.append((t,row.short,row.long,"unknown"))
            continue
        totals = np.array([[x.sum() for x in v[:3]] for v in paths])
        same(totals.sum(0),[row.price,row.fund,row.cost])
        if (any(max(v[3:5])>.01 for v in paths)!=row.capacity or
                any(v[-1] for v in paths)!=row.risk):
            raise ValueError(("risk",t))
        record = [t,row.short,row.long,"known"]
        for j,v in enumerate(paths):
            post(day[j],offset,v)
            record.extend([*totals[j],*v[3:]])
            for dx,part in zip((0,length),v[3:5]):
                fills.append((start+dx,getattr(row,SIDES[j]),SIDES[j],part))
        if rule=="query":
            b = data["BTCUSDT"]
            base = leg(b,start,length,usd,1) if eligible(b,t) else None
            if base is None:
                btc[span] = np.nan
            else:
                post(btc,offset,base)
        tickets.append(record)
    cols = keys+["state"]+[s+"_"+k for s in SIDES for k in
                           ("price","fund","cost","entry","exit","risk")]
    tickets = pd.DataFrame(tickets,columns=cols)
    tickets.to_csv(OUT/f"tickets-{rule}-{h}.csv",index=False)
    flow = pd.DataFrame(fills,columns=["tick","symbol","side","participation"])
    agg = flow.groupby(["tick","symbol"]).participation.agg(["sum","size"])
    agg[agg["sum"]>.01].to_csv(OUT/f"capacity-{rule}-{h}.csv")
    print(rule,h,len(ref),"aggregate breaches",int((agg["sum"]>.01).sum()),
          "of",len(agg),flush=True)
    original = pd.read_csv(f.W/f"daily-{rule}-{h}.csv")
    if not pd.to_datetime(original.date).equals(pd.Series(pd.date_range("2020-01-01",periods=N))):
        raise ValueError("calendar")
    x = [series(d) for d in day]
    same(x[0]+x[1],original[["price","fund","cost","net","stress"]].values)
    return x,[series(btc*[-1,-1,1]),series(btc)]


def summarize(h,q,g,b,reference):
    names = ("price","fund","cost","net","stress")
    daily = pd.DataFrame({"date":pd.date_range("2020-01-01",periods=N)})
    for tag,legs in [("query",q),("growth",g),("btc",b)]:
        for side,x in zip(SIDES,legs):
            for i,name in enumerate(names):
                daily[f"{tag}_{side}_{name}"] = x[:,i]
    primary = np.column_stack([q[0][:,3],g[0][:,3]])
    keep = mask(primary,14)
    same(keep.sum(),14*reference["14"]["blocks"])
    same((q[0]+q[1])[keep,3].mean(),reference["14"]["mean"][0])
    daily["primary"] = keep
    bench = np.column_stack([primary,b[0][:,3]])
    common = mask(bench,14)
    daily["benchmark"] = common
    daily.to_csv(OUT/f"daily-{h}.csv",index=False)
    rows = []
    for side,x,y,z in zip(SIDES,q,g,b):
        test = np.column_stack([x[:,3],x[:,4],x[:,3]-y[:,3]])
        test[~np.isfinite(primary).all(1)] = np.nan
        extra = (x[:,3]-z[:,3])[:,None]
        extra[~np.isfinite(bench).all(1)] = np.nan
        main,comp = [{k:f.statistics(a,k) for k in (14,28,56)} for a in (test,extra)]
        p = max(main[14]["p"]+comp[14]["p"]) if min(keep.sum(),common.sum())>=420 else 1.
        draw = []
        for idx in np.split(np.where(keep)[0],np.where(np.diff(np.where(keep)[0])>1)[0]+1):
            eq = np.r_[0,x[idx,3].cumsum()]
            draw.append(float((np.maximum.accumulate(eq)-eq).max()))
        rows.append(dict(h=h,side=side,days=int(keep.sum()),btc_days=int(common.sum()),
                         wins=int((x[keep,3]>0).sum()),segment_drawdown=max(draw),
                         **dict(zip(names,x[keep].mean(0).tolist())),
                         growth=float(y[keep,3].mean()),btc=float(z[common,3].mean()),
                         common_net=float(x[common,3].mean()),primary=main,benchmark=comp,p=p))
    return rows


def run():
    picks = verified()
    cache = f.read(OUT/"cache.json")
    check(f.read(OUT/"sources.json"),f.read(f.W/"market.json"))
    check({s:f.sha(OUT/"data"/(s+".npz")) for s in cache},cache)
    with ThreadPoolExecutor(4) as pool:
        data = dict(pool.map(load,cache))
    rows,years,phases = [],[],[]
    for r in f.read(f.W/"results.json"):
        h = r["h"]
        q,b = replay(h,"query",picks,data)
        g,_ = replay(h,"growth",picks,data)
        rows.extend(summarize(h,q,g,b,r))
        daily = pd.read_csv(OUT/f"daily-{h}.csv")
        t = pd.read_csv(OUT/f"tickets-query-{h}.csv")
        for side in SIDES:
            for y,d in daily[daily.primary].groupby(daily.date.str[:4]):
                v = d["query_"+side+"_net"]
                years.append((h,side,y,len(v),v.sum(),v.mean()))
            for hour,v in t.groupby(t.tick%96//4):
                net = v[side+"_price"]+v[side+"_fund"]-v[side+"_cost"]
                phases.append((h,side,hour,len(v),int(net.count()),net.sum()))
    for d,p in zip(rows,f.holm([d["p"] for d in rows])):
        d["holm"] = float(p)
        d["verdict"] = decision(d["primary"],d["benchmark"],p)
    save("statistics.json",rows)
    pd.DataFrame(rows).drop(columns=["primary","benchmark"]).to_csv(OUT/"summary.csv",index=False)
    for name,items,cols in [("years",years,"h side year days sum mean"),
                            ("phases",phases,"h side hour tickets known sum")]:
        pd.DataFrame(items,columns=cols.split()).to_csv(OUT/(name+".csv"),index=False)
    save("manifest.json",{str(p):f.sha(p) for p in [
        Path(__file__),f.W/"checksums.json",f.W/"manifest.json",OUT/"cache.json",
        OUT/"sources.json",f.APP.parents[1]/"docs/specs/binance-demo-exp-f04.md"]})
