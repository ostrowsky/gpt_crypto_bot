"""EXP-F02: offline positive settled funding filter on frozen short tickets."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd

import exp_f01 as f
import exp_f04 as legs


OUT = f.W.parent/"exp-f02"
DATES = pd.date_range("2020-01-01",periods=legs.N)


def prior(ft,r,tick):
    i = ft.searchsorted(tick)-1
    if i<0 or tick-ft[i]>32 or not np.isfinite(r[i]):
        raise ValueError("missing prior funding")
    return int(ft[i]),float(r[i])


def allowed(t,q,tick):
    i = t.searchsorted(tick)
    if i<4 or not np.array_equal(t[i-4:i],np.arange(tick-4,tick)):
        return False
    v = q[i-4:i]
    return bool(v.min()>=25000 and v.sum()>=250000)


def weights(year,phase,keep):
    return pd.Series(keep,dtype=float).groupby([year,phase]).transform("mean").to_numpy()


def breach(relative_high,fund,cost):
    equity = 2-np.asarray(relative_high)+np.cumsum(np.subtract(fund,cost))
    return bool((equity<=.01).any())


def account(rows,usd,downside=False):
    free,active,skipped,taken,missing = 10000.,[],0,0,0
    low = free
    for t,end,pnl in rows:
        free += sum(usd+p for tick,p in active if tick<=t)
        active = [(tick,p) for tick,p in active if tick>t]
        if end is None:
            if downside:
                continue
            return dict(end=None,stop=t,reason="panel",taken=taken,skipped=skipped)
        if free+1e-8<usd:
            skipped += 1
            continue
        if pnl is None:
            if not downside:
                return dict(end=None,stop=t,reason="path",taken=taken,skipped=skipped)
            missing += 1
            pnl = -usd
        free -= usd
        low = min(free,low)
        active.append((end,pnl))
        taken += 1
    return dict(end=free+sum(usd+p for _,p in active),taken=taken,skipped=skipped,
                missing=missing,min_free=low)


def capacity(rows):
    totals = defaultdict(float)
    for tick,sym,part in rows:
        totals[tick,sym] += part
    return int(sum(x>.01 for x in totals.values())),len(totals)


def infer(x,size):
    n = len(x)
    good = np.isfinite(x).all(1)
    a = np.column_stack([np.where(good[:,None],x,0.),good])
    cs = np.vstack([np.zeros(a.shape[1]),np.tile(a,(2,1)).cumsum(0)])
    full,tail = divmod(n,size)
    rng = np.random.default_rng(27011)
    draws = []
    for count in [500]*39+[499]:
        j = rng.integers(n,size=(count,full+1))
        i,k = j[:,:full],j[:,-1]
        sums = (cs[i+size]-cs[i]).sum(1)+cs[k+tail]-cs[k]
        if (sums[:,-1]<=0).any():
            raise ValueError("empty draw")
        draws.append(sums[:,:-1]/sums[:,[-1]])
    b = np.concatenate(draws)
    mean = x[good].mean(0)
    p = (1+((b-mean)>=mean).sum(0))/20000
    lo,hi = np.quantile(b,[.025,.975],axis=0)
    return dict(days=int(good.sum()),blocks=int(good[:full*size].reshape(-1,size).all(1).sum()),
                mean=mean.tolist(),lo=lo.tolist(),hi=hi.tolist(),p=p.tolist())


def inputs():
    root = legs.OUT
    manifest = f.read(root/"manifest.json")
    legs.check({k:f.sha(Path(k)) for k in manifest},manifest)
    checks = f.read(root/"checksums.json")
    keys = ["manifest.json"]+[f"tickets-query-{h}.csv" for h in f.H]
    legs.check({k:f.sha(root/k) for k in keys},checks)
    picks = legs.verified().query("rule=='query'").copy()
    cache = f.read(root/"cache.json")
    names = sorted(set(picks.short)-{""})
    legs.check({s:f.sha(root/"data"/(s+".npz")) for s in names},cache)
    with ThreadPoolExecutor(4) as pool:
        data = dict(pool.map(legs.load,names))
    print("contracts",len(data),flush=True)
    return picks,data


def prepare(h,picks,data):
    ref = pd.read_csv(legs.OUT/f"tickets-query-{h}.csv")
    grid = picks[picks.tick+1+4*h<f.CUT]
    chosen = grid[grid.short!=""]
    keys = ["tick","short","long"]
    pd.testing.assert_frame_equal(chosen[keys].reset_index(drop=True),ref[keys])
    previous = []
    for row in ref.itertuples():
        t,op,hi,lo,q,ft,r = data[row.short]
        if not allowed(t,q,row.tick):
            raise ValueError("pre-trade turnover")
        previous.append(prior(ft,r,row.tick))
    ref["settled"],ref["rate"] = zip(*previous)
    ref["keep"] = ref.rate>0
    ref["year"] = pd.to_datetime(ref.tick*900,unit="s").dt.year
    ref["phase"] = ref.tick%96//4
    ref["weight"] = weights(ref.year,ref.phase,ref.keep)
    return ref,grid.loc[grid.spot==0,"tick"].to_list()


def replay(h,picks,data):
    ref,empty = prepare(h,picks,data)
    length,usd = h*4,10000/h
    day = np.zeros((3,legs.N,3))
    orders = defaultdict(list)
    fills = defaultdict(list)
    tickets = []
    for tick in empty:
        j = tick+1-f.LO
        day[:,j//96:(j+length)//96+1] = np.nan
    for row in ref.itertuples(index=False):
        t,s = row.tick,row.short
        begin = t+1
        end = begin+length
        offset = begin-f.LO
        bars = data[s]
        v = legs.leg(bars,begin,length,usd,-1)
        if row.state=="known":
            if v is None:
                raise ValueError("F04 known ticket unavailable")
            legs.same([u.sum() for u in v[:3]],[row.short_price,row.short_fund,row.short_cost])
        info = dict(tick=t,symbol=s,year=row.year,phase=row.phase,prior_tick=row.settled,
                    prior_rate=row.rate,keep=row.keep,random_weight=row.weight,
                    f04=row.state,known=v is not None)
        policies = ["all","positive"] if row.keep else ["all"]
        pnl = [None,None]
        if v is None:
            for j,w in enumerate((1,row.keep,row.weight)):
                if w:
                    day[j,offset//96:(offset+length)//96+1] = np.nan
        else:
            price,fund,cost,entry,exit_,risk = v
            for j,w in enumerate((1,row.keep,row.weight)):
                if w:
                    legs.post(day[j],offset,[x*w for x in v[:3]])
            i = bars[0].searchsorted(begin)
            op = bars[1][i]
            rel = np.r_[bars[2][i:i+length],bars[1][i+length]]/op
            net = price.sum()+fund.sum()-cost.sum()
            flags = [breach(rel,fund/usd,m*cost/usd) for m in (1,2)]
            pnl = [-usd if flag else net-j*cost.sum() for j,flag in enumerate(flags)]
            info.update(price=price.sum(),fund=fund.sum(),cost=cost.sum(),net=net,
                        entry=entry,exit=exit_,risk90=risk,base_loss=flags[0],
                        stress_loss=flags[1],shock=breach(np.maximum(rel,2.),fund/usd,cost/usd))
            for name in policies:
                fills[name].extend([(begin,s,entry),(end,s,exit_)])
        for name in policies:
            for j,amount in enumerate(pnl):
                orders[name,j].append((begin,end,amount))
        tickets.append(info)
    tickets = pd.DataFrame(tickets)
    tickets.to_csv(OUT/f"tickets-{h}.csv",index=False)
    d = pd.DataFrame({"date":DATES})
    summaries = {}
    for name,arr in zip(("all","positive","random"),day):
        cols = ["price","fund","cost","net","stress"]
        z = pd.DataFrame(legs.series(arr),columns=cols)
        d[[name+"_"+k for k in cols]] = z
        result = dict(days=int(z.net.count()),wins=int((z.net>0).sum()),**z.mean().to_dict())
        if name!="random":
            sub = tickets if name=="all" else tickets[tickets.keep]
            result.update(n=len(sub),known=int(sub.known.sum()),breaches=capacity(fills[name]),
                          over=int(((sub.entry>.01)|(sub.exit>.01)).sum()),
                          risk90=int(sub.risk90.sum()),shock=int(sub.shock.sum()),
                          reserve_loss=int(sub.base_loss.sum()),worst=float(sub.net.min()),
                          without_best5=float(sub.net.sum()-sub.net.nlargest(5).sum()))
            for j,tag in enumerate(("base","stress")):
                rows = sorted(orders[name,j]+[(k+1,None,None) for k in empty])
                result[tag+"_ledger"] = account(rows,usd)
                result[tag+"_downside"] = account(rows,usd,True)
        summaries[name] = result
    d["common"] = d[["all_net","positive_net","random_net"]].notna().all(axis=1)
    d.to_csv(OUT/f"daily-{h}.csv",index=False)
    x = np.column_stack([d.positive_net,d.positive_stress,d.positive_net-d.all_net,
                         d.positive_net-d.random_net])
    stats = {k:infer(x,k) for k in (14,28,56)}
    print(h,summaries["positive"],stats[14],flush=True)
    return dict(h=h,summary=summaries,stats=stats,empty=len(empty)),d,tickets


def run():
    OUT.mkdir(exist_ok=True)
    picks,data = inputs()
    results,years,phases,summary = [],[],[],[]
    for h in f.H:
        result,d,t = replay(h,picks,data)
        results.append(result)
        for y,v in d.groupby(d.date.dt.year):
            b = v[v.common]
            years.append((h,y,len(v),len(b),b.all_net.mean(),b.positive_net.mean(),
                          b.positive_stress.mean(),b.random_net.mean()))
        for (hour,keep),v in t.groupby(["phase","keep"]):
            phases.append((h,hour,keep,len(v),v.net.count(),v.net.mean(),v.fund.mean()))
    p = [max(d["stats"][14]["p"]) if d["stats"][14]["blocks"]>=30 else 1 for d in results]
    for d,adj in zip(results,f.holm(p)):
        s = d["summary"]["positive"]
        z = d["stats"][14]
        d["holm"] = float(adj)
        d["status"] = "NOT_SHOWN" if z["blocks"]>=30 else "INCONCLUSIVE"
        if (adj<.05 and all(min(row["lo"])>0 for row in d["stats"].values())
                and z["days"]==legs.N and not s["breaches"][0] and not s["risk90"]
                and s["stress_downside"]["end"]>10000):
            d["status"] = "FUTURE_STUDY_ONLY"
        net,stress,delta,random = z["mean"]
        summary.append([d["h"],s["n"],s["known"],z["days"],net,stress,net-delta,
                        net-random,random,z["lo"][0],z["hi"][0],adj,d["status"]])
    for file,items,columns in [
            ("years",years,"h year days common all positive stress random"),
            ("phases",phases,"h hour keep n known net_per_ticket funding_per_ticket"),
            ("summary",summary,"h admitted known days net stress original random vs_random lo hi holm status")]:
        pd.DataFrame(items,columns=columns.split()).to_csv(OUT/(file+".csv"),index=False)
    (OUT/"results.json").write_text(json.dumps(results,indent=2,allow_nan=False))
    files = [Path(__file__),legs.OUT/"manifest.json",legs.OUT/"checksums.json",
             f.APP.parents[1]/"docs/specs/binance-demo-exp-f02.md"]
    (OUT/"manifest.json").write_text(json.dumps({str(p):f.sha(p) for p in files},indent=2))
