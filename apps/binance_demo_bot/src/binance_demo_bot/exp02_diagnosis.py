"""EXP-02.7 retrospective diagnosis only, no policy selection."""
import csv
import hashlib
import json
from collections import Counter
from functools import lru_cache
import numpy as np
import exp02_stability as s
from exp02_timing import START,N,ex,digest,neighbors,pick

ROOT = ex.ROOT/"diagnosis"
BAD = np.array([s.lever(sym) for sym in ex.SYMBOLS])


def daily(path):
    return np.diff(np.r_[100.,path])


def rate(n,d):
    return n/d if d else None


def future(x):
    levels = np.cumprod(1+x,axis=0)
    peak = np.maximum.accumulate(np.maximum(1,levels),axis=0)
    fall = levels<=peak*.92
    hit = fall.any(0)&np.isfinite(levels[-1])
    hours = np.where(hit,(fall.argmax(0)+1)*3,48.)
    return levels[7]-1,np.where(np.isfinite(levels[-1]),hours,np.nan),hit


def correlation(x,y):
    ok = np.isfinite(x)&np.isfinite(y)
    if ok.sum()<80 or not x[ok].std() or not y[ok].std():
        return np.nan
    return np.corrcoef(x[ok],y[ok])[0,1]


def hold(a,trade):
    buys = [f for f in trade["fills"] if f[2]>0]
    if not buys or len(a)<=576 or not np.isfinite(a[:577,0]).all():
        return None
    b = a.copy()
    b[:,2] = np.inf
    b[buys[-1][0]+1:3,4] = 0.
    r = ex.trade(b,"C")
    assert [f for f in r["fills"] if f[2]>0]==buys
    return r["net"]


def inputs():
    ids,peers,scores = (x[::6] for x in s.inputs())
    clean = (ids>=0)&~BAD[ids]&~BAD[peers]
    return ids,peers,scores,clean


def prepare(worker,total):
    ROOT.mkdir(exist_ok=True)
    ex.archive = lru_cache(260)(ex.archive.__wrapped__)
    ids,peers,scores,clean = inputs()
    orders = json.loads((s.ROOT/"35-clean0.json").read_text())["carry"]["orders"]
    actual = {o["j"]//6:o for o in orders}
    assert len(actual)==len(orders)
    for i in range(worker,185,total):
        result = {}
        for j in range(i*112,(i+1)*112):
            if not clean[j]:
                continue
            sid = ids[j]
            entry = 36*j+1
            remain = N*36-entry
            n = min(remain,610)
            while True:
                a = ex.bars(sid,START+entry,n)
                r = ex.trade(a,"C")
                q = ex.trade(a,"C",True) if j in actual else r
                force = hold(a,q) if j in actual else None
                if n>=remain or ((q["net"] is not None or len(q["marks"])<n)
                                 and (j not in actual or force is not None or not q["bought"]
                                      or not np.isfinite(a[:,0]).all())):
                    break
                n = min(n*3,remain)
            if j in actual:
                o = actual[j]
                assert o["entry"]==entry and o["symbol"]==ex.SYMBOLS[sid] and scores[j]>.0035
                assert all(o[k]==q[k] for k in ("net","bought","fills","gaps"))
            result[j] = dict(symbol=ex.SYMBOLS[sid],sha256=hashlib.sha256(a.tobytes()).hexdigest(),
                             bars=n,net=r["net"],bought=r["bought"],hold=force,actual=j in actual)
        (ROOT/f"{i:03}.json").write_text(json.dumps(result,allow_nan=False))
        if i%30==worker:
            print(i,flush=True)



def write(name,rows):
    with (ROOT/name).open("w",encoding="utf8",newline="") as stream:
        out = csv.DictWriter(stream,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows({k:None if isinstance(v,(float,np.floating)) and not np.isfinite(v) else v
                       for k,v in r.items()} for r in rows)


def verify():
    sources = {}
    for folder,files in [(s.tm.ROOT,["panel.npz","scores.npy"]),
                         (ex.ROOT/"controls",["returns.npy","factors.npy"]),
                         (s.ROOT,["periods.csv","22-base0.json","35-base0.json","35-clean0.json"])]:
        stamps = {line[66:]:line[:64] for line in (folder/"sha256.txt").read_text().splitlines()}
        for name in files:
            path = folder/name
            sha = digest(path)
            assert sha==stamps[name]
            sources[str(path.relative_to(ex.ROOT))] = sha
    old = []
    for i in range(185):
        file = ex.old.ROOT/f"22-{i:03}.json"
        sources["exp01/"+file.name] = digest(file)
        old.extend(json.loads(file.read_text())["base/0"][0])
    assert len(old)==2590 and abs(old[-1]-227.39590528042297)<1e-7
    with (s.ROOT/"periods.csv").open() as f:
        checks = {(r["policy"],r["mode"],r["group"]):float(r["net"])
                  for r in csv.DictReader(f) if r["dimension"]=="year"}
    years = np.array([ex.date(START+i*288)[:4] for i in range(2590)])
    bridge = {y:dict(year=y,days=sum(years==y),original=daily(old)[years==y].sum()) for y in sorted(set(years))}
    assert round(bridge["2025"]["original"],2)==-30.90
    for tag,mode in [("22-base0","fixed"),("35-base0","fixed"),("35-clean0","fixed"),("35-clean0","carry")]:
        q = json.loads((s.ROOT/(tag+".json")).read_text())[mode]
        assert len(q["daily"])==2590 and q["net"] is not None
        for y,b in bridge.items():
            value = daily(q["daily"])[years==y].sum()
            assert abs(value-checks[tag,mode,y])<1e-7
            b[tag+"_"+mode] = value
    write("bridge.csv",list(bridge.values()))
    (ROOT/"sources.json").write_text(json.dumps(sources,indent=2))
    return years,q,bridge


def market():
    years,q,_ = verify()
    ids,peers,p,clean = inputs()
    bought = {o["j"]//6 for o in q["orders"] if o["bought"]>0}
    data = ex.ROOT/"controls"
    ret = np.load(data/"returns.npy",mmap_mode="r")
    fac = np.load(data/"factors.npy",mmap_mode="r")[240:]
    a = np.vstack([ret[240:],np.full((16,len(BAD)),np.nan)])
    shape = (N,len(BAD))
    day = np.full(shape,np.nan)
    duration = np.full(shape,np.nan,dtype=np.float32)
    stopped = np.zeros(shape,bool)
    past = np.full(N,np.nan)
    later = past.copy()
    for i in range(185):
        j = i*112
        group = slice(j,j+112)
        edge,strength = neighbors(ret[j:j+240])
        np.testing.assert_equal(pick(a[group],edge,strength),ids[group])
        w = np.lib.stride_tricks.sliding_window_view(a[j+1:j+128],16,axis=0)
        day[group],duration[group],stopped[group] = future(np.moveaxis(w,-1,0))
        for sid in set(ids[group][clean[group]]):
            mask = ids[group]==sid
            other = edge[sid]
            assert np.all(peers[group][mask]==other)
            past[group][mask] = strength[sid]
            later[group][mask] = correlation(a[group,sid],a[group,other])
    labels = []
    for j in np.flatnonzero(clean):
        sid = ids[j]
        labels.append(dict(j=j,date=ex.date(START+j*36),symbol=ex.SYMBOLS[sid],peer=ex.SYMBOLS[peers[j]],
                           score=p[j],pass_ml=int(p[j]>.0035),bought=int(j in bought),past=past[j],
                           later=later[j],next3=a[j+1,sid],next24=day[j,sid]))
    write("labels.csv",labels)
    fixed = np.isfinite(a[np.flatnonzero(years=="2024")[0]*8])&~BAD
    summaries = []
    for y in sorted(set(years)):
        js = np.flatnonzero(np.repeat(years==y,8))
        for tag,eligible in (("market",~BAD),("start2024",fixed)):
            if tag=="start2024" and y<"2024":
                continue
            v = np.isfinite(a[js])&eligible
            known = v&np.isfinite(day[js])
            leaders = known&(day[js]>=.10)
            impulsive = v&(a[js]>=.02)
            measured = impulsive&np.isfinite(duration[js])
            signals = js[clean[js]&eligible[ids[js]]]
            winners = signals[day[signals,ids[signals]]>=.10]
            admitted = winners[p[winners]>.0035]
            f = fac[js][v]
            summaries.append(dict(year=y,cohort=tag,marks=len(js),population=v.sum(),known=known.sum(),
                leaders=leaders.sum(),leader_marks=leaders.any(1).sum(),early=len(winners),
                admitted=len(admitted),captured=sum(j in bought for j in admitted),
                impulses=impulsive.sum(),measured=measured.sum(),hours=duration[js][measured].mean(),
                intact=(~stopped[js][measured]).sum(),factor_n=np.isfinite(f).all(1).sum(),
                turnover=np.expm1(np.nanmedian(f[:,0])),vol=np.exp(np.nanmedian(f[:,1])),
                raw=sum(ids[js]>=0) if tag=="market" else None,clean=len(signals),
                corr_prior=np.nanmedian(past[signals]),corr_after=np.nanmedian(later[signals]),
                corr_known=np.isfinite(later[signals]).sum()))
    write("market.csv",summaries)



def summarize():
    _,q,bridge = verify()
    trades = {o["j"]//6:o for o in q["orders"]}
    rows = {int(k):v for i in range(185) for k,v in
            json.loads((ROOT/f"{i:03}.json").read_text()).items()}
    assert {j for j,v in rows.items() if v["actual"]}==set(trades)
    with (ROOT/"labels.csv").open(encoding="utf8") as f:
        labels = {int(v["j"]):v for v in csv.DictReader(f)}
    assert set(labels)==set(rows)
    busy = 0
    entries,signals = [],[]
    for j,r in sorted(rows.items()):
        label = labels[j]
        assert label["symbol"]==r["symbol"]
        admitted = int(label["pass_ml"])
        reason = "rejected"
        if admitted:
            reason = "end" if j>=N-16 else "busy" if j*36<busy else "risk"
        if j in trades:
            assert admitted and reason=="risk"
            o = trades[j]
            reason = "bought" if o["bought"] else "empty"
            if o["bought"]:
                sales = [f[0] for f in o["fills"] if f[2]<0]
                busy = o["entry"]+max(sales)+1
                fees = sum(v[3] for v in o["fills"])
                assert abs(sum(v[1]*v[2] for v in o["fills"])+fees+o["net"])<1e-7
                paired = r["hold"] is not None and not o["gaps"]
                entries.append(dict(j=j,date=label["date"],symbol=r["symbol"],net=o["net"],
                    fees=fees,early=int(min(sales)<576),hours=(max(sales)+1)/12,
                    gaps=o["gaps"],hold=r["hold"] if paired else None,
                    advantage=o["net"]-r["hold"] if paired else None))
        assert int(label["bought"])==(reason=="bought")
        signals.append(dict(label,reason=reason,shadow=r["net"],shadow_bought=r["bought"]))
    write("decisions.csv",signals)
    write("entries.csv",entries)
    flow,results,assets = [],[],[]
    for y,b in bridge.items():
        sy = [v for v in signals if v["date"][:4]==y]
        for flag in (0,1):
            sample = [v for v in sy if int(v["pass_ml"])==flag]
            known = [v for v in sample if v["shadow"] is not None]
            filled = [v for v in known if v["shadow_bought"]>0]
            profits = [v["shadow"] for v in filled]
            line = dict(year=y,ml=flag,signals=len(sample),known=len(known),filled=len(filled),
                        positive=sum(x>0 for x in profits),negative=sum(x<0 for x in profits),
                        mean=rate(sum(profits),len(profits)))
            for k in ("next3","next24"):
                values = [float(v[k]) for v in sample if v[k]]
                line[k+"_n"] = len(values)
                line[k+"_up"] = sum(x>0 for x in values)
                line[k+"_mean"] = rate(sum(values),len(values))
            counts = Counter(v["reason"] for v in sample)
            for reason in ("rejected","busy","risk","end","empty","bought"):
                line[reason] = counts[reason]
            flow.append(line)
        e = [v for v in entries if v["date"][:4]==y]
        pnl = sorted([v["net"] for v in e],reverse=True)
        by = Counter()
        for v in e:
            by[v["symbol"]] += v["net"]
        for sym,value in sorted(by.items(),key=lambda pair:pair[1]):
            assets.append(dict(year=y,symbol=sym,net=value,count=sum(v["symbol"]==sym for v in e)))
        stops = [v for v in e if v["early"] and not v["gaps"]]
        delta = [v["advantage"] for v in stops if v["advantage"] is not None]
        pos = [x for x in pnl if x>0]
        neg = [x for x in pnl if x<0]
        calendar = b["35-clean0_carry"]
        results.append(dict(year=y,net=calendar,orders=len(e),entry_net=sum(pnl),
            boundary=calendar-sum(pnl),fees=sum(v["fees"] for v in e),
            wins=len(pos),won=sum(pos),losses=len(neg),lost=sum(neg),
            top5=sum(pnl[:5]),bottom5=sum(pnl[-5:]),worst5_assets=sum(sorted(by.values())[:5]),
            hours=np.mean([v["hours"] for v in e]),gaps=sum(v["gaps"]>0 for v in e),
            early=len(stops),paired=len(delta),better=sum(d>0 for d in delta),
            worse=sum(d<0 for d in delta),stop_advantage=sum(delta) if delta else None))
    assert abs(sum(v["boundary"] for v in results))<1e-7
    write("flow.csv",flow)
    write("annual.csv",results)
    write("assets.csv",assets)
    files = sorted(p for p in ROOT.iterdir() if p.suffix in (".csv",".json"))
    (ROOT/"sha256.txt").write_text("".join(digest(f)+"  "+f.name+"\n" for f in files))
