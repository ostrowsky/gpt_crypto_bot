"""Post-selection validation of H09, offline only."""
import csv
import json
import hashlib
from functools import lru_cache
from itertools import product
import numpy as np
import exp02_h05_h10 as m
from exp02_h05_h10 import START,N,ex,prev
from exp02_stability import tm,trim,attribute
from exp02_costs import reprice,COSTS

ROOT = ex.ROOT/"validation09"
GRID = tuple(product(range(6),range(1,7)))
MODES = ("carry","fixed","strict")


def panel():
    stamps = prev.checksum(tm.ROOT)
    for file in ("panel.npz","scores.npy"):
        assert prev.digest(tm.ROOT/file)==stamps[file]
    with np.load(tm.ROOT/"panel.npz") as f:
        ids,peers,x = f["ids"],f["peers"],f["x"]
    score = np.load(tm.ROOT/"scores.npy")
    mask = (ids>=0)&~m.d.BAD[ids]&~m.d.BAD[peers]&(score>.0035)
    mask[:,-16:] = False
    return ids,peers,x,score,mask


def prepare(worker,total):
    ROOT.mkdir(exist_ok=True)
    ids,_,_,_,mask = panel()
    ex.archive = lru_cache(320)(ex.archive.__wrapped__)
    for i in range(worker,185,total):
        paths = {}
        for phase,j in zip(*np.where(mask[:,i*112:i*112+112])):
            j = int(j+i*112)
            tick = j*36+int(phase)*6+1
            length = min(620,N*36-tick)
            a = ex.bars(ids[phase,j],START+tick,length)
            paths[f"{phase}-{j}"] = a
        np.savez(ROOT/f"bars{i:03}.npz",**paths)
        if i%30==worker:
            print(i,flush=True)



def write(name,header,rows):
    with (ROOT/name).open("w",newline="",encoding="utf8") as stream:
        w = csv.writer(stream)
        w.writerow(header.split())
        for row in rows:
            w.writerow([None if isinstance(v,(float,np.floating)) and not np.isfinite(v) else v for v in row])


def lags(a,t):
    return a[t[:,None]-8*np.arange(8)]


def minimum(size,cost):
    return size+np.maximum(.1,size*cost/20000)


def shuffle(amount,eligible,seed):
    out = amount.copy()
    rng = np.random.default_rng(seed)
    for j in range(0,len(amount),112):
        ix = np.flatnonzero(eligible[j:j+112])+j
        out[ix] = rng.permutation(amount[ix])
    return out


def bounds(values,base):
    a = np.asarray(values)
    count = sum(a>=base)+1
    return count/(len(a)+1),(count+sum(~np.isfinite(a)))/(len(a)+1)


def top(base,h09):
    delta = {k:h09.get(k,0)-base.get(k,0) for k in set(base)|set(h09)}
    return sorted((k for k in delta if delta[k]>0),key=lambda k:(-delta[k],k))[:5]


def features():
    ids,peers,x,p,mask = panel()
    stamps = prev.checksum(tm.ROOT)
    # Aggregate breadth with one symbol in memory.
    shape = ids.shape
    positive = np.zeros(shape,int)
    known = np.zeros(shape,int)
    feed = np.full((*shape,16),np.nan)
    feed[:,:,:9] = x
    feed[:,:,9] = p
    for sid,sym in enumerate(ex.SYMBOLS):
        if m.d.BAD[sid]:
            continue
        source = tm.ROOT/f"s{sid}.npz"
        assert prev.digest(source)==stamps[source.name]
        r = np.full((6,N+240),np.nan)
        with np.load(source) as f:
            u = f["u"]
            r[u%6,u//6] = f["r"]
        a = np.lib.stride_tricks.sliding_window_view(r[:,233:],8,axis=1)
        growth = np.prod(1+a,axis=2)
        positive += growth>1
        known += np.isfinite(growth)
        for col,which in ((14,ids),(15,peers)):
            ph,j = np.where((which==sid)&mask)
            feed[ph,j,col] = r[ph,j+240]
        ph,j = np.where((ids==sid)&mask)
        if not len(j):
            continue
        file = ex.SOURCE/"h04"/(hashlib.sha256(sym.encode()).hexdigest()+".npy")
        assert prev.digest(file)==json.loads(file.with_suffix(".json").read_text())["digest"]
        q = np.load(file,mmap_mode="r")
        tick = q[:,0].astype(int)
        slot = (tick//2-START//6)+1440
        ok = (tick%2==0)&(slot>=0)&(slot<(N+240)*6)
        volume = np.full((6,N+240),np.nan,dtype=np.float32)
        volume[slot[ok]%6,slot[ok]//6] = q[ok,5]
        vol = np.full_like(volume,np.nan)
        vol[slot[ok]%6,slot[ok]//6] = np.log(np.maximum(q[ok,7],1e-9))
        feed[ph,j,11] = volume[ph,j+240]
        feed[ph,j,12] = vol[ph,j+240]
        for phase in np.unique(ph):
            k = j[ph==phase]
            feed[phase,k,13] = prev.relative(lags(volume[phase],k+240))
    feed[:,:,10] = np.divide(positive,known,out=np.full(shape,np.nan),where=known>=30)
    with np.load(prev.ROOT/"features.npz") as f:
        js,train_x,y = f["js"],f["x"],f["y"]
        np.testing.assert_equal(mask[0,:-16],f["Clean35"][:-16])
        chosen = mask[0,js]
        np.testing.assert_allclose(feed[0,js[chosen]],train_x[chosen],atol=1e-10)
    sizes = np.full(shape,30.)
    prob = np.full(shape,np.nan)
    for i in range(185):
        cut = i*112
        train = prev.mature(js,cut)&np.isfinite(y)
        n = train.sum()
        pos = y[train].sum()
        if n<500 or min(pos,n-pos)<20:
            continue
        ph,j = np.where(mask[:,cut:cut+112])
        j += cut
        if len(j):
            pred = prev.predict(train_x[train],y[train],feed[ph,j])
            prob[ph,j] = pred
            sizes[ph,j] = np.where(pred<pos/n,15.,np.where(pred<2*pos/n,30.,45.))
    with np.load(prev.ROOT/"prob.npz") as f:
        np.testing.assert_allclose(prob[0,js[chosen]],f["prob"][chosen],atol=1e-9)
    np.savez(ROOT/"plan.npz",ids=ids,mask=mask,sizes=sizes,prob=prob)



def load(phase):
    with np.load(ROOT/"plan.npz") as f:
        ids,mask,sizes = [f[k][phase] for k in ("ids","mask","sizes")]
    data = {}
    for i in range(185):
        with np.load(ROOT/f"bars{i:03}.npz") as f:
            for j in np.flatnonzero(mask[112*i:112*i+112])+112*i:
                data[int(j)] = f[f"{phase}-{j}"]
    return ids,mask,sizes,data


def engine(phase,delay,pack):
    ids,mask,_,data = pack
    shift = phase*6

    @lru_cache(None)
    def trade(j,stake,resume):
        n = N*36-36*j-shift-delay
        a = data[j][delay-1:]
        while True:
            v = ex.trade(a,"C",resume,stake=stake)
            if v["net"] is not None or len(v["marks"])<len(a) or len(a)==n:
                v["marks"] = np.array(v["marks"])
                return v
            a = ex.bars(ids[j],START+36*j+shift+delay,min(len(a)*4,n))

    @lru_cache(None)
    def result(j,stake,strict,cost):
        r = trade(j,stake,False)
        limit = 4032-(j%112)*36-shift-delay
        if strict and len(r["marks"])>limit:
            r = ex.trade(data[j][delay-1:delay-1+limit],"C",stake=stake)
            if len(r["marks"])==len(data[j])-delay+1 and limit>len(r["marks"]):
                r = ex.trade(ex.bars(ids[j],START+36*j+shift+delay,limit),"C",stake=stake)
        elif not strict and r["net"] is None:
            r = trade(j,stake,True)
        return reprice(r,cost)

    def play(size,cost=22,allowed=None,other=None):
        chosen = np.where(mask if allowed is None else mask&allowed,ids,-1)
        def single(mode,start,size):
            end = start+112 if mode=="strict" else N
            g = tm.portfolio(chosen[start:end],shift,delay,mode=="carry",START+start*36,
                             minimums=minimum(size[start:end],cost))
            try:
                j = next(g)
                while True:
                    j = g.send(result(start+j,float(size[start+j]),mode=="strict",cost))
            except StopIteration as done:
                return done.value
        fixed = size if other is None else other
        return dict(carry=single("carry",0,size),fixed=single("fixed",0,fixed),
                    strict=[single("strict",i*112,fixed) for i in range(185)])
    return play


def persist(key,record):
    import gzip
    with gzip.open(ROOT/(key+".gz"),"wt",compresslevel=1) as f:
        json.dump(record,f,allow_nan=False)


def read(key):
    import gzip
    with gzip.open(ROOT/(key+".gz"),"rt") as f:
        return json.load(f)


def verify(record,name):
    file = m.ROOT/(name+".json")
    assert prev.digest(file)==prev.checksum(m.ROOT)[file.name]
    old = json.loads(file.read_text())
    for r in [old["carry"],old["fixed"],*old["strict"]]:
        for o in r["orders"]:
            o["j"] //= 6
    assert old==record


def timing(worker,total):
    for phase in range(worker,6,total):
        pack = load(phase)
        for delay in range(1,7):
            play = engine(phase,delay,pack)
            for name,size in (("Clean35",np.full(N,30.)),("H09",pack[2])):
                rec = play(size)
                if phase==0 and delay==1:
                    verify(rec,name)
                persist(f"time-{phase}-{delay}-{name}",rec)
            del play
            print(phase,delay,flush=True)
        del pack



def costs():
    pack = load(0)
    play = engine(0,1,pack)
    for cost in COSTS:
        for name,size in (("Clean35",np.full(N,30.)),("H09",pack[2])):
            r = play(size,cost)
            if cost==22:
                assert r==read("time-0-1-"+name)
            persist(f"cost-{cost}-{name}",r)
            print(cost,name,r["carry"]["net"],flush=True)


SEEDS = range(65001,65200)


def randomize(worker,total):
    _,mask,size,_data = pack = load(0)
    play = engine(0,1,pack)
    fixed = mask&(np.arange(N)%112<96)
    for seed in SEEDS[worker::total]:
        a,b = shuffle(size,mask,seed),shuffle(size,fixed,seed)
        for v,ok in ((a,mask),(b,fixed)):
            for stake in (15,30,45):
                np.testing.assert_equal(((v==stake)&ok).reshape(-1,112).sum(1),
                                        ((size==stake)&ok).reshape(-1,112).sum(1))
        persist(f"seed-{seed}",play(a,other=b))
        if (seed-65001-worker)%30==0:
            print(seed,flush=True)


def stress():
    pair = [read("time-0-1-"+name) for name in ("Clean35","H09")]
    rows,symbols = [],[]
    for mode in ("carry","fixed"):
        groups = []
        for name,record in zip(("Clean35","H09"),pair):
            orders = [o for o in record[mode]["orders"] if o["bought"]>0]
            pnl = [o["net"] for o in orders]
            groups.append(attribute(orders))
            rows.append([mode,name,len(pnl),sum(pnl),*[trim(pnl,f) for f in (.01,.05,.10)]])
        b,h = groups
        for sym in sorted(set(b)|set(h)):
            symbols.append([mode,sym,b.get(sym,0),h.get(sym,0),h.get(sym,0)-b.get(sym,0)])
        if mode=="carry":
            drivers = top(b,h)
    write("trim.csv","mode name count net drop1 drop5 drop10",rows)
    write("symbols.csv","mode symbol base h09 delta",symbols)
    pack = load(0)
    play = engine(0,1,pack)
    for excluded in [[symbol] for symbol in drivers]+[drivers]:
        allow = ~np.isin(pack[0],[ex.SYMBOLS.index(symbol) for symbol in excluded])
        label = excluded[0] if len(excluded)==1 else "top5"
        for name,size in (("Clean35",np.full(N,30.)),("H09",pack[2])):
            persist(f"exclude-{label}-{name}",play(size,allowed=allow))
    print(drivers)


def metrics(q):
    net = q["net"]
    if net is None:
        return [None,None,None,None,None,q["orders"][-1]["symbol"]]
    equity = np.array([100.]+q["daily"])
    assert len(equity)==2591 and abs(equity[-1]-100-net)<1e-7
    assert abs(sum(o["net"] for o in q["orders"])-net)<1e-7
    return [net,net/2590,100*np.max(1-equity/np.maximum.accumulate(equity)),
            sum(o["bought"] for o in q["orders"]),sum(o["bought"]>0 for o in q["orders"]),None]


def paired_report(tag,keys):
    pairs = [(k,[read(k+"-"+name) for name in ("Clean35","H09")]) for k in keys]
    strict = np.array([[[r["net"] for r in rec["strict"]] for rec in pair] for _,pair in pairs],float)
    valid = np.isfinite(strict).all((0,1))
    assert valid.any()
    write(tag+"-windows.csv","case block base h09 common",
          ([k,j,*strict[i,:,j],int(valid[j])] for i,(k,_) in enumerate(pairs) for j in range(185)))
    lines = []
    for i,(k,pair) in enumerate(pairs):
        b,h = strict[i][:,valid].mean(1)
        for mode in ("carry","fixed"):
            a,c = [metrics(r[mode]) for r in pair]
            delta = None if a[0] is None or c[0] is None else c[0]-a[0]
            lines.append([k,mode,*a,*c,delta,int(valid.sum()),b,h,h-b])
    write(tag+".csv","case mode base base_daily base_dd base_buys base_count base_open "
          "h09 h09_daily h09_dd h09_buys h09_count h09_open delta common strict_base strict_h09 strict_delta",lines)
    for mode in ("carry","fixed"):
        deltas = np.array([r[-5] for r in lines if r[1]==mode],float)
        print(tag,mode,"paired",np.isfinite(deltas).sum(),"wins",sum(deltas>0),
              "median",np.nanmedian(deltas),"common",valid.sum(),flush=True)



def permutation_report():
    h = read("time-0-1-H09")
    rows,matrix = [],[]
    for seed in SEEDS:
        rec = read(f"seed-{seed}")
        matrix.append([r["net"] for r in rec["strict"]])
        rows.append([seed,*metrics(rec["carry"]),*metrics(rec["fixed"])])
    write("random.csv","seed carry daily dd buys count open fixed daily_f dd_f buys_f count_f open_f",rows)
    summary = []
    for col,mode in ((1,"carry"),(7,"fixed")):
        a = np.array([r[col] for r in rows],float)
        target = h[mode]["net"]
        summary.append([mode,target,np.isfinite(a).sum(),np.nanmean(a),*np.nanpercentile(a,[5,50,95]),
                        sum(a>=target),*bounds(a,target)])
    write("permutation.csv","mode target complete mean p05 median p95 ge lower upper",summary)
    mat = np.array(matrix,float).T
    target = np.array([r["net"] for r in h["strict"]],float)
    common = np.isfinite(mat).all(1)&np.isfinite(target)
    write("random-windows.csv","block common target "+" ".join(map(str,SEEDS)),
          ([i,int(common[i]),target[i],*mat[i]] for i in range(185)))
    print("strict",common.sum(),target[common].mean(),mat[common].mean(),flush=True)


def seal():
    files = sorted(p for p in ROOT.iterdir() if p.suffix in (".json",".csv",".gz",".npz"))
    (ROOT/"sha256.txt").write_text("".join(prev.digest(f)+"  "+f.name+"\n" for f in files))
