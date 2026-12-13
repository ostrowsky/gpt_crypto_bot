"""EXP-02.5. Historical attribution and causal cross-phase controls."""
import csv
import gzip
import json
import hashlib
from collections import Counter
from functools import lru_cache
import numpy as np
import exp02_timing as tm
from exp02_timing import START,N,ex,digest

ROOT = ex.ROOT/"stability"
SIZE = 112*6


def lever(symbol):
    base = symbol.removesuffix("USDT")
    for left,right in (("UP","DOWN"),("DOWN","UP"),("BEAR","BULL"),("BULL","BEAR")):
        if base.endswith(left) and base[:-len(left)]+right+"USDT" in ex.SYMBOLS:
            return True
    return False


def available(u,j):
    k = np.searchsorted(u,j)
    return k<len(u) and u[k]==j


def regime(x):
    if not np.isfinite(x):
        return "unknown"
    return "up" if x>.1 else "down" if x<-.1 else "flat"


def trim(pnl,fraction):
    return sum(sorted(pnl,reverse=True)[int(np.ceil(len(pnl)*fraction)):])


def attribute(orders):
    by = Counter()
    for o in orders:
        by[o["symbol"]] += o["net"]
    return dict(by)


def confirm(ids):
    repeat = np.full_like(ids,-1)
    vote = repeat.copy()
    for j in np.flatnonzero(ids>=0):
        sid = ids[j]
        if j and ids[j-1]==sid:
            repeat[j] = sid
        counts = Counter(x for x in ids[max(0,j-5):j+1] if x>=0)
        if counts[sid]>=2 and all(n<counts[sid] for x,n in counts.items() if x!=sid):
            vote[j] = sid
    return repeat,vote


def inputs():
    with np.load(tm.ROOT/"panel.npz") as f:
        ids,peers = (f[k].T.ravel() for k in ("ids","peers"))
    return ids,peers,np.load(tm.ROOT/"scores.npy").T.ravel()


def check():
    ROOT.mkdir(exist_ok=True)
    ids,peers,p = inputs()
    stamps = {line[66:]:line[:64] for line in (tm.ROOT/"sha256.txt").read_text().splitlines()}
    for name in ("panel.npz","scores.npy","btc.npy"):
        assert digest(tm.ROOT/name)==stamps[name]
    assert np.all(peers[ids>=0]>=0)
    for sid in range(len(ex.SYMBOLS)):
        path = tm.ROOT/f"s{sid}.npz"
        assert digest(path)==stamps[path.name]
        with np.load(path) as f:
            u = f["u"]
        for j in np.flatnonzero((ids==sid)|(peers==sid)):
            assert available(u,j+1440)
    print("verified",sum(ids>=0),sum((ids>=0)&(p>.0022)),flush=True)


def prepare(worker,total):
    ROOT.mkdir(exist_ok=True)
    ex.archive = lru_cache(300)(ex.archive.__wrapped__)
    ids,_,p = inputs()
    for i in range(worker,185,total):
        lo = SIZE*i
        rows = {}
        for j in np.flatnonzero((ids[lo:lo+SIZE]>=0)&(p[lo:lo+SIZE]>.0022)).tolist():
            tick = (lo+j)*6+1
            remain = N*36-tick
            if remain<577 or (i==184 and j>=576):
                continue
            sid = ids[lo+j]
            n = min(610,remain)
            while True:
                a = ex.bars(sid,START+tick,n)
                r = ex.trade(a,"C")
                resumed = r if r["net"] is not None else ex.trade(a,"C",True)
                if resumed["net"] is not None or n==remain:
                    break
                n = min(remain,n*4)
            left = 4032-j*6-1
            strict = r if left>=len(a) else ex.trade(a[:left],"C")
            rows[j] = [int(sid),hashlib.sha256(a.tobytes()).hexdigest(),strict,
                       None if resumed is r and strict is r else resumed]
        with gzip.open(ROOT/f"cache{i:03}.gz","wt",compresslevel=1) as f:
            json.dump(rows,f,allow_nan=False)
        if i%30==worker:
            print(i,flush=True)



def schedules(ids,peers,p,t,mode):
    old = np.where(p>t/10000,ids,-1)
    bad = np.array([lever(s) for s in ex.SYMBOLS])
    clean = np.where(bad[ids]|bad[peers],-1,old)
    if mode!="carry":
        clean[np.arange(len(ids))%SIZE>=576] = -1
    else:
        clean[-96:] = -1
    for prefix,s in (("base",old),("clean",clean)):
        for phase in range(6):
            a = np.full_like(ids,-1)
            a[phase::6] = s[phase::6]
            if mode=="carry":
                a[-96:] = -1
            yield prefix+str(phase*30),a
    yield "union",clean
    repeat,vote = confirm(clean)
    yield "repeat",repeat
    yield "vote",vote


def compare(current,expected):
    assert all(o["j"]%6==current["orders"][0]["j"]%6 for o in current["orders"])
    orders = [dict(o,j=o["j"]//6) for o in current["orders"]]
    assert dict(current,orders=orders)==expected


def write(name,header,rows):
    with (ROOT/name).open("w",newline="",encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(header.split())
        w.writerows(rows)


def run():
    ids,peers,p = inputs()
    results,active = {},{}
    def advance(key,gen,r=None):
        try:
            active[key] = gen,gen.send(r)
        except StopIteration as end:
            results[key] = end.value
            active.pop(key,None)
    for mode in ("fixed","carry"):
        for t in (22,35):
            for name,a in schedules(ids,peers,p,t,mode):
                advance((t,name,mode),tm.portfolio(a,0,1,mode=="carry",step=6))
    for i in range(185):
        with gzip.open(ROOT/f"cache{i:03}.gz","rt") as f:
            rows = json.load(f)
        lo = i*SIZE
        for t in (22,35):
            for name,a in schedules(ids[lo:lo+SIZE],peers[lo:lo+SIZE],p[lo:lo+SIZE],t,"strict"):
                advance((t,name,i),tm.portfolio(a,0,1,False,START+4032*i,step=6))
        for key in list(active):
            strict = isinstance(key[-1],int)
            while key in active:
                gen,j = active[key]
                k = j if strict else j-lo
                if k>=SIZE:
                    break
                assert k>=0
                sid,_,one,long = rows[str(k)]
                assert ids[lo+k]==sid
                advance(key,gen,one if strict or long is None else long)
        if i%30==0:
            print(i,flush=True)
    assert not active
    for t in (22,35):
        for name,_ in schedules(ids,peers,p,t,"fixed"):
            record = dict(strict=[results[t,name,i] for i in range(185)],
                          fixed=results[t,name,"fixed"],carry=results[t,name,"carry"])
            if name.startswith("base"):
                phase = int(name[4:])//30
                file = tm.ROOT/f"run-{phase}-1-{t}.json"
                prior = json.loads(file.read_text())
                for r,q in zip(record["strict"],prior["strict"],strict=True):
                    compare(r,q)
                for mode in ("fixed","carry"):
                    compare(record[mode],prior[mode])
            (ROOT/f"{t}-{name}.json").write_text(json.dumps(record,allow_nan=False))


def regimes():
    bars = np.load(tm.ROOT/"btc.npy")
    prices = dict(zip(bars[:,0].astype(np.int64)//tm.STEP,bars[:,1]))
    out = []
    for day in range(2590):
        t = START+day*288-1
        out.append(regime(prices.get(t,np.nan)/prices.get(t-30*288,np.nan)-1))
    return np.array(out)


def report():
    state = regimes()
    year = np.array([ex.date(START+i*288)[:4] for i in range(2590)])
    windows,summary,attribution,periods,stress = [],[],[],[],[]
    matrix = {}
    for file in sorted(ROOT.glob("[23]?-*.json")):
        key = file.stem
        rec = json.loads(file.read_text())
        assert len(rec["strict"])==185
        matrix[key] = np.array([v["net"] for v in rec["strict"]],float)
        for i,v in enumerate(rec["strict"]):
            windows.append([key,i,ex.date(START+4032*i),v["net"],v["unknown"]])
        for mode in ("fixed","carry"):
            q = rec[mode]
            if q["net"] is None:
                summary.append([key,mode,None,None,None,None,q["orders"][-1]["symbol"]])
                continue
            path = np.array([100.]+q["daily"])
            assert len(path)==2591 and abs(path[-1]-100-q["net"])<1e-7
            daily = np.diff(path)
            orders = [o for o in q["orders"] if o["bought"]>0]
            for o in orders:
                assert abs(sum(p*z+f for _,p,z,f,_ in o["fills"])+o["net"])<1e-7
            by = attribute(orders)
            assert abs(sum(by.values())-q["net"])<1e-7
            summary.append([key,mode,q["net"],daily.mean(),100*max(1-path/np.maximum.accumulate(path)),len(orders),None])
            for tag,groups in (("year",year),("btc",state)):
                for g in np.unique(groups):
                    v = daily[groups==g]
                    periods.append([key,mode,tag,g,len(v),sum(v),v.mean(),sum(v>0)])
            for sym,value in by.items():
                attribution.append([key,mode,sym,value])
            best = max(by,key=by.get) if by else None
            pnl = [o["net"] for o in orders]
            stress.append([key,mode,len(pnl),best,q["net"]-by.get(best,0),
                           *[trim(pnl,x) for x in (.01,.05,.10)]])
    assert len(matrix)==30
    common = np.isfinite(list(matrix.values())).all(0)
    assert common.any()
    write("strict.csv","policy known common mean median positive",
          [[k,np.isfinite(v).sum(),common.sum(),v[common].mean(),np.median(v[common]),
            sum(v[common]>0)] for k,v in matrix.items()])
    write("windows.csv","policy block date net unknown",windows)
    write("summary.csv","policy mode net daily dd_pct closed unresolved",summary)
    write("periods.csv","policy mode dimension group days net daily positive_days",periods)
    write("symbols.csv","policy mode symbol net",attribution)
    write("stress.csv","policy mode count best no_best_symbol no_top1 no_top5 no_top10",stress)
    files = sorted(p for p in ROOT.iterdir() if p.suffix in (".gz",".csv",".json"))
    (ROOT/"sha256.txt").write_text("".join(digest(p)+"  "+p.name+"\n" for p in files))
