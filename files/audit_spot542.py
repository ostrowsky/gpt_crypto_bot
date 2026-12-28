"""Offline production P6 replay. See docs/specs/p6-spot542.md."""
import asyncio
from pathlib import Path
import json
import sys
from datetime import datetime, timezone
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p6_trends as live
from audit_swing_cycle import swings, hit, COST

OUT = HERE.parent / ".runtime" / "p6_spot542"
PAIRS = json.loads((HERE / "watchlist.json").read_bytes())
STEP = live.STEP
API = "https://api.binance.com/api/v3/"


async def fetch():
    import aiohttp
    OUT.mkdir(exist_ok=True)
    assert len(set(PAIRS)) == len(PAIRS) == 542
    sem = asyncio.Semaphore(9)
    loop = asyncio.get_running_loop()
    slot = 0
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=32)) as session:
        async with session.get(API+"time") as r:
            r.raise_for_status()
            now = (await r.json())["serverTime"]//STEP
        meta = OUT/"cut.txt"
        if not meta.exists():
            meta.write_text(str(now))
        cut = int(meta.read_text())
        print("cut", cut, flush=True)

        async def download(s):
            nonlocal slot
            path = OUT/(s+".npy")
            if path.exists():
                return
            start, rows = 0, []
            while True:
                args = dict(symbol=s, interval="4h", limit=1000,
                            startTime=start, endTime=(cut+1)*STEP-1)
                for retry in range(6):
                    try:
                        async with sem:
                            slot = max(slot, loop.time())+.075
                            await asyncio.sleep(slot-loop.time())
                            async with session.get(API+"klines", params=args) as r:
                                if r.status in (418,429):
                                    slot = max(slot,loop.time()+int(r.headers.get("Retry-After","60")))
                                r.raise_for_status()
                                data = await r.json()
                                if int(r.headers.get("X-MBX-USED-WEIGHT-1M","0"))>4900:
                                    slot = max(slot,loop.time()+25)
                        break
                    except Exception as exc:
                        if retry == 5:
                            print("failed",s,str(exc)[:120],flush=True)
                            return
                        await asyncio.sleep(2**retry)
                if not data:
                    break
                rows.extend(x[:5] for x in data)
                start = int(data[-1][0])+STEP
                if start > cut*STEP:
                    break
            if not rows:
                print("empty",s,flush=True)
                return
            a = np.array(rows,dtype=float)
            assert (np.diff(a[:,0])>0).all()
            tmp = path.with_suffix(".part")
            with tmp.open("wb") as f:
                np.save(f,a)
            tmp.replace(path)

        tasks = [asyncio.create_task(download(s)) for s in PAIRS]
        for i, task in enumerate(asyncio.as_completed(tasks),1):
            await task
            if i%50 == 0:
                print(i,"processed",flush=True)


if __name__ == "__main__" and sys.argv[1:] == ["fetch"]:
    asyncio.run(fetch())

REPS = 20
FEE = (1-COST)/(1+COST)


def iso(bar):
    return datetime.fromtimestamp(int(bar)*14400, timezone.utc).strftime("%Y-%m-%d %H:%M")


def blocks(data):
    t,o,h,l,c = data.T
    assert np.all(t % STEP == 0) and np.all(np.diff(t)>0)
    valid = (np.isfinite(data).all(axis=1) & (l>0) & (l<=np.minimum(o,c)) & (h>=np.maximum(o,c)))
    good = data[valid]
    return [b for b in np.split(good,np.flatnonzero(np.diff(good[:,0])!=STEP)+1) if len(b)]


def sale_at(i, start, o, c, sd, atr):
    pos = live.track(start+i, float(o[i]), float(sd[i-1]), float(atr[i-1]))
    for j in range(i+1, len(o)):
        floor = float(c[j-9:j-3].min()) if pos["phase"] == "structure" else 0.
        if live.exit_due(pos, start+j, float(c[j-1]), float(atr[j-1]), floor, True):
            return j
    return len(o)


def replay(sym, bars, rng, months, reps=REPS):
    t,o,h,l,c = bars.T
    start = int(t[0]//STEP)
    times = (t//STEP).astype(int)
    # The endpoint open is observed. Its final high, low and close are not.
    sd,atr,*_ = live.features(times[:-1],h[:-1],l[:-1],c[:-1])
    valid = np.flatnonzero(np.isfinite(sd))
    if not len(valid):
        return [],[],0,0
    warm = int(valid[0])
    events = live.advance({},bars)
    buys = [e["t"]-start for e in events if e["kind"]=="start"]
    sell = {e["entry"]-start:e["t"]-start for e in events if e["kind"]=="end"}
    completed,bound = swings(c[warm:-1],sd[warm:])
    legs,lookup = [],{}
    for a,k,b in completed:
        a,k,b = warm+a,warm+k,warm+b
        key = f"{sym}-{start+a}"
        legs.append((sym,key,start+a,start+k,c[a],c[k],100*(c[k]/c[a]-1)))
        for i in range(a+1,b+1):
            lookup[i] = (key,(a,k,b))
    draws = [buys]
    eligible = times[warm+1:]
    month_ids = months[eligible]
    for _ in range(reps):
        group = []
        for m,n in zip(*np.unique(months[start+np.asarray(buys,dtype=int)],return_counts=True)):
            group.extend(rng.choice(eligible[month_ids==m],n,replace=False)-start)
        draws.append(group)
    trades,cache = [],{}
    for r,entries in enumerate(draws):
        for i in entries:
            i = int(i)
            if i not in cache:
                j = sale_at(i,start,o,c,sd,atr)
                known = i<=warm+bound
                closed = j<len(o)
                early = timed = full = False
                leg,lag,retained = "",np.nan,np.nan
                if i in lookup:
                    key,shape = lookup[i]
                    a,k,b = shape
                    early,timed,full = hit(shape,c[a],c[k],i,j,o[i],o[j] if closed else 0.)
                    if early:
                        assert known
                        leg = key
                        if closed:
                            lag = 4*(j-k-1)
                            retained = 100*(o[j]-o[i])/(c[k]-o[i])
                cache[i] = (start+i,start+j if closed else -1,o[i],o[j] if closed else np.nan,
                            100*(FEE*o[j]/o[i]-1) if closed else np.nan,known,leg,
                            bool(early),bool(timed and closed),bool(full),lag,retained)
            row = cache[i]
            if r==0:
                assert row[1] == (start+sell[i] if i in sell else -1)
            trades.append((r,sym,*row))
    return trades,legs,len(valid),sum(e["kind"]=="watch" for e in events)


def bootstrap(frame, field):
    x = frame.dropna(subset=[field]).groupby("month")[field].agg(["sum","count"])
    if len(x)<2:
        return None
    ix = np.random.default_rng(542).integers(len(x),size=(3000,len(x)))
    result = x["sum"].values[ix].sum(1)/x["count"].values[ix].sum(1)
    return np.round(np.quantile(result,[.025,.975]),4).tolist()


def metrics(frame):
    resolved = frame[frame.known & (frame.end>=0)]
    early = resolved[resolved.early]
    return dict(entries=len(frame), closed=int(frame.net.count()), scored=len(resolved),
                early=len(early), full=int(resolved.full.sum()), timed=int(early.timed.sum()),
                legs_early=early.leg.nunique(), legs_full=early[early.full].leg.nunique(),
                avg=frame.net.mean(), median=frame.net.median(), wins=int((frame.net>0).sum()),
                precision=100*len(early)/len(resolved) if len(resolved) else np.nan,
                cycles=100*resolved.full.sum()/len(resolved) if len(resolved) else np.nan,
                retained=early.retained.median(), lag_hours=early.lag.median())

COLUMNS = "rep symbol entry end buy sale net known leg early timed full lag retained".split()


def process(sym, cut, months):
    import hashlib
    path = OUT/(sym+".npy")
    a = np.load(path)
    assert len(a) and int(a[-1,0]//STEP)<=cut
    parts = blocks(a)
    trades, legs = [], []
    valid = watches = 0
    rng = np.random.default_rng(542+PAIRS.index(sym))
    for part in parts:
        if len(part)<367:
            continue
        rows,moves,n,w = replay(sym,part,rng,months)
        trades.extend(rows)
        legs.extend(moves)
        valid += n
        watches += w
    info = dict(symbol=sym,first=iso(a[0,0]//STEP),last=iso(a[-1,0]//STEP),bars=len(a),
                invalid=len(a)-sum(map(len,parts)),segments=len(parts),eligible=valid,
                watches=watches,trends=len(legs),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    return info,trades,legs


def run():
    import time
    import pandas as pd
    cut = int((OUT/"cut.txt").read_text())
    months = np.arange(cut+1).astype("datetime64[4h]").astype("datetime64[M]").astype(int)
    assert iso(cut)[:7]==str(np.datetime64(int(months[-1]),"M"))
    waiting = set(PAIRS)
    inventory, trades, legs = [],[],[]
    deadline = time.monotonic()+1800
    while waiting:
        available = sorted(s for s in waiting if (OUT/(s+".npy")).exists())
        if not available:
            if time.monotonic()>deadline:
                raise RuntimeError(sorted(waiting))
            time.sleep(3)
            continue
        for s in available:
            info,rows,moves = process(s,cut,months)
            inventory.append(info)
            trades.extend(rows)
            legs.extend(moves)
            waiting.remove(s)
            if len(inventory)%50==0:
                print(len(inventory),len(trades),len(legs),flush=True)
    df = pd.DataFrame(trades,columns=COLUMNS)
    del trades
    df["month"] = months[df.entry.values]
    df["year"] = df.month//12+1970
    trend = pd.DataFrame(legs,columns="symbol leg bottom peak low high rise".split())
    inv = pd.DataFrame(inventory).sort_values("symbol")
    control = pd.DataFrame([metrics(g) for _,g in df.groupby("rep",sort=True)])
    control.to_csv(OUT/"controls.csv",index_label="rep")
    real = df[df.rep==0].copy()
    matched = df[df.rep!=0].groupby(["rep","month"]).net.agg(["sum","count"])
    matched.to_csv(OUT/"random_months.csv")
    del df
    first = min(int(np.load(OUT/(s+".npy"),mmap_mode="r")[0,0]//STEP) for s in PAIRS)
    prices = np.full((cut-first+1,len(PAIRS)),np.nan)
    segment = np.full(prices.shape,-1,dtype=np.int32)
    for col,s in enumerate(PAIRS):
        if s=="USDTUSD":
            continue
        for seg,part in enumerate(blocks(np.load(OUT/(s+".npy")))):
            ix = (part[:,0]//STEP).astype(int)-first
            prices[ix,col] = part[:,1]
            segment[ix,col] = seg
    market = []
    for r in real.itertuples():
        if r.end<0 or r.symbol=="USDTUSD":
            market.append(np.nan)
            continue
        i,j = r.entry-first,r.end-first
        valid = (segment[i]>=0)&(segment[i]==segment[j])
        valid[PAIRS.index(r.symbol)] = False
        market.append(100*(FEE*np.mean(prices[j,valid]/prices[i,valid])-1) if valid.any() else np.nan)
    real["market"] = market
    real["excess"] = real.net-real.market
    real["hold_h"] = (real.end-real.entry).where(real.end>=0)*4
    for name in ["early","full"]:
        trend[name] = trend.leg.isin(real.loc[real[name] & (real.end>=0),"leg"])
    trend["year"] = months[trend.bottom.values]//12+1970
    for name,col in [("trades",real),("trends",trend)]:
        for key in (["entry","end"] if name=="trades" else ["bottom","peak"]):
            col[key+"_utc"] = [iso(i) if i>=0 else "" for i in col[key]]
        col.to_csv(OUT/(name+".csv"),index=False)
    by_pair = pd.DataFrame([dict(symbol=s,**metrics(g)) for s,g in real.groupby("symbol")])
    inv.merge(by_pair,on="symbol",how="left").to_csv(OUT/"coverage.csv",index=False)
    periods = {"all":real,"before2024":real[real.year<2024],"since2024":real[real.year>=2024],
               **{str(y):g for y,g in real.groupby("year")}}
    summary = {}
    for key,g in periods.items():
        summary[key] = dict(**metrics(g),market=g.market.mean(),excess=g.excess.mean(),
                            compared=int(g.excess.count()),net_ci=bootstrap(g,"net"),
                            excess_ci=bootstrap(g,"excess"),hold_h=g.hold_h.median())
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2,default=float))
    print("DONE",summary["all"],flush=True)


if __name__=="__main__" and sys.argv[1:]==["run"]:
    run()
