"""P3 read-only spot screening pilot. Time units are milliseconds UTC."""
import asyncio
import hashlib
import json
import math
import time
from pathlib import Path
from statistics import NormalDist

import aiohttp
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2] / ".runtime/p3"
PAIRS = ("BTCUSDT", "SOLUSDT", "ADAUSDT")
DAYS = ("2026-12-12", "2026-12-13", "2026-12-14")
H = (1, 5, 30, 60)


def now():
    return time.time_ns() // 1000000


async def capture():
    ROOT.mkdir(exist_ok=True, parents=True)
    async with aiohttp.ClientSession() as session:
        clocks = []
        for url in ("https://api.bybit.com/v5/market/time", "https://api.binance.com/api/v3/time"):
            for i in range(11):
                start = now()
                async with session.get(url, timeout=10) as response:
                    data = await response.json()
                end = now()
                server = data.get("time", data.get("serverTime"))
                clocks.append(dict(url=url, i=i, start=start, rtt=end-start,
                                   offset=server-(start+end)/2))
        (ROOT/"clocks.json").write_text(json.dumps(clocks))
        streams = "/".join(s.lower()+"@"+k for s in PAIRS for k in ("trade","bookTicker"))
        async with session.ws_connect("wss://stream.bybit.com/v5/public/spot") as a, \
                session.ws_connect("wss://stream.binance.com:443/stream?streams="+streams) as b:
            await a.send_json(dict(op="subscribe", args=["publicTrade."+s for s in PAIRS]))

            async def record(sock, name):
                with (ROOT/name).open("x") as out:
                    async for msg in sock:
                        stamp = now()
                        if msg.type == aiohttp.WSMsgType.TEXT:
                            out.write(str(stamp)+" "+msg.data+"\n")
                    raise RuntimeError(name+" disconnected")

            tasks = [asyncio.create_task(record(ws, file))
                     for ws, file in [(a,"bybit.txt"), (b,"binance.txt")]]
            try:
                for _ in range(12):
                    await asyncio.sleep(15)
                    for task in tasks:
                        if task.done():
                            task.result()
                    await a.send_json({"op":"ping"})
            finally:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)


def clean(t, p, start):
    t, p = np.asarray(t), np.asarray(p, float)
    if not len(t) or not ((t >= start) & (t < start+86400000)
                          & np.isfinite(p) & (p > 0)).all():
        raise ValueError("invalid trade or date")
    order = np.argsort(t, kind="stable")
    return t[order], p[order]


def mark(series, times):
    t, price = map(np.asarray, series)
    if not len(t):
        return np.full(len(times), np.nan)
    j = np.searchsorted(t, times, side="left")-1
    return np.where((j >= 0) & (times-t[j] <= 2000), price[j], np.nan)


def events(a, b, grid):
    ra, rb = [(mark(x, grid)/mark(x, grid-1000)-1)*1e4 for x in (a,b)]
    valid = np.isfinite(ra+rb)
    chosen = []
    for t in grid[valid & (ra >= 2-1e-9) & (ra-rb >= 2-1e-9)]:
        if not chosen or t-chosen[-1] >= 61000:
            chosen.append(t)
    return np.array(chosen, dtype=np.int64), int(valid.sum())


def book(q, arrival, h):
    t, bid, ask = map(np.asarray, q)
    if not len(t):
        return np.full(len(arrival), np.nan)
    i = np.searchsorted(t, arrival).clip(max=len(t)-1)
    end = t[i]+h*1000
    j = np.searchsorted(t, end).clip(max=len(t)-1)
    ok = (t[i] >= arrival) & (t[i]-arrival <= 2000) & (t[j] >= end) & (t[j]-end <= 2000)
    return np.where(ok, 1e4*(bid[j]/ask[i]-1), np.nan)


def gate(rows):
    return "STOP" if len(rows) == 12 and all(
        r["days"] == 3 and r["n"] >= 30 and r["n"] >= .8*r["events"]
        and r["gross"] < 15 for r in rows) else "INCONCLUSIVE"


def latency(ages, offset, rtt):
    return max(0, math.ceil(np.percentile(ages,95)+offset))+rtt


def feeds():
    clocks = pd.read_json(ROOT/"clocks.json")
    warm = clocks[clocks.i > 0]
    print(warm.groupby("url")[["rtt","offset"]].median())
    rtt = math.ceil(warm[warm.url.str.contains("binance")].rtt.quantile(.95))
    a, b, quotes = [{s: [] for s in PAIRS} for _ in range(3)]
    ages = []
    for name in ("bybit","binance"):
        with (ROOT/(name+".txt")).open() as f:
            for line in f:
                stamp, raw = line.split(" ", 1)
                t = int(stamp)
                d = json.loads(raw)
                if name == "bybit":
                    for x in d.get("data", []):
                        a[x["s"]].append((t,float(x["p"])))
                        ages.append(t-int(x["T"]))
                else:
                    x = d["data"]
                    if "a" in x and "b" in x and "bookTicker" in d["stream"]:
                        if 0 < float(x["b"]) <= float(x["a"]):
                            quotes[x["s"]].append((t,float(x["b"]),float(x["a"])))
                    elif x.get("e") == "trade":
                        b[x["s"]].append((t,float(x["p"])))
    offset = warm[warm.url.str.contains("bybit")].offset.median()
    delay = latency(ages, offset, rtt)
    print("age p05/50/95, RTT95, delay",np.percentile(ages,[5,50,95])+offset, rtt, delay)
    for s in PAIRS:
        print(s, "live trades and quotes",len(a[s]),len(b[s]),len(quotes[s]))
        if a[s] and b[s] and quotes[s]:
            ax, bx, q = [np.array(v[s]).T for v in (a,b,quotes)]
            grid = np.arange(math.ceil(q[0,0]/1000)*1000,q[0,-1],1000,dtype=np.int64)
            ts, valid = events(ax,bx,grid)
            print("eligible",valid,"signals",ts,"book bp",[book(q,ts+rtt,h) for h in H])
    return delay


def historical(delay):
    frames = []
    for s in PAIRS:
        for day in DAYS:
            start = int(pd.Timestamp(day, tz="UTC").timestamp()*1000)
            a = pd.read_csv(ROOT/f"{s}_{day}.csv.gz", usecols=["timestamp","price"])
            b = pd.read_csv(ROOT/f"{s}-aggTrades-{day}.zip", header=None, usecols=[1,5])
            ax = clean(a.timestamp, a.price, start)
            bx = clean(b[5]//1000, b[1], start)
            ts, valid = events(ax,bx,np.arange(start,start+86400000,1000))
            print(s,day,"trades",len(a),len(b),"eligible",valid,"events",len(ts))
            for mode, lag in [("zero",0),("delayed",delay)]:
                entry = mark(bx,ts+lag)
                for h in H:
                    end = ts+lag+h*1000
                    y = np.where(end <= start+86400000, (mark(bx,end)/entry-1)*1e4, np.nan)
                    frames.append(pd.DataFrame(dict(pair=s,day=day,mode=mode,h=h,
                                                    t=ts,bp=y,positive=y>0)))
    x = pd.concat(frames,ignore_index=True)
    x.to_csv(ROOT/"events.csv",index=False)
    for keys, label in [(["mode","pair","h","day"],"daily"),
                        (["mode","pair","h"],"pairs"), (["mode","h"],"pooled")]:
        z = x.groupby(keys).agg(events=("bp","size"),n=("bp","count"),gross=("bp","mean"),
                               wins=("positive","sum")).reset_index()
        z["net15"] = z.gross-15
        z["net22"] = z.gross-22
        z.to_csv(ROOT/(label+".csv"),index=False)
        if label == "pairs":
            days = x.dropna().groupby(keys).day.nunique()
            z["days"] = [days.get(k,0) for k in z.set_index(keys).index]
            print("verdict",gate(z[z["mode"]=="zero"].to_dict("records")))
            print(z.round(3).to_string(index=False))
        if label == "pooled":
            print(z.round(3).to_string(index=False))
    daily = x.groupby(["mode","h","day"]).bp.mean()
    normal = NormalDist()
    factor = (normal.inv_cdf(1-.05/4)+normal.inv_cdf(.8))/5
    for key, v in daily.groupby(level=[0,1]):
        print(key,"planning days",max(3,math.ceil((v.std()*factor)**2))
              if v.count()==3 and v.std()>0 else "unknown")


def run():
    paths = sorted(p for p in ROOT.iterdir() if p.suffix in {".gz",".zip",".txt"}
                   or p.name=="clocks.json")
    (ROOT/"inputs.json").write_text(json.dumps({
        p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},indent=2))
    historical(feeds())
