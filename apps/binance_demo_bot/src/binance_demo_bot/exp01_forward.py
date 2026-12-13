"""Finite public GET shadow. No private API or order placement."""
import concurrent.futures
import hashlib
import json
import os
import ssl
import time
import urllib.parse
import urllib.request
import numpy as np
from exp01_early import OUT, neighbors, spread
from exp01_next_replay import SYMBOLS
from exp01_robust import ROOT, fit, predict, timely
from exp01_seven import regime

DEST = ROOT/"forward"
URL = "https://demo-api.binance.com/api/v3/"


TLS = ssl.create_default_context()


def get(route,**query):
    assert route in ("time","exchangeInfo","klines")
    with urllib.request.urlopen(URL+route+"?"+urllib.parse.urlencode(query),timeout=12,context=TLS) as r:
        return json.load(r)


def now():
    return int(get("time")["serverTime"])//1000


def closed(rows,t):
    a = np.array([r[:8] for r in rows if int(r[6])<t*1000],float)[-288:]
    if len(a)!=288 or not np.array_equal(a[:,0],np.arange(t-86400,t,300)*1000):
        raise ValueError("incomplete bars")
    if not (np.isfinite(a).all() and (a[:,1:5]>0).all() and
            (a[:,6]==a[:,0]+299999).all() and (a[:,2]>=a[:,1:5].max(1)).all()
            and (a[:,3]<=a[:,1:5].min(1)).all()):
        raise ValueError("bad bars")
    return a


def wallet():
    return dict(cash=100.,peak=100.,limit=3.,halt=False,pending=None,position=None)


def mark(w,t,row,k,h):
    op,hi,lo,cl = map(float,row)
    if w["pending"]:
        sym,due = w["pending"]
        assert due==t and w["position"] is None
        w["pending"] = None
        w["position"] = dict(sym=sym,entry=t,op=op,high=op)
    p = w["position"]
    value = w["cash"]
    if p:
        stop = p["high"]*(1-k/100)
        if lo<=stop or t+300>=p["entry"]+h*3600:
            price = min(op,stop) if lo<=stop else cl
            value += 30*(price/p["op"]-1)-.066
            w["cash"] = value
            w["position"] = None
        else:
            value += 30*(cl/p["op"]-1)-.033
            p["high"] = max(hi,p["high"])
    w["peak"] = max(w["peak"],value)
    w["halt"] |= w["peak"]-value>=w["limit"]
    if (t+300)%86400==0:
        w.update(peak=value,limit=value*.03,halt=False)
    w["equity"] = value


def peers():
    end = 1796947200//10800
    grid = np.full((240,len(SYMBOLS)),np.nan)
    for j,s in enumerate(SYMBOLS):
        p = OUT/(hashlib.sha256(s.encode()).hexdigest()+".npy")
        a = np.load(p)
        idx = a[:,0].astype(int)-end+239
        ok = (idx>=0)&(idx<240)
        grid[idx[ok],j] = a[ok,4]
    return neighbors(grid)


def scan(t,peer,corr,models):
    symbols = {s["symbol"] for s in get("exchangeInfo")["symbols"]
               if s["status"]=="TRADING" and s["quoteAsset"]=="USDT"
               and s.get("isSpotTradingAllowed",True)}
    valid = [j for j,s in enumerate(SYMBOLS) if s in symbols and peer[j]>=0
             and SYMBOLS[peer[j]] in symbols]
    need = sorted(set(valid)|{int(peer[j]) for j in valid}|{SYMBOLS.index("BTCUSDT")})
    def fetch(j):
        try:
            rows = get("klines",symbol=SYMBOLS[j],interval="5m",limit=288,endTime=t*1000-1)
            return j,closed(rows,t)
        except Exception:
            return j,None
    with concurrent.futures.ThreadPoolExecutor(10) as pool:
        bars = dict(pool.map(fetch,need))
    x = np.full(len(SYMBOLS),np.nan)
    for j,a in bars.items():
        if a is not None and a[-3:,7].sum()>0:
            x[j] = a[-1,4]/a[-36,1]-1
    score = spread(x[None,:],peer,corr)[0]
    score[~np.isin(np.arange(len(score)),valid)] = np.nan
    info = dict(usdt=len(symbols),eligible=len(valid),requested=len(need),
                received=sum(v is not None for v in bars.values()))
    if info["received"]!=len(need):
        return dict(info,reason="incomplete")
    if not np.isfinite(score).any():
        return dict(info,reason="no_signal")
    j = int(np.nanargmax(score))
    btc = SYMBOLS.index("BTCUSDT")
    f = list(regime(np.r_[bars[btc][0,1],bars[btc][11::12,4]]))
    for s in (j,peer[j],btc):
        for lag in (3,12):
            f.append(bars[s][-1,4]/bars[s][-1-lag,4]-1)
    f.append(t%86400/86400)
    return dict(info,symbol=SYMBOLS[j],leader=SYMBOLS[peer[j]],features=f,
                forecasts=predict(models,np.array([f]))[:,0].tolist())


def write(state):
    tmp = DEST/"status.tmp"
    tmp.write_text(json.dumps(state,allow_nan=False))
    tmp.replace(DEST/"status.json")


def log(event):
    with (DEST/"events.jsonl").open("a",encoding="utf8") as f:
        f.write(json.dumps(event,allow_nan=False)+"\n")


def advance(state,t):
    cached = {}
    for w in state["wallets"].values():
        if w["position"] or w["pending"]:
            sym = w["position"]["sym"] if w["position"] else w["pending"][0]
            if sym not in cached:
                rows = get("klines",symbol=sym,interval="5m",startTime=t*1000,limit=1)
                if not rows or rows[0][0]!=t*1000 or rows[0][6]!=(t+300)*1000-1:
                    raise ValueError("missing held candle")
                cached[sym] = list(map(float,rows[0][1:5]))
        else:
            sym = None
        mark(w,t,cached.get(sym,[1]*4),8,48)
    if cached:
        log(dict(t=t,bars=cached,wallets=state["wallets"]))


def run():
    DEST.mkdir(exist_ok=True)
    if (DEST/"status.json").exists():
        raise RuntimeError("existing experiment")
    pool = np.load(ROOT/"pool.npy")
    models = fit(pool)
    peer,corr = peers()
    stamp = now()
    start = (stamp//10800+1)*10800
    state = dict(pid=os.getpid(),source="DEMO_PUBLIC_PAPER",start=start,checked=stamp,
                 end=start+14*86400,trained_through=int(pool[:,0].max()+1)*300,
                 peer_count=int((peer>=0).sum()),status="READY",signals=0,
                 wallets={k:wallet() for k in ("base","sd50","sd100")})
    assert state["trained_through"]<stamp
    np.savez(DEST/"peer.npz",peer=peer,corr=corr)
    for model,name in zip(models,("cat.cbm","light.txt","xgb.json")):
        model.save_model(str(DEST/name))
    write(state)
    cursor = start
    decision = start
    while cursor<state["end"]:
        try:
            stamp = now()
            state["checked"] = stamp
            while cursor+300<stamp and cursor<state["end"]:
                import copy
                next_state = copy.deepcopy(state)
                advance(next_state,cursor)
                state = next_state
                cursor += 300
            if stamp>=decision+2 and decision<start+12*86400:
                info = scan(decision,peer,corr,models) if timely(decision,stamp) else {}
                issued = now()
                if not timely(decision,issued):
                    info["reason"] = "late"
                elif "forecasts" in info:
                    state["signals"] += 1
                    forecasts = np.array(info["forecasts"])
                    for name,w in state["wallets"].items():
                        ok = name=="base" or forecasts.std()<=int(name[2:])/10000
                        if (ok and forecasts.mean()>.0022 and not w["halt"] and
                                not w["position"] and not w["pending"] and w["cash"]>=30.1):
                            w["pending"] = [info["symbol"],decision+300]
                state["last"] = dict(decision=decision,issued=issued,**info)
                log(dict(signal=state["last"],wallets=state["wallets"]))
                decision += 10800
            state.update(status="RUNNING",cursor=cursor,next_decision=decision)
            write(state)
            time.sleep(25)
        except Exception as exc:
            log(dict(error=type(exc).__name__,t=cursor))
            state.update(status="ERROR",error=type(exc).__name__)
            write(state)
            if isinstance(exc,ValueError) or time.time()>state["end"]+3600:
                raise
            time.sleep(45)
    state["status"] = "COMPLETE"
    write(state)
