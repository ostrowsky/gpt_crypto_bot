"""EXP-02.1. No private endpoints or credentials."""
import csv
import hashlib
import io
import json
import zipfile
from datetime import datetime, timezone
from functools import lru_cache
import numpy as np
import exp01_robust as old
from exp01_next_replay import SYMBOLS, ROOT as SOURCE
from exp01_risk import Gate,run_block

ROOT = SOURCE.parent/"exp02"
NAMES = ("base","sd50","sd100")


def stamp(t):
    return t//1000 if t>=10**15 else t


def date(t):
    return datetime.fromtimestamp(t*300,timezone.utc).date().isoformat()


def save(name,header,rows):
    with (ROOT/name).open("w",newline="") as stream:
        w = csv.writer(stream)
        w.writerow(header.split())
        w.writerows(rows)


@lru_cache(40)
def archive(sym,kind,period):
    key = f"data/spot/{kind}/klines/{sym}/5m/{sym}-5m-{period}.zip"
    digest = hashlib.sha256(key.encode()).hexdigest()
    p = SOURCE/(kind+"-5m")/digest[:2]/(digest+".zip")
    if not p.exists():
        return None
    with zipfile.ZipFile(p) as z:
        lines = z.read(z.namelist()[0]).splitlines()
    a = np.loadtxt(io.BytesIO(b"\n".join(dict.fromkeys(lines))),delimiter=",",usecols=range(9),ndmin=2)
    unit = np.where(a[:,0]>=1e15,1000,1)
    t = a[:,0]/unit
    _,op,hi,lo,cl,v,end,q,n = a.T
    ok = ((t%300000==0)&(end==(t+300000)*unit-1)&np.isfinite(a).all(axis=1)
          &(lo>0)&(lo<=np.minimum(op,cl))&(hi>=np.maximum(op,cl))&(np.minimum(v,q)>=0)&(n>=0))
    ticks = (t[ok]//300000).astype(int)
    if not len(ticks):
        return None
    assert len(set(ticks))==len(ticks)
    return ticks,a[ok][:,[1,2,3,4,5,7,8]]


def bars(sid,t,length):
    result = np.full((length,7),np.nan)
    sym = SYMBOLS[sid]
    for day in range(t//288,(t+length-1)//288+1):
        d = date(day*288)
        data = archive(sym,"monthly",d[:7]) or archive(sym,"daily",d)
        if data:
            ticks,values = data
            valid = (ticks>=max(t,day*288))&(ticks<min(t+length,(day+1)*288))
            result[ticks[valid]-t] = values[valid]
    return result


def prepare(worker,total):
    ROOT.mkdir(exist_ok=True)
    for i in range(worker,185,total):
        origin,ids,a,x = old.inputs(i)
        with np.load(old.ROOT/f"{i:03}.npz") as f:
            p = f["p"]
        selected = np.flatnonzero((ids>=0)&old.accept(p,22,"base"))
        data = {}
        for j in selected:
            t = 36*j+1
            block = bars(ids[j],origin*3+t,600)
            np.testing.assert_equal(block[:576,:4],a[j,:576])
            data[str(j)] = block
        np.savez_compressed(ROOT/f"{i:03}.npz",**data)
        if i%40==worker:
            print(i,flush=True)


def baseline():
    ROOT.mkdir(exist_ok=True)
    cash = {name:100. for name in NAMES}
    rows = []
    for i in range(185):
        origin,ids,a,x = old.inputs(i)
        with np.load(old.ROOT/f"{i:03}.npz") as f:
            p = f["p"]
        ep = json.loads((old.ROOT/f"22-{i:03}.json").read_text())
        for name in NAMES:
            pack = origin,np.where(old.accept(p,22,name),ids,-1),a,x,{}
            result = run_block(pack,"day3",22,Gate("day3",cash[name]),cash[name],"loss")
            assert result["daily"]==ep[name+"/0"][0]
            cash[name] = result["daily"][-1]
            for sid,t,end,op,cl,qty,fee,gap,net in result["trades"]:
                times = [origin*3+t,origin*3+end-1]
                stats = [bars(sid,v,1)[0] for v in times]
                assert stats[0][0]==op
                rows.append([name,i,SYMBOLS[sid],*times,op,cl,qty,net,
                             *stats[0][5:],*stats[1][5:]])
    save("audit.csv","model window symbol entry exit op cl qty net in_quote in_n out_quote out_n",rows)
    print(cash,len(rows))


def tape():
    """Post hoc audit only. Save evidence rows, not full downloads."""
    import concurrent.futures
    import ssl
    import urllib.request
    import time
    import tempfile
    with (ROOT/"audit.csv").open() as stream:
        rows = sorted((r for r in csv.DictReader(stream) if r["model"]=="base"),
                      key=lambda r:float(r["net"]))
    assert len(rows)==1226
    targets = {}
    for i,r in enumerate(rows):
        if 50<=i<len(rows)-50 and all(float(r[k])>=30 for k in ("in_quote","out_quote")):
            continue
        for side in ("entry","exit"):
            t = int(r[side])
            targets.setdefault((r["symbol"],date(t)),[]).append((side,t))
    folder = ROOT/"tape"
    folder.mkdir(exist_ok=True)
    ctx = ssl.create_default_context()

    def fetch(item):
        (symbol,day),events = item
        key = f"{symbol}-aggTrades-{day}.zip"
        url = f"https://data.binance.vision/data/spot/daily/aggTrades/{symbol}/{key}"
        path = folder/(hashlib.sha256(url.encode()).hexdigest()+".json")
        if path.exists() and "rows" in json.loads(path.read_text()):
            return True
        for retry in range(3):
            try:
                with urllib.request.urlopen(url,timeout=40,context=ctx) as resp, tempfile.TemporaryFile(dir=folder) as tmp:
                    digest = hashlib.sha256()
                    while chunk := resp.read(262144):
                        digest.update(chunk)
                        tmp.write(chunk)
                    values = {t:[0,0.,None,None,None] for _,t in events}
                    with zipfile.ZipFile(tmp) as z, z.open(z.namelist()[0]) as lines:
                        for line in lines:
                            fields = line.split(b",")
                            ms = stamp(int(fields[5]))
                            tick = ms//300000
                            if tick in values:
                                v = values[tick]
                                v[0] += int(fields[4])-int(fields[3])+1
                                v[1] += float(fields[1])*float(fields[2])
                                if v[2] is None or ms<v[2]:
                                    v[2:] = ms,float(fields[1]),float(fields[2])
                result = dict(url=url,sha256=digest.hexdigest(),rows=values,events=events)
                break
            except Exception as exc:
                result = dict(url=url,error=type(exc).__name__,events=events)
                time.sleep(1+retry)
        path.write_text(json.dumps(result))
        return "rows" in result

    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        done = list(pool.map(fetch,targets.items()))
    print(sum(done),len(done))


def delay(mode):
    return 3 if mode=="E" else 1


def trade(a,mode,reopen=False,*,stake=30.,trail=.08,extend=False,switch_at=None,events=None):
    # Signed base quantity, fee, and quote turnover for each completed fill.
    capped = mode in ("C","E","F")
    impact = .001 if mode=="F" else 0.
    qty = spent = cash = high = last = 0.
    fills,marks = [],[]
    selling = False
    waiting = True
    gaps = 0
    done = False
    deadline = 576
    for t,(op,hi,lo,cl,v,q,n) in enumerate(a):
        if not np.isfinite(op):
            gaps += 1
            if not reopen:
                break
            if not qty:
                done = True
                break
            selling = True
            marks.append(cash+qty*last)
            continue
        liquid = n>0 and v>0 and q>0
        if t>=3 or spent>=stake-1e-9:
            waiting = False
        if not waiting and not qty:
            done = True
            break
        if t==deadline and extend and t==576 and not selling and qty and a[t-1,3]*qty>=1.10*spent:
            deadline = 864
            if events is not None:
                events["extended"] = True
        if (switch_at is not None and not selling and qty and t<deadline
                and (switch_at(t) if callable(switch_at) else t==switch_at)):
            selling = True
            if events is not None:
                events["changed"] = True
                events["switch"] = t
        if t>=deadline:
            selling = True
        if liquid:
            last = cl
            price = op if mode=="B" else q/v
            cap = .01*v if capped else np.inf
            if selling:
                price *= 1-impact
                amount = min(qty,cap)
                fee = price*amount*.0011
                fills.append([t,float(price),float(-amount),float(fee),float(q)])
                qty -= amount
                cash += price*amount-fee
            elif waiting:
                price *= 1+impact
                amount = min((stake-spent)/price,cap)
                fee = price*amount*.0011
                fills.append([t,float(price),float(amount),float(fee),float(q)])
                if not qty:
                    high = price
                qty += amount
                spent += price*amount
                cash -= price*amount+fee
            if qty and not selling and t>fills[0][0]:
                if lo<=high*(1-trail):
                    selling = True
                high = max(high,hi)
        marks.append(float(cash+qty*last))
        if selling and qty<=1e-12 or t>=2 and not qty:
            done = True
            break
    if done:
        assert abs(sum(f[2] for f in fills))<1e-8 and spent<=stake+.000001
        assert abs(cash+sum(p*z+fee for _,p,z,fee,_ in fills))<1e-7
    return dict(net=float(cash) if done else None,bought=float(spent),fills=fills,
                marks=marks,gaps=gaps)


def policy(name,origin,ids,mask,lookup,initial,skip,mode="B",minimum=30.1):
    gate = Gate("day3",initial)
    equity = np.full(4032,float(initial))
    last = busy = 0
    orders = []
    unknown = None
    for j,sid in enumerate(ids):
        decision = 36*j
        if sid<0 or not mask[j] or decision<max(skip*288,busy):
            continue
        gate.advance(origin*3+last,equity[last:decision])
        last = decision
        if gate.blocked or equity[max(0,decision-1)]<minimum:
            continue
        t = decision+delay(mode)
        result = lookup(j)
        orders.append(dict(j=j,symbol=SYMBOLS[sid],entry=t,
                           **{k:v for k,v in result.items() if k!="marks"}))
        busy = t+len(result["marks"])
        assert busy<=4032
        equity[t:busy] += result["marks"]
        if result["net"] is None:
            unknown = busy
            break
        equity[busy:] += result["net"]
    end = 4032 if unknown is None else unknown
    net = float(equity[-1]-initial) if unknown is None else None
    if net is not None:
        assert abs(sum(o["net"] for o in orders)-net)<1e-7
    return dict(net=net,orders=orders,unknown=unknown,count=len(orders),
                daily=equity[287:end:288][skip:].tolist())


def run():
    balances = {}
    for i in range(185):
        origin,ids,_,_ = old.inputs(i)
        with np.load(old.ROOT/f"{i:03}.npz") as f:
            p = f["p"]
        with np.load(ROOT/f"{i:03}.npz") as f:
            data = {int(key):f[key] for key in f.files}
        logs = {}
        for mode in "BCDEF":
            for reopen in (False,True):
                @lru_cache(None)
                def lookup(j):
                    path = data[j][delay(mode)-1:]
                    r = trade(path,mode,reopen)
                    if r["net"] is None and len(r["marks"])==len(path):
                        t = 36*j+delay(mode)
                        r = trade(bars(ids[j],origin*3+t,4032-t),mode,reopen)
                    return r

                for name in NAMES:
                    mask = old.accept(p,22,name)
                    prefix = f"{name}/{mode}/"+("resume" if reopen else "strict")
                    if not reopen:
                        logs[prefix] = policy(name,origin,ids,mask,lookup,100.,0,mode)
                    for stamp in (0,1640995200,1704067200):
                        skip = max(0,(stamp-origin*900)//86400)
                        key = f"{prefix}/{stamp}"
                        cash = balances.get(key,100.)
                        if skip>=14 or cash is None:
                            continue
                        r = policy(name,origin,ids,mask,lookup,cash,skip,mode)
                        balances[key] = r["daily"][-1] if r["net"] is not None else None
                        logs[key] = r
                lookup.cache_clear()
        (ROOT/f"{i:03}.json").write_text(json.dumps(dict(origin=origin,logs=logs),allow_nan=False))
        if i%40==0:
            print(i,flush=True)


def tape_report():
    with (ROOT/"audit.csv").open() as f:
        base = [r for r in csv.DictReader(f) if r["model"]=="base"]
    rows = []
    for p in sorted((ROOT/"tape").glob("*.json")):
        obj = json.loads(p.read_text())
        sym = obj["url"].split("/")[-2]
        for side,t in obj["events"]:
            r, = [v for v in base if v["symbol"]==sym and int(v[side])==t]
            k = "in" if side=="entry" else "out"
            q,n = float(r[k+"_quote"]),int(float(r[k+"_n"]))
            v = obj.get("rows",{}).get(str(t))
            status = "UNKNOWN"
            if v:
                status = "MATCH" if v[0]==n and np.isclose(v[1],q,rtol=1e-6,atol=.01) else "MISMATCH"
            price = float(r["op" if side=="entry" else "cl"])
            rows.append([sym,side,t,date(t),price,q,n,status,*(v or [None]*5),obj.get("sha256")])
    save("tape.csv","symbol side tick date price quote count status raw_n raw_quote first_ms first_price first_qty sha256",rows)


def report():
    from collections import defaultdict
    grouped = defaultdict(list)
    for i in range(185):
        ep = json.loads((ROOT/f"{i:03}.json").read_text())
        assert ep["origin"]*900==1572566400+i*1209600
        for key,r in ep["logs"].items():
            grouped[key].append(r)
    refs = defaultdict(list)
    for i in range(185):
        ep = json.loads((old.ROOT/f"22-{i:03}.json").read_text())
        for name in NAMES:
            refs[name].append(ep[name]["net"])
    starts = np.random.default_rng(27011).integers(185,size=(10000,47))
    draws = ((starts[:,:,None]+np.arange(4))%185).reshape(10000,-1)[:,:185]
    summary,paths,daily = [],[],[]
    for key,records in grouped.items():
        name,mode,scenario,*stamp = key.split("/")
        if not stamp:
            assert len(records)==185
            a = np.array([r["net"] for r in records],float)
            d = a-np.array(refs[name],float)
            orders = [o for r in records if r["net"] is not None for o in r["orders"]]
            summary.append([name,mode,sum(np.isfinite(a)),sum(np.isnan(a)),sum(a>0),
                            np.nanmean(a),np.nanmedian(a),sum(np.isfinite(d)),np.nanmean(d),
                            *np.percentile(np.nanmean(d[draws],axis=1),[2.5,97.5]),
                            sum(o["bought"]>0 for o in orders),sum(o["bought"]==0 for o in orders),
                            sum(0<o["bought"]<29.99999 for o in orders)])
            continue
        start = max(1572566400,int(stamp[0]))
        v = np.array([100.]+[e for r in records for e in r["daily"]])
        n = len(v)-1
        complete = records[-1]["net"] is not None
        if complete:
            assert n==(1572566400+185*1209600-start)//86400
        for j,delta in enumerate(np.diff(v)):
            daily.append([key,date(start//300+j*288),v[j+1],delta])
        orders = [o for r in records for o in r["orders"] if o["net"] is not None]
        paths.append([name,mode,scenario,date(start//300),complete,n,v[-1]-100,
                      sum(np.diff(v)>0),100*np.max(1-v/np.maximum.accumulate(v)),
                      sum(o["bought"]>0 for o in orders),sum(o["gaps"]>0 for o in orders)])
    save("summary.csv","model mode known unknown wins mean median pairs delta lo hi closed rejected partial",summary)
    save("paths.csv","model mode scenario start complete days prefix_net positive_days dd_pct closed gaps",paths)
    save("daily.csv","key day equity pnl",daily)


def apply_daily(path,symbol,start):
    # Binance daily klines SHA256 333f0088ef1f5d6ae2c16330a110ceaf8c3ab23e73eefa752b1364e9b38a6b97
    i = 5468185-start
    if symbol=="LINKDOWNUSDT" and 0<=i<len(path):
        path[i] = [.010666,.010684,.010636,.010684,376897.11,4017.1642954,50]


def sensitivity():
    keys = [f"{name}/{mode}/resume/0" for name in NAMES for mode in "BCDEF"]
    cash = {}
    deltas = []
    for i in range(55,185):
        ep = json.loads((ROOT/f"{i:03}.json").read_text())
        if i==55:
            cash = {k:ep["logs"][k]["daily"][-1] for k in keys}
            continue
        origin,ids,_,_ = old.inputs(i)
        with np.load(old.ROOT/f"{i:03}.npz") as f:
            p = f["p"]
        with np.load(ROOT/f"{i:03}.npz") as f:
            data = {int(k):f[k] for k in f.files}
        for j,a in data.items():
            apply_daily(a,SYMBOLS[ids[j]],origin*3+36*j+1)
        for key in keys:
            name,mode,_,_ = key.split("/")
            def lookup(j):
                path = data[j][delay(mode)-1:]
                result = trade(path,mode,True)
                if result["net"] is None:
                    t = 36*j+delay(mode)
                    path = bars(ids[j],origin*3+t,4032-t)
                    apply_daily(path,SYMBOLS[ids[j]],origin*3+t)
                    result = trade(path,mode,True)
                return result
            r = policy(name,origin,ids,old.accept(p,22,name),lookup,cash[key],0,mode)
            assert r["net"] is not None
            cash[key] = r["daily"][-1]
    for key in keys:
        base = ep["logs"][key]["daily"][-1]
        deltas.append([key,base-100,cash[key]-100,cash[key]-base])
    save("sensitivity.csv","policy original revised delta",deltas)
