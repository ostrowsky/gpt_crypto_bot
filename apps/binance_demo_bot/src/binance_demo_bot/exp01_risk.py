"""E4R offline portfolio recovery experiments."""
import json
import sys
from datetime import datetime, timezone
import numpy as np
from exp01_seven import ROOT as OLD, inputs, cutoff, exit_at

ROOT = OLD.parent/"risk"
POLICIES = ("halt","6","12","24","48","day","day1","day2","day3","day5",
            "day10","risk","vol","cat","light","xgb","cat2")


class Gate:
    def __init__(self,policy,cash):
        self.policy = policy
        self.daily = policy not in POLICIES[:5]
        self.pct = int(policy[3:]) if policy.startswith("day") and policy!="day" else 1
        self.peak = cash
        self.limit = 1 if not self.daily or policy=="day" else cash*self.pct/100
        self.blocked = False
        self.expiry = np.inf

    def advance(self,start,values):
        end = start+len(values)
        while start<end:
            boundary = (start//288+1)*288 if self.daily else self.expiry
            stop = min(end,boundary)
            v = values[len(values)+start-end:len(values)+stop-end]
            if not self.blocked:
                peaks = np.maximum.accumulate(np.maximum(self.peak,v))
                hits = np.flatnonzero(peaks-v>=self.limit)
                if len(hits):
                    self.blocked = True
                    if self.policy.isdigit():
                        self.expiry = start+int(hits[0])+1+int(self.policy)*12
                        continue
                self.peak = float(peaks[-1])
            if stop==boundary:
                self.blocked = False
                self.peak = float(v[-1])
                self.expiry = np.inf
                if self.daily and self.policy!="day":
                    self.limit = self.peak*self.pct/100
            start = stop


def size(policy,cash,vol):
    if policy=="risk":
        return min(30,cash*.01/.08)
    if policy=="vol":
        return 30*.01/max(.01,vol) if np.isfinite(vol) else 0
    return 15 if policy=="cat2" else 30


def admit(score,cost):
    return score>cost/10000


def path_exit(a,reopen,hours=48,trail=8):
    t,p = exit_at(a[:hours*12],trail)
    if np.isfinite(p) or not reopen:
        return t,p,False
    later = np.flatnonzero(np.isfinite(a[t:,0]))
    if not len(later):
        return t,p,False
    t += int(later[0])
    return t,float(a[t,0]),True


def extend_gap(path,end,lookup,loss):
    for u in range(len(path),end):
        row = lookup(u)
        if row is not None:
            return u,float(row[0]),True
    return end-1,0. if loss else np.nan,True


def train():
    sys.path.insert(0,str(ROOT/"deps"))
    import lightgbm as lgb
    import xgboost as xgb
    pool = []
    light = booster = None
    for i in range(185):
        origin,ids,a,x = inputs(i)
        frozen = json.loads((OLD/f"ml{i:03}.json").read_text())
        assert frozen["cutoff"]==cutoff(i)
        if i==cutoff(i) and len(pool)>=200:
            d = np.array(pool)
            light = lgb.train(dict(objective="regression",max_depth=4,num_leaves=16,
                learning_rate=.05,num_threads=2,verbosity=-1,seed=27011),
                lgb.Dataset(d[:,:-1],label=d[:,-1]),num_boost_round=60)
            booster = xgb.train(dict(objective="reg:squarederror",max_depth=4,
                eta=.05,nthread=2,seed=27011),xgb.DMatrix(d[:,:-1],label=d[:,-1],nthread=2),60)
        assert (light is not None)==frozen["cat"]
        scores = dict(cat=frozen["score"],light=np.ones(96),xgb=np.ones(96))
        if light is not None:
            scores.update(light=light.predict(x,num_threads=2),
                          xgb=booster.predict(xgb.DMatrix(x,nthread=2)))
        np.savez(ROOT/f"{i:03}.npz",**scores)
        for j in np.flatnonzero(ids>=0):
            _,price = exit_at(a[j,:576],8)
            if np.isfinite(price):
                pool.append(np.r_[x[j],price/a[j,0,0]-1])


def run_block(pack,policy,c,gate,cash,reopen=False,budgets=None,hours=48,trail=8,scale=None):
    origin,ids,a,x,scores = pack
    eq = np.full(4032,float(cash))
    deals,active = [],{}
    marked = missing = gaps = 0
    model = "cat" if policy=="cat2" else policy
    for j,sid in enumerate(ids):
        if sid<0 or (model in scores and not admit(scores[model][j],c)):
            continue
        t = 36*j+1
        gate.advance(origin*3+marked,eq[marked:t])
        marked = t
        if gate.blocked:
            continue
        active = {s:v for s,v in active.items() if v[0]>t}
        if sid in active or len(active)>=(2 if policy=="cat2" else 1):
            continue
        op = float(a[j,0,0])
        if not np.isfinite(op):
            missing += 1
            continue
        budget = size(policy,eq[t-1],x[j,1]) if budgets is None else float(budgets[j])
        if scale is not None:
            budget = scale(eq[t-1],max(cash,eq[:t].max()))
        qty = int(budget/op*1e12)/1e12
        debit = qty*op
        fee = debit*c/20000
        available = cash+sum(d[-1] for d in deals if d[2]<=t)-sum(v[1] for v in active.values())
        if debit<5 or available<debit+fee:
            continue
        u,p,gap = path_exit(a[j],reopen,hours,trail)
        if reopen and not np.isfinite(p):
            from exp01_next_replay import bar
            later = extend_gap(a[j],4032-t,lambda n: bar(int(sid),origin*3+t+n),
                               reopen=="loss")
            if np.isfinite(later[1]):
                u,p,gap = later
        if not np.isfinite(p):
            return dict(net=None,unknown=t+u,trades=deals,missing=missing,gaps=gaps,
                        daily=eq[287:t+u:288].tolist())
        end = t+u+1
        assert end<=4032
        active[int(sid)] = (end,debit+fee)
        marks = a[j,:u,3]
        if gap:
            gaps += 1
            if len(marks)<u:
                marks = np.pad(marks,(0,u-len(marks)),constant_values=np.nan)
            good = np.where(np.isfinite(marks),np.arange(u),-1)
            marks = marks[np.maximum.accumulate(good)]
        eq[t:end-1] += marks*qty-debit-fee
        profit = float((p-op)*qty-2*fee)
        eq[end-1:] += profit
        deals.append([int(sid),t,end,op,p,qty,2*fee,gap,profit])
    gate.advance(origin*3+marked,eq[marked:])
    net = float(eq[-1]-cash)
    assert abs(net-sum(d[-1] for d in deals))<1e-7
    return dict(net=net,unknown=None,trades=deals,missing=missing,gaps=gaps,
                daily=eq[287::288].tolist())


def save(name,header,rows):
    import csv
    with (ROOT/name).open("w",newline="") as f:
        w = csv.writer(f)
        w.writerow(header.split())
        w.writerows(rows)


def run():
    states = {}
    daily = []
    for i in range(185):
        origin,ids,a,x = inputs(i)
        with np.load(ROOT/f"{i:03}.npz") as f:
            pack = origin,ids,a,x,dict(f)
        old = json.loads((OLD/f"stage{i:03}.json").read_text())
        logs = {}
        for policy in POLICIES:
            for c in (22,44):
                key = f"{policy}/{c}"
                r = run_block(pack,policy,c,Gate(policy,100),100)
                logs[key] = r
                if policy=="halt":
                    base = old[f"base/{c}"]["net"]
                    assert (base is None and r["net"] is None) or abs(base-r["net"])<1e-7
                for scenario in ("strict","reopen","loss"):
                    label = key+"/"+scenario
                    gate,cash = states.get(label,(Gate(policy,100),100.))
                    if cash is None:
                        continue
                    result = run_block(pack,policy,c,gate,cash,scenario if scenario!="strict" else False)
                    logs[label] = result
                    for day,value in enumerate(result["daily"]):
                        date = datetime.fromtimestamp(origin*900+day*86400,timezone.utc).date()
                        daily.append([policy,c,scenario,date,value,value-cash])
                        cash = value
                    states[label] = gate,cash if result["net"] is not None else None
        (ROOT/f"{i:03}.json").write_text(json.dumps(logs,allow_nan=False))
        if i%40==0:
            print(i,flush=True)
    save("daily.csv","policy cost scenario date equity pnl",daily)


def report():
    import csv
    from collections import defaultdict
    logs = defaultdict(list)
    for i in range(185):
        for key,r in json.loads((ROOT/f"{i:03}.json").read_text()).items():
            logs[key].append(r)
    starts = np.random.default_rng(27011).integers(185,size=(10000,47))
    draws = ((starts[:,:,None]+np.arange(4))%185).reshape(10000,-1)[:,:185]
    rows = []
    for c in (22,44):
        for policy in POLICIES:
            key = f"{policy}/{c}"
            ref = "halt" if policy in POLICIES[:6] else "day1"
            rs = logs[key]
            assert len(rs)==185
            v = np.array([r["net"] for r in rs],float)
            diff = v-np.array([r["net"] for r in logs[f"{ref}/{c}"]],float)
            a = np.sort(v[np.isfinite(v)])
            rows.append([policy,c,len(a),185-len(a),sum(a>0),a.mean(),np.median(a),
                         a[:-3].mean(),sum(len(r["trades"]) for r in rs if r["net"] is not None),
                         ref,sum(np.isfinite(diff)),np.nanmean(diff),
                         *np.percentile(np.nanmean(diff[draws],axis=1),[2.5,97.5])])
    save("summary.csv","policy cost known unknown wins mean median without_top3 trades ref pairs delta lo hi",rows)
    daily = defaultdict(list)
    with (ROOT/"daily.csv").open() as f:
        for row in csv.DictReader(f):
            daily["/".join(row[k] for k in ("policy","cost","scenario"))].append(float(row["equity"]))
    rows = []
    for key,curve in daily.items():
        values = np.r_[100.,curve]
        dd = np.maximum.accumulate(values)-values
        trough = int(dd.argmax())
        rec = np.flatnonzero(values[trough:]>=values[:trough+1].max())
        rows.append([*key.split("/"),len(curve),values[-1]-100,np.diff(values).mean(),
                     sum(np.diff(values)>0),dd.max(),int(rec[0]) if len(rec) else None,
                     sum(r["gaps"] for r in logs[key]),logs[key][-1]["unknown"]])
    save("continuous.csv","policy cost scenario days net daily_mean positive_days max_dd days_from_trough_to_recovery forced_exits unknown_tick",rows)
