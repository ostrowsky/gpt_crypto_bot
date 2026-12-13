"""E4B: strictly offline experiments on frozen E4R windows."""
import csv
import json
import sys
from datetime import datetime, timezone
import numpy as np
from exp01_risk import ROOT as PRIOR, OLD, inputs, exit_at, cutoff, Gate, run_block

ROOT = PRIOR.parent/"boost"
EDGES = (0,25,50,100,200)


def blend(scores):
    return np.mean([scores[k] for k in ("light","cat","xgb")],axis=0)


def choose(history):
    if len(history)<20:
        return 0
    a = np.asarray(history,float)
    a = a[np.isfinite(a).all(1)]
    return EDGES[a.mean(0).argmax()] if len(a)>=20 else 0


def budget(score,c):
    edge = score*10000-c
    return np.where(edge>=100,30,np.where(edge>=50,20,10))


def utility(a,penalty):
    t,p = exit_at(a,8)
    path = np.r_[a[0,0],a[:t,3],p]
    return (p-path[0]-penalty*np.max(np.maximum.accumulate(path)-path))/path[0]


def first_day(origin,start):
    return max(0,(start-origin*900)//86400)


def train():
    ROOT.mkdir(exist_ok=True)
    sys.path.insert(0,str(PRIOR/"deps"))
    import lightgbm as lgb
    pool,models = [],{}
    for i in range(185):
        origin,ids,a,x = inputs(i)
        if i==cutoff(i) and len(pool)>=200:
            d = np.asarray(pool)
            for col,name in enumerate(("dd25","dd50")):
                models[name] = lgb.train(dict(objective="regression",max_depth=4,
                    num_leaves=16,learning_rate=.05,num_threads=2,verbosity=-1,seed=27011),
                    lgb.Dataset(d[:,:-2],label=d[:,col-2]),num_boost_round=60)
        assert bool(models)==json.loads((OLD/f"ml{i:03}.json").read_text())["cat"]
        np.savez(ROOT/f"{i:03}.npz",**{k:m.predict(x,num_threads=2) for k,m in models.items()})
        for j in np.flatnonzero(ids>=0):
            path = a[j,:576]
            if np.isfinite(path[0,0]):
                y = [utility(path,p) for p in (.25,.5)]
                if np.isfinite(y).all():
                    pool.append(np.r_[x[j],y])


def variants(scores,c,edge):
    for name in ("plain","light","cat","xgb","mean"):
        for pct in (3,5,10):
            yield f"{name}{pct}",pct,name,0
    for e in EDGES[1:]:
        yield f"edge{e}",5,"mean",e
    yield "adaptive",5,"mean",edge
    yield "sized",5,"mean",0
    yield "dd25",5,"dd25",0
    yield "dd50",5,"dd50",0


def run(c):
    history = []
    states = {}
    dates = [0]+[int(datetime(y,1,1,tzinfo=timezone.utc).timestamp()) for y in (2022,2024)]
    for i in range(185):
        origin,ids,a,x = inputs(i)
        with np.load(PRIOR/f"{i:03}.npz") as p:
            scores = dict(p)
        with np.load(ROOT/f"{i:03}.npz") as p:
            trained = bool(p.files)
            scores.update(p)
        scores["mean"] = blend(scores)
        edge = choose(history)
        logs = {}
        cache = {}
        for label,pct,name,e in variants(scores,c,edge):
            policy = f"day{pct}"
            score = scores.get(name,np.ones(96)) if trained else np.ones(96)
            budgets = budget(score,c) if label=="sized" else None
            selected = np.where(score>(c+e)/10000,ids,-1)

            def block(day,cash,scenario):
                chosen = selected.copy()
                chosen[:day*8] = -1
                key = (chosen.tobytes(),pct,cash,scenario,budgets is not None)
                if key not in cache:
                    pack = origin,chosen,a,x,{}
                    cache[key] = run_block(pack,policy,c,Gate(policy,cash),cash,
                                           scenario,budgets=budgets)
                return cache[key]

            logs[label] = block(0,100.,False)
            for date in dates:
                day = first_day(origin,date)
                if day>=14:
                    continue
                for scenario in ("strict","reopen","loss"):
                    tag = f"{label}/{date}/{scenario}"
                    cash = states.get(tag,100.)
                    if cash is None:
                        continue
                    result = block(day,cash,False if scenario=="strict" else "reopen")
                    if scenario=="loss" and result["net"] is None:
                        result = block(day,cash,"loss")
                    states[tag] = result["daily"][-1] if result["net"] is not None else None
                    logs[tag] = [result["daily"][day:],result["gaps"],result["unknown"],
                                 sum(t[4]==0 for t in result["trades"])]
        if trained:
            history.append([logs[k]["net"] for k in ["mean5"]+[f"edge{e}" for e in EDGES[1:]]])
        old = json.loads((PRIOR/f"{i:03}.json").read_text())
        for pct in (3,5,10):
            assert logs[f"plain{pct}"]==old[f"day{pct}/{c}"]
        (ROOT/f"{c}-{i:03}.json").write_text(json.dumps(dict(edge=edge,origin=origin,
            blocks=logs),allow_nan=False))
        if i%40==0:
            print(c,i,flush=True)


def save(file,header,rows):
    with (ROOT/file).open("w",newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header.split())
        writer.writerows(rows)


def report():
    from collections import defaultdict
    starts = np.random.default_rng(27011).integers(185,size=(10000,47))
    draws = ((starts[:,:,None]+np.arange(4))%185).reshape(10000,-1)[:,:185]
    summaries,continuous,choices = [],[],[]
    for c in (22,44):
        windows = defaultdict(list)
        paths = defaultdict(list)
        for i in range(185):
            ep = json.loads((ROOT/f"{c}-{i:03}.json").read_text())
            origin = ep["origin"]*900
            if i==0:
                start = origin
            assert origin==start+i*14*86400
            choices.append([c,i,ep["edge"]])
            for label,r in ep["blocks"].items():
                if "/" in label:
                    paths[label].append(r)
                else:
                    windows[label].append(r)
        assert len(windows)==23 and len(paths)==207
        for label,pct,name,e in variants({},c,0):
            ref = f"plain{pct}"
            if label.startswith("edge") or label in ("adaptive","sized"):
                ref = "mean5"
            if label.startswith("dd"):
                ref = "light5"
            rs = windows[label]
            assert len(rs)==185
            v = np.array([r["net"] for r in rs],float)
            d = v-np.array([r["net"] for r in windows[ref]],float)
            a = np.sort(v[np.isfinite(v)])
            summaries.append([label,c,len(a),185-len(a),sum(a>0),a.mean(),np.median(a),
                              a[:-3].mean(),sum(len(r["trades"]) for r in rs if r["net"] is not None),
                              ref,sum(np.isfinite(d)),np.nanmean(d),
                              *np.percentile(np.nanmean(d[draws],axis=1),[2.5,97.5])])
        for tag,blocks in paths.items():
            label,date,scenario = tag.split("/")
            stamp = max(int(date),start)
            equity = np.array([100.]+[x for b in blocks for x in b[0]])
            pnl = np.diff(equity)
            if blocks[-1][2] is None:
                assert len(pnl)==(origin+14*86400-stamp)//86400
            continuous.append([label,c,datetime.fromtimestamp(stamp,timezone.utc).date(),scenario,
                               len(pnl),blocks[-1][2] is None,equity[-1]-100,pnl.mean(),sum(pnl>0),
                               100*np.max(1-equity/np.maximum.accumulate(equity)),
                               sum(b[1] for b in blocks),sum(b[3] for b in blocks)])
    save("summary.csv","name cost known unknown wins mean median without_top3 trades ref pairs delta lo hi",summaries)
    save("continuous.csv","name cost start scenario days complete net daily_mean positive_days dd_pct gap_exits writeoffs",continuous)
    save("thresholds.csv","cost window extra_bp",choices)
