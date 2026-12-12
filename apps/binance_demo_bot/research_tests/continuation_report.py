import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from exp01_next_replay import load, RESULT, ROOT, NAMES, HORIZONS


def stats(a):
    rng = np.random.default_rng(27011)
    n = len(a)
    mean = a.mean(axis=0)
    active = np.flatnonzero(np.any(a!=0,axis=1))
    boot = []
    for i in range(100):
        starts = rng.integers(n,size=(100,(n+13)//14))
        idx = ((starts[:,:,None]+np.arange(14))%n).reshape(100,-1)[:,:n]
        counts = np.array([np.bincount(row,minlength=n)[active] for row in idx])
        boot.append(counts@a[active]/n)
    dist = np.concatenate(boot)
    p = (1+(dist-mean>=mean-1e-14).sum(axis=0))/10001
    order = p.argsort()
    adj = np.empty_like(p)
    adj[order] = np.minimum(1,np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)))
    return np.column_stack((mean,np.percentile(dist,[2.5,97.5],axis=0).T,adj))


def report():
    groups = load()
    ret = np.concatenate([g[2] for g in groups])
    print("observations",sum(int(g[3].sum()) for g in groups))
    daily = ret[:,:,7].reshape(-1,96,5).mean(axis=1,dtype=float)
    good = np.isfinite(daily).all(axis=1)
    print("days",good.sum(),"net",daily[good].mean(axis=0)-22)
    print("24h contrasts",stats(daily[good,1:]-daily[good,:1]))
    averages = []
    with (RESULT/"market.csv").open("w",newline="") as f:
        w = csv.writer(f)
        w.writerow(["minutes","common","missing",*NAMES])
        for col,h in enumerate(HORIZONS):
            valid = np.isfinite(ret[:,:,col]).all(axis=1)
            avg = ret[valid,:,col].mean(axis=0,dtype=float)-22
            w.writerow([h,valid.sum(),len(valid)-valid.sum(),*avg])
            averages.append(avg)
    print("net by horizon",np.round(averages,2))
    variants = {}
    for name in NAMES:
        pack = json.loads((RESULT/(name+".json")).read_text())
        valid = [x["net"] for x in pack["episodes"] if x["net"] is not None]
        print(name,"episodes",len(valid),sum(x>0 for x in valid),round(np.mean(valid),4))
        for key,value in pack["results"].items():
            variants[name+"/"+key] = value
    for name in NAMES[:4]:
        extra = json.loads((RESULT/(name+"-path.json")).read_text())
        for key,value in extra.items():
            variants[name+"/path"+key] = value
    reference = json.loads((ROOT/"btc-replay.json").read_text())
    names = []
    diffs = []
    with (RESULT/"portfolio.csv").open("w",newline="") as f:
        w = csv.writer(f)
        w.writerow(["key","net","trades","unknown","missing","stopped"])
        for key,v in variants.items():
            cash = 100
            last = 0
            for sid,start,end,op,cl,q,fee,actual in v["trades"]:
                assert start>=last and q*op<=30.00001
                cash += (cl-op)*q-fee
                assert abs(cash-actual)<1e-7
                last = end
            w.writerow([key,v["net"],len(v["trades"]),v["unknown"],v["missing"],v["stopped"]])
            if v["unknown"] is not None:
                continue
            assert abs(cash-v["curve"][-1])<1e-7
            name,code,cost = key.split("/")
            control = "growth/base" if code=="base" else name+"/base"
            if code.startswith("path"):
                control = name+"/fixed-"+code[-1] if code[4]=="0" else name+"/path0-"+code[-1]
            if code.startswith("atr"):
                control = name+"/fixed-"+code[-1]
            for label,comp in (("cash",None),("btc",reference["0/"+cost+"/STOP"]),("control",variants[control+"/"+cost])):
                if comp and comp["unknown"] is not None and comp["unknown"] is not False:
                    continue
                delta = np.diff([100]+v["curve"])
                if comp:
                    delta -= np.diff([100]+comp["curve"])
                names.append([key,label])
                diffs.append(delta)
    results = stats(np.array(diffs).T)
    with (RESULT/"contrasts.csv").open("w",newline="") as f:
        w = csv.writer(f)
        w.writerow(["key","vs","mean","low","high","holm"])
        for key,row in zip(names,results):
            w.writerow(key+list(row))
    print("contrasts",len(names),results[:,-1].min())
    for prefix in ["base","gate","fixed","atr","path"]:
        rows = [(v["net"],k,len(v["trades"])) for k,v in variants.items() if k.endswith("/22") and k.split("/")[1].startswith(prefix) and v["net"] is not None]
        print(prefix,"top",sorted(rows,reverse=True)[:4],"max n",max(r[2] for r in rows))
    print("unknown",sum(v["unknown"] is not None for v in variants.values()))
    fig,ax=plt.subplots(figsize=(11,5),layout="constrained")
    for j,label in enumerate(["Рост","Остаточный рост","Падение","Остаточное падение","Случайная пара"]):
        ax.plot(range(9),np.array(averages)[:,j],marker="o",label=label)
    ax.axhline(0,color="black",lw=.8)
    ax.set_xticks(range(9),["5 м","15 м","30 м","1 ч","2 ч","4 ч","8 ч","24 ч","48 ч"])
    ax.set_ylabel("Средний результат, базисные пункты")
    ax.legend()
    ax.grid(alpha=.18)
    ax.set_title("Одинаковые моменты выбора внутри каждого срока · расходы 22 б.п.")
    fig.savefig(RESULT/"h07.png",dpi=135)
