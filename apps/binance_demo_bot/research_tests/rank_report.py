from pathlib import Path
import csv,json,hashlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
d=Path(__file__).resolve().parents[1]/".runtime"/"exp01-economic"
out=d/"h04-results"
names=["random","volume","momentum","ridge","rmse","query","lambda"]
horizons=[5,15,30,60,120,240,480,1440,2880]
keys=[(s,k,h) for s in names for k in [1,3,5,10] for h in horizons]
daily=[];count=[];sums=[];equal=[];groups=universe=0
for i in range(1,30):
    folder=out/str(i)
    info=json.loads((folder/"done.json").read_text())
    assert hashlib.sha256((folder/"test.npz").read_bytes()).hexdigest()==info["sha256"]
    with np.load(folder/"test.npz") as pack:
        a=pack["gain"].reshape(-1,96,len(keys))
        equal.append(pack["equal"][:,7].reshape(-1,96))
        groups+=len(pack["universe"]);universe+=int(pack["universe"].sum())
        count.append(np.isfinite(a).sum(axis=1))
        sums.append(np.nansum(a,axis=1,dtype=float))
        daily.append(a.reshape(-1,96,7,4,9)[:,:,:,0,7].copy())
n=np.concatenate(count).sum(axis=0)
gross=np.concatenate(sums).sum(axis=0)/n
with (out/"basket.csv").open("w",newline="") as f:
    w=csv.writer(f); costs=[12,22,35,44,50,80]
    w.writerow(["method","K","minutes","observed","absent_or_unknown","gross_bps"]+[f"net_{c}" for c in costs])
    for idx,key in enumerate(keys):w.writerow([*key,n[idx],groups-n[idx],gross[idx],*[gross[idx]-c for c in costs]])
a=np.concatenate(daily)
e=np.concatenate(equal)
common=np.isfinite(a).all(axis=2)
matched=np.where(common[:,:,None],a,np.nan)
complete=common.all(axis=1)
scores=matched[complete].mean(axis=1,dtype=float)
print("groups, candidates, paired, complete days",groups,universe,common.sum(),complete.sum())
print("common net",scores.mean(axis=0)-22,"equal complete",np.isfinite(e).all(axis=1).sum())
paired_equal=complete & np.isfinite(e).all(axis=1)
print("paired equal weight days",paired_equal.sum(),"difference vs equal weight",(a[paired_equal].mean(axis=1)-e[paired_equal].mean(axis=1)[:,None]).mean(axis=0))
pnl=[];episode=[]
for name in names:
    data=json.loads((out/(name+"-portfolio.json")).read_text())
    main=data["main"]["22/1440"]
    valid=[item["net"] for item in data["episodes"]["22"] if item["unknown"] is None]
    print(name,len(main["trades"]),main["net"],len(valid),sum(x>0 for x in valid),np.mean(valid),data["main"]["44/1440"]["net"])
    episode.append(np.mean(valid))
    if main["unknown"] is None:pnl.append(np.diff([100]+main["curve"]))
    else:pnl.append(np.full(len(e),np.nan))
def bootstrap(x):
    rng=np.random.default_rng(27011)
    n=len(x)
    b=[]
    for i in range(100):
        starts=rng.integers(n,size=(100,(n+13)//14))
        indices=((starts[:,:,None]+np.arange(14))%n).reshape(100,-1)[:,:n]
        b.append(x[indices].mean(axis=1))
    dist=np.concatenate(b)
    mean=x.mean(axis=0)
    p=(1+np.sum(dist-mean>=mean-1e-14,axis=0))/10001
    ix=np.argsort(p)
    adj=np.empty_like(p)
    adj[ix]=np.minimum(1,np.maximum.accumulate(p[ix]*np.arange(len(p),0,-1)))
    return np.stack([mean,*np.percentile(dist,[2.5,97.5],axis=0),adj],axis=1)
pnl=np.array(pnl).T
base=np.diff([100]+json.loads((d/"btc-replay.json").read_text())["0/22/STOP"]["curve"])
for label,matrix in [("market",np.hstack([scores-22,scores-scores[:,[0]]])),("portfolio",np.hstack([pnl,pnl-base[:,None],pnl-pnl[:,[0]]]))]:
    valid=np.isfinite(matrix).all(axis=0)
    stats=bootstrap(matrix[:,valid])
    np.savetxt(out/(label+"-stats.csv"),np.c_[np.where(valid)[0],stats],delimiter=",",header="index,mean,lo,hi,holm")
    print(label,stats[:7].round(5))
fig,axes=plt.subplots(1,2,figsize=(12,5),layout="constrained")
labels=["Случайный","Оборот","Импульс","Ridge","CatBoost RMSE","QueryRMSE","LambdaMart"]
for ax,values,title in zip(axes,[scores.mean(axis=0)-22,episode],["Равные даты · top-1 за 24 ч, б.п.","Средний завершённый запуск, USDT"]):
    ax.barh(labels,values,color=["#007c79" if x>0 else "#b54d31" for x in values])
    ax.axvline(0,color="black",lw=.7);ax.set_title(title);ax.invert_yaxis()
fig.suptitle("H04   /   Выбор одной пары   •   22 б.п. на цикл")
fig.savefig(out/"comparison.png",dpi=140)
