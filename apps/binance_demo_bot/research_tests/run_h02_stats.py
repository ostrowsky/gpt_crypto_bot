import numpy as np,json,csv,sqlite3,hashlib
from pathlib import Path
from scipy.stats import skew,kurtosis,norm
d=Path(__file__).resolve().parents[1]/".runtime"/"exp01-economic"
r=json.loads((d/"btc-replay.json").read_text())
assert len(r)==132
keys=[k for k in r if k.split("/")[-1].isdigit()]
assert all(not x["unknown"] and x["stopped"] for x in r.values())
n=len(r[keys[0]]["curve"])
rng=np.random.default_rng(27011)
dates=np.datetime64("2019-11-01")+np.arange(n)
def pnl(key):
    return np.diff([100]+r[key]["curve"])
changes=[];names=[]
for k in keys:
    for base in ["CASH","STOP","TARGET","15"]:
        b=np.zeros(n) if base=="CASH" else pnl(k.rsplit("/",1)[0]+"/"+base)
        changes.append(pnl(k)-b)
        names.append((k,base))
x=np.array(changes).T
active=np.flatnonzero(np.any(x!=0,axis=1))
boot=np.empty((10000,len(names)))
for i in range(0,10000,100):
    starts=rng.integers(n,size=(100,(n+13)//14))
    draws=((starts[:,:,None]+np.arange(14))%n).reshape(100,-1)[:,:n]
    weights=np.array([np.bincount(row,minlength=n)[active] for row in draws])
    boot[i:i+100]=weights@x[active]/n
means=x.mean(axis=0)
p=(1+(boot-means>=means-1e-14).sum(axis=0))/10001
order=np.argsort(p)
holm=np.empty_like(p)
holm[order]=np.minimum(1,np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)))
lo,hi=np.percentile(boot,[2.5,97.5],axis=0)
with (d/"h02-contrasts.csv").open("w",newline="") as f:
    w=csv.writer(f);w.writerow(["variant","vs","mean_daily_difference","low95","high95","p_one_sided","holm_within_H02"])
    for j,(k,b) in enumerate(names):w.writerow([k,b,means[j],lo[j],hi[j],p[j],holm[j]])
print(n,holm.min(),active[-1],len(names))
with (d/"h02-portfolio.csv").open("w",newline="") as f:
    w=csv.writer(f);w.writerow(["variant","trades","net","fees","PF","Sharpe","Sortino","max_dd","profitable_quarters","complete_quarters","last_exit_utc"])
    for k,v in r.items():
        a=pnl(k);eq=np.r_[100,v["curve"]];ret=a/eq[:-1]
        tr=np.diff([100]+[row[-1] for row in v["trades"]])
        q=(dates.astype("datetime64[M]").astype(int)//3)
        quarters=np.unique(q)[1:-1]
        w.writerow([k,len(tr),eq[-1]-100,sum(t[-2] for t in v["trades"]),tr[tr>0].sum()/-tr[tr<0].sum() if min(tr)<0 else None,ret.mean()/ret.std()*np.sqrt(365),ret.mean()/np.sqrt(np.mean(np.minimum(ret,0)**2))*np.sqrt(365) if min(ret)<0 else None,max(1-eq/np.maximum.accumulate(eq)),sum(a[q==j].sum()>0 for j in quarters),len(quarters),str(np.datetime64(v["trades"][-1][1],"ms"))])
