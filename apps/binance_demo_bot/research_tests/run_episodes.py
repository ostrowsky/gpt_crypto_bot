import sys,json,csv
from pathlib import Path
import numpy as np
d=Path(__file__).resolve().parents[1]/".runtime"/"exp01-economic"
sys.path.insert(0,str(d.parents[1]/"src"/"binance_demo_bot"))
from exp01_h02 import replay,HORIZONS,STEP
import hashlib
from exp01_h02 import load_pair
bars=load_pair(d,d/"daily-index"/(hashlib.sha256(b"BTCUSDT").hexdigest()+".json"))
folds=json.loads((d/"walk-forward.json").read_text())["folds"]
results=[]
for fold in folds:
    start,end=[int(np.datetime64(fold[k][:10],"ms").astype(int)) for k in ("test_from","test_end")]
    current=bars[(bars[:,0]>=start)&(bars[:,0]<end)]
    data=np.full(((end-start)//STEP,4),np.nan)
    data[((current[:,0]-start)//STEP).astype(int)]=current[:,1:]
    for cost in (22,44):
        for h in ["STOP","TARGET"]+HORIZONS.tolist():
            b=h if isinstance(h,str) else None
            r=replay(data,start,15 if b else h,cost,0,b)
            results.append(dict(fold=fold["fold"],full=fold["full_calendar_fold"],start=fold["test_from"][:10],cost=cost,horizon=h,unknown=r["unknown"],net=r["equity"]-100,closed=len(r["trades"]),stopped=r["stopped"]))
with (d/"h02-separate-episodes.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=results[0]);w.writeheader();w.writerows(results)
for h in ["STOP"]+HORIZONS.tolist():
    x=[r for r in results if r["full"] and r["cost"]==22 and r["horizon"]==h and not r["unknown"]]
    print(h,len(x),sum(r["net"]>0 for r in x),round(np.mean([r["net"] for r in x]),4),sum(r["closed"] for r in x))
