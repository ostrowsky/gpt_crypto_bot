import sys,json,hashlib
from pathlib import Path
import numpy as np
d=Path(__file__).resolve().parents[1]/".runtime"/"exp01-economic"
sys.path.insert(0,str(d.parents[1]/"src"/"binance_demo_bot"))
from exp01_h02 import load_pair, replay, HORIZONS, DAY, STEP
idx=d/"daily-index"/(hashlib.sha256(b"BTCUSDT").hexdigest()+".json")
bars=load_pair(d,idx)
start=int(np.datetime64("2019-11-01","ms").astype(int))
end=int(np.datetime64("2026-12-11","ms").astype(int))
bars=bars[(bars[:,0]>=start)&(bars[:,0]<end)]
data=np.full(((end-start)//STEP,4),np.nan)
data[((bars[:,0]-start)//STEP).astype(int)]=bars[:,1:]
out={}
for delay in (0,1):
    for cost in (22,44,12,35,50,80):
        for label in ["STOP","TARGET"]+HORIZONS.tolist():
            barrier=label if isinstance(label,str) else None
            r=replay(data,start,15 if barrier else label,cost,delay,barrier)
            check=100.
            for begin,finish,op,cl,q,fees,balance in r["trades"]:
                check+=(cl-op)*q-fees
                assert abs(check-balance)<1e-8
            out[f"{delay}/{cost}/{label}"]=r
        tmp=d/"btc-replay.tmp"
        tmp.write_text(json.dumps(out))
        tmp.replace(d/"btc-replay.json")
        print(delay,cost,[(k,len(v["trades"]),round(v["equity"],4),v["unknown"]) for k,v in out.items() if k.startswith(f"{delay}/{cost}/")],flush=True)
