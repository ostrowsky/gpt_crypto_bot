"""EXP-01-S. Isolated calendar episodes with historical features carried in."""
import json
import os
import numpy as np
from exp01_next_replay import load, simulate, quote, protected, forecast, SYMBOLS
from exp01_next import DEST, RESULT, NAMES

OUT = RESULT/"starts"
PERIOD = 14*96


def windows(n):
    for i in range(0,n-PERIOD+1,PERIOD):
        yield slice(i,i+PERIOD)


def select(ids,span):
    chosen = ids[span].copy()
    chosen[-96:] = -1
    return chosen


def audit(row):
    cash = 100.
    last = 0
    for sid,begin,end,op,cl,qty,fee,balance in row["trades"]:
        cash += (cl-op)*qty-fee
        if begin<last or abs(cash-balance)>1e-7 or qty*op>30.00001:
            raise ValueError("Invalid trade")
        last = end
    if row["unknown"] is None and abs(cash-100-row["net"])>1e-7:
        raise ValueError("Invalid balance")


def run():
    OUT.mkdir(exist_ok=True)
    groups = load()
    start = groups[0][0]
    leaders = np.concatenate([g[1] for g in groups])
    returns = np.concatenate([g[2] for g in groups])
    volume = []
    for i in range(1,30):
        with np.load(DEST/str(i)/"test.npz") as pack:
            volume.append(pack["leaders"][:,1])
    choices = {name:leaders[:,k] for k,name in enumerate(NAMES)}
    choices["volume"] = np.concatenate(volume)
    choices["btc"] = np.full(len(leaders),SYMBOLS.index("BTCUSDT"))
    predictions = {}
    for k,name in enumerate(NAMES[:4]):
        daily = returns[:,k,7].reshape(-1,96).mean(axis=1,dtype=float)
        predictions[name] = np.array([forecast(daily,i) for i in range(len(daily))])
    for step,span in enumerate(windows(len(leaders))):
        path = OUT/f"{step:03}.json"
        if path.exists():
            continue
        origin = start+span.start
        records = {}
        for name,ids in choices.items():
            selected = select(ids,span)
            for cost in (22,44):
                label = f"{cost}/{name}"
                if name=="btc":
                    records[label] = protected(selected,origin,None,True,cost,hold_bars=3)
                    continue
                records[label] = simulate(selected,origin,1440,cost,quote)
                if name in predictions:
                    estimates = predictions[name][span.start//96:span.stop//96]
                    for mult in (1,1.5,2,"lower"):
                        ok = estimates[:,1]>cost if mult=="lower" else estimates[:,0]>cost*mult
                        gated = np.where(ok.repeat(96),selected,-1)
                        records[f"{label}/gate{mult}"] = simulate(gated,origin,1440,cost,quote)
                if name=="residual":
                    for tag,params in (("fixed",None),("atr15",(1,1.5)),("atr2",(1,2)),("atr3",(1.5,3))):
                        for adverse in (True,False):
                            records[f"{label}/{tag}-{int(adverse)}"] = protected(selected,origin,params,adverse,cost)
        for row in records.values():
            audit(row)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(origin=origin,records=records)))
        os.replace(tmp,path)
        if step%10==0:
            print(step,flush=True)
