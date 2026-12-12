"""Causal 15-minute ranking panel. One symbol in memory, one atomic shard."""
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
from exp01_h02 import HORIZONS, STEP, load_pair

ROOT = Path(__file__).resolve().parents[2]/".runtime"/"exp01-economic"
OUT = ROOT/"h04"


def panel(bars):
    ts = bars[:,0].astype(np.int64)
    indices = np.flatnonzero(ts % (3*STEP) == 2*STEP)
    i = indices[indices >= 287]
    i = i[ts[i]-ts[i-287] == 287*STEP]
    if not len(i):
        return np.empty((0,18), dtype=np.float32)
    opening, high, low, close, volume = bars[:,1:].T
    turnover = np.r_[0.,volume.cumsum()]
    daily = turnover[i+1]-turnover[i-287]
    i = i[(daily > 0) & (turnover[i+1] > turnover[i-2])]
    daily = turnover[i+1]-turnover[i-287]
    result = np.full((len(i),18), np.nan, dtype=np.float32)
    result[:,0] = (ts[i]+STEP)//(3*STEP)
    for col, length in enumerate((3,12,48,288),1):
        result[:,col] = close[i]/opening[i-length+1]-1
    result[:,5] = np.log1p(daily)
    result[:,6] = (turnover[i+1]-turnover[i-11])/daily
    squares = np.r_[0.,np.square(np.log(close/opening)).cumsum()]
    result[:,7] = np.sqrt(squares[i+1]-squares[i-287])
    result[:,8] = high[i]/low[i]-1
    for col, horizon in enumerate(HORIZONS,9):
        end = i+1+horizon//5
        rows = np.flatnonzero(end < len(ts))
        rows = rows[ts[end[rows]]-ts[i[rows]] == (1+horizon//5)*STEP]
        result[rows,col] = (close[end[rows]]/opening[i[rows]+2]-1)*10000
    return result


def build():
    OUT.mkdir(exist_ok=True)
    for index in sorted((ROOT/"daily-index").glob("*.json")):
        target = OUT/index.with_suffix(".npy").name
        if target.exists() and (OUT/index.name).exists():
            continue
        symbol = json.loads(index.read_text())["symbol"]
        array = panel(load_pair(ROOT,index,with_volume=True))
        tmp = target.with_suffix(".partial")
        with tmp.open("wb") as stream:
            np.save(stream,array)
        digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
        os.replace(tmp,target)
        record = dict(symbol=symbol,rows=len(array),digest=digest,completed=time.time())
        tmp.write_text(json.dumps(record))
        os.replace(tmp,OUT/index.name)


if __name__ == "__main__":
    build()
