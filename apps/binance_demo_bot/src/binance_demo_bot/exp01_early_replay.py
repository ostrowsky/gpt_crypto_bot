"""Evaluate four early signals against the frozen EXP-01-S episodes."""
import hashlib
import json
import os
import numpy as np
from exp01_early import OUT, neighbors, spread
from exp01_starts import OUT as PRIOR, PERIOD, audit
from exp01_next_replay import SYMBOLS, quote, simulate


def run():
    episodes = [json.loads((PRIOR/f"{i:03}.json").read_text()) for i in range(185)]
    start = episodes[0]["origin"]//12
    assert all(e["origin"]==start*12+i*PERIOD for i,e in enumerate(episodes))
    stamps = {r["symbol"]:r["sha"] for p in OUT.glob("worker*.jsonl")
              for r in map(json.loads,p.read_text().splitlines())}
    assert len(stamps)==len(SYMBOLS)==797
    files = []
    for sym in SYMBOLS:
        p = OUT/(hashlib.sha256(sym.encode()).hexdigest()+".npy")
        if hashlib.sha256(p.read_bytes()).hexdigest()!=stamps[sym]:
            raise ValueError(sym)
        files.append(p)
    for hypothesis in range(1,5):
        folder = OUT/f"E{hypothesis}"
        folder.mkdir(exist_ok=True)
        grid = np.full((185*112+240,len(files)),np.nan)
        for sid,path in enumerate(files):
            a = np.load(path)
            idx = a[:,0].astype(int)-start+240
            ok = (idx>=0)&(idx<len(grid))
            grid[idx[ok],sid] = a[ok,hypothesis]
        for i,episode in enumerate(episodes):
            target = folder/f"{i:03}.json"
            if target.exists():
                continue
            pos = 240+i*112
            score = grid[pos:pos+104]
            if hypothesis==4:
                peer,corr = neighbors(grid[pos-240:pos])
                score = spread(score,peer,corr)
            active = np.isfinite(score)
            best = np.argmax(np.where(active,score,-np.inf),axis=1)
            best[~active.any(axis=1)] = -1
            selected = np.full(PERIOD,-1,dtype=int)
            selected[:104*12:12] = best
            record = dict(origin=episode["origin"],leaders=best.tolist(),candidates=int(active.sum()),
                          triggers=int((best>=0).sum()),records={})
            if hypothesis==4:
                record["peers"] = peer[best[best>=0]].tolist()
            for cost in (22,44):
                r = simulate(selected,episode["origin"],1440,cost,quote)
                audit(r)
                record["records"][str(cost)] = r
            tmp = target.with_suffix(".tmp")
            tmp.write_text(json.dumps(record,allow_nan=False))
            os.replace(tmp,target)
        print(hypothesis,len(list(folder.glob("*.json"))),flush=True)
