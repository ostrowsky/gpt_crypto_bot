"""Causal hourly BTC sensitivity and separate missing-return marks."""
import csv
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import exp04_replay as g
from exp04_replay import a

DIR = g.OUT/"features"
START = int(np.datetime64("2017-08-01","D").astype(int))*288


def hours(t):
    return t//12-1


def returns(t,p,n):
    result = np.full(n,np.nan)
    ends = np.flatnonzero((t+1)%12 == 0)
    ends = ends[ends>=11]
    ends = ends[t[ends]-t[ends-11]==11]
    result[t[ends]//12] = p[ends]
    return np.diff(np.log(result),prepend=np.nan)


def beta(x,y):
    mask = np.isfinite(x+y)
    def roll(z):
        cs = np.r_[0.,np.cumsum(np.where(mask,z,0.),dtype=float)]
        return cs[1:]-cs[np.maximum(np.arange(len(z))-167,0)]
    n = roll(mask)
    v = n*roll(x*x)-roll(x)**2
    return np.divide(n*roll(x*y)-roll(x)*roll(y),v,out=np.full(len(x),np.nan),
                     where=(n>=120)&(v>0))


def partial(t,op,cl,entry,cut):
    res = np.full(len(entry),np.nan)
    if len(t):
        j = np.searchsorted(t,entry+1)
        k = np.flatnonzero((j<len(t)) & (entry+289<=cut))
        k = k[t[j[k]]==entry[k]+1]
        edges = np.r_[np.flatnonzero(np.diff(t)>1),len(t)-1]
        end = edges[np.searchsorted(edges,j[k])]
        use = t[end] < entry[k]+288
        res[k[use]] = (cl[end[use]]/op[j[k[use]]]-1)*10000
    return res


def tag():
    state = a.get(g.OUT/"status.json")
    a.require(state["status"]=="PASS","replay")
    return g.signature([state["tag"],a.sha(Path(__file__)),a.sha(a.OUT/"verified.csv")])


def worker(i):
    runid = tag()
    with (a.OUT/"verified.csv").open(encoding="utf8") as f:
        records = list(csv.DictReader(f))
    def data(row):
        name = row["symbol"]
        key = g.hashlib.sha256(name.encode()).hexdigest()+".json"
        bars = a.candles.load_pair(a.ROOT,a.ROOT/"daily-index"/key)
        a.require(g.hashlib.sha256(bars.tobytes()).hexdigest()==row["digest"],name)
        return bars[:,0].astype(int)//300000,bars[:,1],bars[:,4]
    def hourly(t,p):
        return returns(t-START,p,(a.CUTOFF-START)//12)
    t,_,p = data(next(row for row in records if row["symbol"]=="BTCUSDT"))
    btc = hourly(t,p)
    for row in records[i::4]:
        path = DIR/(row["sid"]+".npz")
        if a.ready(path,runid):
            continue
        t,op,p = data(row)
        if not len(t):
            a.checkpoint(path,runid,first=-1,b=np.full(len(btc),np.nan),e=[],v=[],terminal=[])
            continue
        # Only windows with a break need marks, wholly separate from feature arrays.
        gap = t[np.r_[np.diff(t)>1,True]]
        e = np.unique((gap[:,None]-np.arange(1,289))//3)*3
        v = partial(t,op,p,e,a.CUTOFF)
        k = np.isfinite(v)
        a.checkpoint(path,runid,first=t[0],b=beta(btc,hourly(t,p)),e=e[k],v=v[k],
                     terminal=(e[k]+288>t[-1]))


def run():
    charge = g.budget()
    DIR.mkdir(exist_ok=True)
    children = []
    try:
        for i in range(4):
            cmd = f"import sys;sys.path.insert(0,sys.argv[1]);import exp04_features as f;f.worker({i})"
            children.append(subprocess.Popen([sys.executable,"-c",cmd,str(g.SRC)]))
        while any(p.poll() is None for p in children):
            time.sleep(10)
            charge()
            a.require(all(p.poll() in (None,0) for p in children),"worker")
        a.require(all(p.returncode==0 for p in children),"worker")
        print("features",len(list(DIR.glob("*.npz"))),charge())
    finally:
        for p in children:
            if p.poll() is None:
                p.terminate()
                p.wait()
