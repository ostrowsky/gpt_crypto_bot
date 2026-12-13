"""Retrospective H01-H04, no execution adapter."""
import csv
import gzip
import json
import warnings
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
import exp02_diagnosis as d
from exp02_diagnosis import ex,s,START,N,digest
from exp02_inference import infer

ROOT = ex.ROOT/"selection"
NAMES = ("Clean35","H01","H02","H03","H04")


def threshold(regimes):
    return np.array([{"up":22,"down":60}.get(r,35) for r in regimes])


def breadth(x):
    w = np.lib.stride_tricks.sliding_window_view(x,8,axis=0)
    gains = np.prod(1+w,axis=2)-1
    n = np.isfinite(gains).sum(1)
    return np.divide((gains>0).sum(1),n,out=np.full(len(n),np.nan),where=n>=30)


def relative(a):
    prior = a[:,1:]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",RuntimeWarning)
        return np.where(np.isfinite(prior).sum(1)>=5,a[:,0]-np.nanmedian(prior,axis=1),np.nan)


def mature(j,cut):
    return j+8<cut


def predict(train,y,test):
    med = np.nanmedian(train,axis=0)
    assert np.isfinite(med).all()
    a = np.where(np.isfinite(train),train,med)
    sd = a.std(0)
    scale = np.where(sd>1e-10,sd,1)
    avg = a.mean(0)
    def design(x):
        x = (np.where(np.isfinite(x),x,med)-avg)/scale
        return np.column_stack((np.ones(len(x)),x))
    x = design(a)
    def objective(w):
        z = x@w
        loss = (np.logaddexp(0,z)-y*z).sum()+.5*w[1:]@w[1:]
        return loss,x.T@(expit(z)-y)+np.r_[0,w[1:]]
    fit = minimize(objective,np.zeros(x.shape[1]),method="L-BFGS-B",jac=True,
                   options={"maxiter":500,"ftol":1e-12})
    if not fit.success:
        raise RuntimeError(fit.message)
    return expit(design(test)@fit.x)


def ap(y,p):
    if not y.sum():
        return None
    order = np.argsort(-p)
    last = np.r_[p[order][1:]!=p[order][:-1],True]
    hits = np.cumsum(y[order])[last]
    return np.sum(np.diff(np.r_[0,hits])*hits/(np.flatnonzero(last)+1))/hits[-1]


def checksum(folder):
    return {line[66:]:line[:64] for line in (folder/"sha256.txt").read_text().splitlines()}


def cached():
    stamps = checksum(s.ROOT)
    cache = {}
    for i in range(185):
        file = s.ROOT/f"cache{i:03}.gz"
        assert digest(file)==stamps[file.name]
        with gzip.open(file,"rt") as f:
            rows = json.load(f)
        for k,(sid,_,one,long) in rows.items():
            if int(k)%6==0:
                cache[i*112+int(k)//6] = (sid,one,one if long is None else long)
    return cache


def replay(name,ids,mask,cache):
    selected = np.where(mask,ids,-1)
    selected[-16:] = -1
    def get(j,mode):
        sid,one,long = cache[j]
        assert sid==selected[j]
        return one if mode=="strict" else long
    out = {"strict":[]}
    for i in range(185):
        lo = 112*i
        out["strict"].append(s.tm.simulate(selected[lo:lo+112],0,1,
            lambda k:get(lo+k,"strict"),False,START+i*4032))
    for mode in ("fixed","carry"):
        out[mode] = s.tm.simulate(selected,0,1,lambda j:get(j,mode),mode=="carry")
    for item in out["strict"]+[out["fixed"],out["carry"]]:
        for o in item["orders"]:
            o["j"] *= 6
            if o["net"] is not None:
                assert abs(o["net"]+sum(p*z+fee for _,p,z,fee,_ in o["fills"]))<1e-7
    if name=="Clean35":
        ref = s.ROOT/"35-clean0.json"
        assert digest(ref)==checksum(s.ROOT)[ref.name]
        assert out==json.loads(ref.read_text())
    (ROOT/(name+".json")).write_text(json.dumps(out,allow_nan=False))
    print(name,out["carry"]["net"],flush=True)


def features():
    ids,peers,p,clean = d.inputs()
    js = np.flatnonzero(clean)
    root = ex.ROOT/"controls"
    for folder,names in [(root,["returns.npy","factors.npy"]),
                         (s.tm.ROOT,["panel.npz","scores.npy","btc.npy"]),
                         (d.ROOT,["labels.csv"])]:
        stamps = checksum(folder)
        for name in names:
            assert digest(folder/name)==stamps[name]
    r = np.load(root/"returns.npy",mmap_mode="r")
    factors = np.load(root/"factors.npy",mmap_mode="r")
    wide = breadth(r[233:,~d.BAD])
    v = factors[240:,:,0]
    market = np.where(np.isfinite(r[240:])&~d.BAD,v,np.nan)
    valid = np.isfinite(market).any(1)
    median = np.full(N,np.nan)
    median[valid] = np.nanmedian(market[valid],axis=1)
    turnover = v[np.arange(N),ids]
    ratio = relative(factors[240+np.arange(N)[:,None]-8*np.arange(8),ids[:,None],0])
    regimes = np.repeat(s.regimes(),8)
    cut = threshold(regimes)
    base = clean&(p>.0035)
    masks = dict(Clean35=base,H01=clean&(p>cut/10000),H02=base&(wide>=.5),
                 H03=base&(turnover>=median)&(ratio>=0))
    with np.load(s.tm.ROOT/"panel.npz") as f:
        old = f["x"][0,js]
    a = r[js+240,ids[js]]
    b = r[js+240,peers[js]]
    x = np.column_stack([old,p[js],wide[js],factors[js+240,ids[js]],ratio[js],a,b])
    with (d.ROOT/"labels.csv").open(encoding="utf8") as stream:
        labels = list(csv.DictReader(stream))
    np.testing.assert_equal(js,[int(row["j"]) for row in labels])
    y = np.array([int(float(row["next24"])>=.10) if row["next24"] else np.nan for row in labels])
    assert not np.isfinite(y[js+8>=N]).any()
    return ids,js,masks,x,y,np.column_stack([p,cut,wide,turnover,median,ratio])


def initial():
    ROOT.mkdir(exist_ok=True)
    ids,js,masks,x,y,aux = features()
    cache = cached()
    for name in NAMES[:4]:
        replay(name,ids,masks[name],cache)
    np.savez(ROOT/"features.npz",ids=ids,js=js,x=x,y=y,aux=aux,**masks)



def model():
    with np.load(ROOT/"features.npz") as f:
        js,x,y = f["js"],f["x"],f["y"]
        mask = f["Clean35"].copy()
    prob,prior = np.full_like(y,np.nan),np.full_like(y,np.nan)
    fits = []
    for i in range(185):
        cut = i*112
        train = mature(js,cut)&np.isfinite(y)
        test = (js>=cut)&(js<cut+112)
        n = int(train.sum())
        pos = int(y[train].sum())
        enabled = n>=500 and min(pos,n-pos)>=20
        fits.append([i,cut,js[train][-1]+8 if n else None,n,pos,enabled,int(test.sum())])
        if enabled and test.any():
            prior[test] = pos/n
            prob[test] = predict(x[train],y[train],x[test])
            mask[js[test]] = prob[test]>=2*prior[test]
    write("fits.csv","block cutoff last_maturity train positives enabled candidates",fits)
    np.savez(ROOT/"prob.npz",prob=prob,prior=prior,H04=mask)
    print("trained blocks",sum(r[5] for r in fits),"model scores",np.isfinite(prob).sum(),flush=True)


def write(name,header,rows):
    with (ROOT/name).open("w",newline="",encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(header.split())
        for row in rows:
            w.writerow([None if isinstance(z,(float,np.floating)) and not np.isfinite(z) else z for z in row])


def complete():
    import hashlib
    model()
    cache = cached()
    with np.load(ROOT/"features.npz") as f:
        ids = f["ids"]
    with np.load(ROOT/"prob.npz") as f:
        mask = f["H04"]
    stamps = checksum(d.ROOT)
    sources = {}
    for i in range(185):
        lo = i*112
        file = d.ROOT/f"{i:03}.json"
        assert digest(file)==stamps[file.name]
        prior = json.loads(file.read_text())
        for j in np.flatnonzero(mask[lo:lo+112]).tolist():
            k = j+lo
            if k in cache or k>=N-16:
                continue
            row = prior[str(k)]
            tick = k*36+1
            sid = ids[k]
            n = row["bars"]
            a = ex.bars(sid,START+tick,n)
            assert hashlib.sha256(a.tobytes()).hexdigest()==row["sha256"]
            one = ex.trade(a,"C")
            assert one["net"]==row["net"]
            long = one
            if one["net"] is None:
                long = ex.trade(a,"C",True)
                while long["net"] is None and n<N*36-tick:
                    n = min(n*4,N*36-tick)
                    a = ex.bars(sid,START+tick,n)
                    long = ex.trade(a,"C",True)
            left = 4032-j*36-1
            if n>left:
                one = ex.trade(a[:left],"C")
            cache[k] = sid,one,long
            sources[k] = hashlib.sha256(a.tobytes()).hexdigest()
        if i%30==0:
            print(i,len(sources),flush=True)
    (ROOT/"extra.json").write_text(json.dumps(sources))
    replay("H04",ids,mask,cache)



def split_net(path,cutoff):
    assert cutoff%8==0
    opening = path[cutoff//8-1] if cutoff else 100.
    return opening-100.,path[-1]-opening


def report():
    with (ROOT/"fits.csv").open(encoding="utf8") as f:
        cutoff = next(int(r["cutoff"]) for r in csv.DictReader(f) if r["enabled"]=="True")
    split = []
    control = json.loads((ROOT/"Clean35.json").read_text())["carry"]["daily"]
    with np.load(ROOT/"features.npz") as f:
        js,y,aux = f["js"],f["y"],f["aux"]
        symbols = f["ids"][js]
        masks = {name:f[name] for name in NAMES[:4]}
    with np.load(ROOT/"prob.npz") as f:
        masks["H04"],prob,prior = f["H04"],f["prob"],f["prior"]
    scored = np.isfinite(prob)&np.isfinite(y)&(js<N-16)
    truth = y[scored]
    stats = dict(scored=len(truth),positives=int(truth.sum()),ap=float(ap(truth,prob[scored])),
                 brier=float(np.mean((truth-prob[scored])**2)),
                 prior_brier=float(np.mean((truth-prior[scored])**2)))
    (ROOT/"classifier.json").write_text(json.dumps(stats,indent=2,allow_nan=False))
    write("signals.csv","j tick symbol score threshold breadth turnover_log median_log relative_log prob prior leader "+" ".join(NAMES),
          ([j,START+36*j,ex.SYMBOLS[ids],*aux[j],prob[r],prior[r],y[r],
            *[int(m[j]) for m in masks.values()]] for r,(j,ids) in enumerate(zip(js,symbols))))
    annual,totals,quality = [],[],[]
    strict,paths = [],[]
    years = np.array([ex.date(START+i*288)[:4] for i in range(2590)])
    for name,mask in masks.items():
        rec = json.loads((ROOT/(name+".json")).read_text())
        strict.append([r["net"] for r in rec["strict"]])
        accepted = mask[js[scored]]
        buys = {o["j"]//6 for o in rec["carry"]["orders"] if o["bought"]>0}
        actual = np.isin(js[scored],list(buys))
        assert np.all(~actual|accepted)
        quality.append([name,len(truth),truth.sum(),accepted.sum(),truth[accepted].sum(),
                        actual.sum(),truth[actual].sum()])
        for mode in ("fixed","carry"):
            q = rec[mode]
            orders = [o for o in q["orders"] if o["bought"]>0]
            net = q["net"]
            path = np.array([100.]+q["daily"])
            dd = None
            if net is not None:
                assert len(path)==2591 and abs(path[-1]-100-net)<1e-7
                dd = 100*np.max(1-path/np.maximum.accumulate(path))
                for year in sorted(set(years)):
                    vals = np.diff(path)[years==year]
                    annual.append([name,mode,year,len(vals),vals.sum(),sum(vals>0)])
                if mode=="carry":
                    if name=="H04":
                        assert q["daily"][:cutoff//8]==control[:cutoff//8]
                    before,after = split_net(q["daily"],cutoff)
                    assert abs(before+after-net)<1e-7
                    split.append([name,ex.date(START+cutoff*36),cutoff//8,before,
                                  2590-cutoff//8,after,after/(2590-cutoff//8)])
                    paths.append(np.diff(path[::14]))
            totals.append([name,mode,len(orders),net,net/2590 if net is not None else None,dd,
                           sum(o["gaps"]>0 for o in orders),orders[-1]["symbol"] if net is None else None])
    write("split.csv","policy first_model_date prior_days prior_net model_days later_net later_daily",split)
    write("quality.csv","policy known leaders accepted hits bought captured",quality)
    write("annual.csv","policy mode year days net positive_days",annual)
    write("summary.csv","policy mode orders net daily dd_pct gaps unresolved",totals)
    arrays = {"strict":np.array(strict,float).T}
    if len(paths)==len(NAMES):
        arrays["carry"] = np.array(paths).T
    tests = []
    for mode,x in arrays.items():
        assert x.shape==(185,5)
        write(mode+".csv","start date "+" ".join(NAMES),
              ([i,ex.date(START+i*4032),*row] for i,row in enumerate(x)))
        common = np.isfinite(x).all(1)
        for n in (4,2,8):
            delta = x[:,1:]-x[:,[0]]
            result = infer(delta,4,n)
            for j,key in enumerate(NAMES[1:]):
                v = delta[common,j]
                tests.append([mode,n,key,result["n"],x[common,0].mean(),x[common,j+1].mean(),
                              v.mean(),sum(v>0),sum(v<0),result["raw"][j],result["adjusted"][j],
                              result["lower"][j]])
    write("tests.csv","mode length policy n base mean delta wins losses raw maxT lower",tests)
    files = sorted(p for p in ROOT.iterdir() if p.suffix in (".json",".csv",".npz"))
    (ROOT/"sha256.txt").write_text("".join(digest(f)+"  "+f.name+"\n" for f in files))
