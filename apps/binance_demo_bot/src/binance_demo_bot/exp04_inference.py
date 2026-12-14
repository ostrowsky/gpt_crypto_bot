"""Pre-registered EXP-04 summaries, blocked inference and exploratory contrasts."""
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
import exp04_deciles as d
from exp04_deciles import a,g
from exp04_endings import save


def daily_blocks(x):
    data = x.reshape(-1,96,3).mean(1)
    data[~np.isfinite(data).all(1)] = np.nan
    blocks = data[:len(data)//14*14].reshape(-1,14,3).mean(1)
    return data, blocks[np.isfinite(blocks).all(1)]


def holm(p):
    order = np.argsort(p)
    values = np.minimum(1,np.maximum.accumulate(np.array(p)[order]*np.arange(len(p),0,-1)))
    return values[np.argsort(order)]


def decide(n,p,mean,upper):
    if n<30:
        return "INCONCLUSIVE"
    if p<=.05 and min(mean)>0:
        return "RESEARCH_ONLY"
    return "CLOSED" if min(upper)<0 else "INCONCLUSIVE"


def avg(x):
    return float(np.nanmean(x)) if np.isfinite(x).any() else None


def rows(x,mode):
    tag, cost = {"zero":("",0),"stress44":("",44),"base":("",22),
                 "cal":("cal",0)}.get(mode,(mode,22))
    covered = x["p"]>=.8
    triple = np.stack([x[tag+"adv"], x[tag+"top"]-cost-10, x[tag+"vs"]],axis=1)
    triple[~covered | ~np.isfinite(triple).all(1)] = np.nan
    return triple


def inference(x):
    day, b = daily_blocks(x)
    n = len(b)
    s = dict(blocks=n, days=int(np.isfinite(day[:,0]).sum()),included_days=14*n,
             origins=int(np.isfinite(x[:,0]).sum()),p=1.,mean=None,upper=None)
    if not n:
        return s
    means = b.mean(0)
    s["mean"] = means.tolist()
    if n<30:
        return s
    rng = np.random.default_rng(27011)
    draws = np.concatenate([b[rng.integers(n,size=(min(500,19999-i),n))].mean(1)
                            for i in range(0,19999,500)])
    se2 = draws.var(0,ddof=1)
    raw = day[:len(day)//14*14].reshape(-1,14,3)
    var = raw[np.isfinite(raw).all((1,2))].reshape(-1,3).var(0,ddof=1)
    s.update(ci=np.quantile(draws,[.025,.975],axis=0).tolist(),
             upper=np.quantile(draws,1-.05/12,axis=0).tolist(),
             effective=[min(n*14,float(v/w)) if v>0 and w>0 else None for v,w in zip(var,se2)],
             p=float(((1+np.sum(draws-means>=means,axis=0))/20000).max()))
    return s


def counts(x):
    enough = x["p"]>=.8
    ok = np.isfinite(x["n"])
    triple = rows(x,"base")
    complete = np.isfinite(triple[:,0])
    return dict(grid=len(ok),eligible=int(ok.sum()), matched=int(enough.sum()),
                matched_fraction=avg(x["p"]), max_control_weight=avg(x["max_weight"]),
                hhi=avg(x["hhi"]),missing_top=int((enough & ~np.isfinite(x["d1"])).sum()),
                missing_control=int((enough & (x["missing_ctrl"]==1)).sum()),
                missing_btc=int((enough & ~np.isfinite(x["btc"])).sum()),
                complete=int(complete.sum()), single=int((x["k"]==1).sum()))


def overlap(x,mask):
    use = mask & np.isfinite(x["overlap"])
    k,n = x["k"][use],x["n"][use]
    return dict(times=len(k),mass=float(x["overlap"][use]@k),total=float(k.sum()),
                observed=float(x["overlap"][use]@k/k.sum()) if len(k) else None,
                expected=float((k*k/n).sum()/k.sum()) if len(k) else None,
                first=avg(x["head_risk"][use]))


def vectors(x):
    y = x["first"]-x["rest"]
    result = {}
    for k in ("vol","n","spread","score_gap"):
        ok = np.isfinite(y+x[k])
        result[k+"_count"] = int(ok.sum())
        result[k+"_rho"] = (float(spearmanr(x[k][ok],y[ok]).statistic)
                             if ok.any() and np.ptp(x[k][ok]) and np.ptp(y[ok]) else None)
    return result


def run():
    charge = g.budget()
    out = d.DEST
    tag = a.get(out/"complete.json")["tag"]
    a.require(tag==g.signature(a.get(out/"inputs.json")),"incomplete")
    pooled,coverage,past,curves,sensitivity,risks = [],[],[],[],[],[]
    decisions, all_masks, lengths = {},{},[]
    chunks = []
    for i in range(1,30):
        path = out/f"{i:02}.npz"
        a.require(a.ready(path,tag), "checkpoint")
        chunks.append(np.load(path))
        lengths.append(chunks[-1]["n"].shape[1])
    for sc, scenario in enumerate(d.SCENARIOS):
        # One scenario at a time. Decompress each metric only once per scenario.
        arrays = {k:np.concatenate([c[k][sc] for c in chunks]) for k in chunks[0].files}
        shared = np.isfinite(arrays["adv"][:,3:]).all(1)
        for j,name in enumerate(a.METHODS):
            key = dict(scenario=scenario,method=name)
            x = {k:arr[:,j] for k,arr in arrays.items()}
            common = np.isfinite(x["adv"]) & shared
            pooled.append(dict(**key,**counts(x),**vectors(x),shared=int(common.sum()),
                               shared_adv=avg(x["adv"][common]),shared_top=avg(x["top"][common]),
                               first=avg(x["first"]),next9=avg(x["next9"]),rest=avg(x["rest"])))
            start = 0
            for fold,n in enumerate(lengths,1):
                sub = {k:v[start:start+n] for k,v in x.items()}
                start += n
                coverage.append(dict(**key,fold=fold,**counts(sub)))
                for label,mask in (("all",sub["n"]>0),("matched",sub["p"]>=.8)):
                    risks.append(dict(**key,fold=fold,selection=label,**overlap(sub,mask)))
            for label,mask in (("all",x["n"]>0),("matched",x["p"]>=.8)):
                risks.append(dict(**key,fold=0,selection=label,**overlap(x,mask)))
            for b in range(1,11):
                z = x[f"d{b}"]
                curves.append(dict(**key,decile=b,observed=np.isfinite(z).sum(),gross=avg(z),
                                   net22=avg(z-22)))
            for h in ("15m","1","4","24"):
                for suffix in ("","_rest"):
                    vals = x["past"+h+suffix]
                    vals = vals[np.isfinite(vals)]
                    q = np.quantile(vals,[.1,.5,.9])
                    past.append(dict(**key,horizon=h,group="2-10" if suffix else "first",n=len(vals),
                                     mean=vals.mean(),q10=q[0],median=q[1],q90=q[2],
                                     falling=int((vals<0).sum()),share=(vals<0).mean(),
                                     individual=avg(x["fall"+h]) if suffix else (vals<0).mean()))
            for variant in (("base","zero","stress44","cal","last","stress","hybrid") if sc==0 else ("base",)):
                triple = rows(x,variant)
                days,blocks = daily_blocks(triple)
                sensitivity.append(dict(**key,mode=variant,n=int(np.isfinite(triple[:,0]).sum()),
                                        days=int(np.isfinite(days[:,0]).sum()),blocks=len(blocks),
                                        vs_control=avg(triple[:,0]),net=avg(triple[:,1]+10),
                                        vs_btc=avg(triple[:,2])))
                if sc==0 and j>=3 and variant=="base":
                    decisions[name] = inference(triple)
                    all_masks[name] = triple
        del arrays,x
        charge()
    for c in chunks:
        c.close()
    for info,q in zip(decisions.values(),holm([v["p"] for v in decisions.values()])):
        info["adjusted"] = float(q)
        info["decision"] = decide(info["blocks"],q,info["mean"],info["upper"])
    for key,data in (("summary",pooled),("coverage",coverage),("past",past),("deciles",curves),
                     ("sensitivity",sensitivity),("overlap",risks)):
        save(out/(key+".csv"),data)
    a.checkpoint(out/"daily-input.npz",tag,**all_masks)
    a.write(out/"inference.json",dict(results=decisions,seconds=charge(),source=a.sha(Path(__file__))))
