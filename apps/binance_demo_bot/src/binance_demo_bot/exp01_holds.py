"""EXP-01-EH. Offline replay from frozen selections."""
import json
import numpy as np
from exp01_early_replay import PRIOR, OUT, PERIOD, audit, simulate
from exp01_next_replay import load, bar

H = (5,15,30,60,120,240,480,1440)
DEST = OUT/"holds"
NAMES = ("E1","E2","E3","E4","random")


def verify(h, result, frozen):
    if h == 1440 and result != frozen:
        raise ValueError("24h replay mismatch")


def paths(a):
    out = np.full((len(H),10),np.nan)
    n = next(iter(np.flatnonzero(~np.isfinite(a).all(axis=1))),len(a))
    if not n:
        return out
    op, hi, lo, _ = a[:n].T
    upper = op[0]*np.array([1.005,1.01,1.02,1.03])
    lower = op[0]*.995
    stop = next(iter(np.flatnonzero(lo<=lower)),n)
    hits = np.vstack((hi[:,None]>=upper,np.ones(4))).argmax(axis=0)
    first = np.r_[op,np.nan][hits]
    tied = (hits==stop)
    sure = (hits<stop) | (tied & (first>=upper))
    possible = (hits<stop) | (tied & (first>lower))
    for j,h in enumerate(H):
        k = h//5
        if k<=n:
            peak = hi[:k].argmax()
            out[j,:2] = (hi[peak]/op[0]-1)*100,(peak+1)*5
            out[j,2:6] = sure & (hits<k)
            out[j,6:] = possible & (hits<k)
    return out


def run(worker=0,total=1):
    DEST.mkdir(exist_ok=True)
    groups = load()
    random = np.concatenate([g[1][:,4] for g in groups])
    for i in range(worker,185,total):
        filename = f"{i:03}.json"
        prior = json.loads((PRIOR/filename).read_text())
        origin = prior["origin"]
        assert origin == groups[0][0]+i*PERIOD
        quotes, records, signals = {}, {}, {}

        def quote(sid,t):
            return quotes.get((sid,t))

        for name in NAMES:
            selected = np.full(PERIOD,-1,dtype=int)
            if name=="random":
                selected[:1248:12] = random[i*PERIOD:i*PERIOD+1248:12]
                frozen = {str(c):prior["records"][f"{c}/random"] for c in (22,44)}
            else:
                e = json.loads((OUT/name/filename).read_text())
                assert origin==e["origin"]
                selected[:1248:12] = e["leaders"]
                frozen = e["records"]
            sample = []
            for j in range(0,1248,12):
                sid = int(selected[j])
                if sid<0:
                    continue
                entry = (origin+j)*3+1
                a = np.full((288,4),np.nan)
                for offset in range(288):
                    t = entry+offset
                    row = bar(sid,t)
                    if row is not None:
                        quotes[sid,t] = float(row[0]),float(row[3])
                        a[offset] = row
                sample.append(paths(a))
            signals[name] = np.array(sample).reshape(-1,len(H),10)
            for cost in (22,44):
                for h in H:
                    r = simulate(selected,origin,h,cost,quote)
                    audit(r)
                    verify(h,r,frozen[str(cost)])
                    records[f"{name}/{cost}/{h}"] = r
        np.savez_compressed(DEST/f"{i:03}.npz",**signals)
        tmp = DEST/f"{i:03}.tmp"
        tmp.write_text(json.dumps(dict(origin=origin,records=records),allow_nan=False))
        tmp.replace(DEST/filename)
        if i%10==worker:
            print(i,flush=True)


def report():
    import csv
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def save(name, header, rows):
        with (DEST/name).open("w",newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(header.split())
            writer.writerows(rows)

    episodes, prior = [], []
    samples = {name:[] for name in NAMES}
    for i in range(185):
        path = f"{i:03}.json"
        base = json.loads((PRIOR/path).read_text())
        ep = json.loads((DEST/path).read_text())
        assert ep["origin"]==base["origin"] and len(ep["records"])==80
        episodes.append(ep["records"])
        prior.append(base["records"])
        with np.load(DEST/f"{i:03}.npz") as pack:
            for name in NAMES:
                samples[name].append(pack[name])
    summary, barriers, labels, diffs = [], [], [], []
    series = {}
    for name in NAMES:
        sample = np.concatenate(samples[name])
        for j,h in enumerate(H):
            a = sample[:,j]
            valid = a[np.isfinite(a[:,0])]
            for k,target in enumerate((.5,1,2,3)):
                low, high = valid[:,[2+k,6+k]].sum(axis=0).astype(int)
                barriers.append([name,h,len(a),len(valid),len(a)-len(valid),
                                 *np.median(valid[:,:2],axis=0),target,low,high,
                                 low/len(valid),high/len(valid)])
            for c in (22,44):
                records = [e[f"{name}/{c}/{h}"] for e in episodes]
                known = [r for r in records if r["net"] is not None]
                x = np.array([r["net"] for r in records],float)
                series[name,c,h] = x
                v = x[np.isfinite(x)]
                summary.append([name,h,c,len(v),185-len(v),sum(r["missing"] for r in records),
                                sum(len(r["trades"]) for r in known),sum(not r["trades"] for r in known),
                                sum(r["stopped"] for r in known),sum(v>0),v.mean(),np.median(v),
                                v.min(),v.max(),(v.sum()-v.max())/(len(v)-1)])
    save("summary.csv","signal minutes bps complete unknown missing_entries trades idle stopped wins mean median worst best without_best",summary)
    save("paths.csv","signal minutes triggers valid missing median_peak_pct median_peak_minutes target_pct sure possible lower upper",barriers)
    for name in NAMES[:-1]:
        for c in (22,44):
            for h in H:
                refs = dict(cash=np.zeros(185),random=series["random",c,h],
                            btc15=np.array([r[f"{c}/btc"]["net"] for r in prior],float))
                if h!=1440:
                    refs["day"] = series[name,c,1440]
                for key,base in refs.items():
                    labels.append([name,c,h,key])
                    diffs.append(series[name,c,h]-base)
    assert len(diffs)==248
    starts = np.random.default_rng(27011).integers(185,size=(10000,47))
    draws = ((starts[:,:,None]+np.arange(4))%185).reshape(10000,-1)[:,:185]
    counts = np.array([np.bincount(row,minlength=185) for row in draws],float)
    a = np.array(diffs).T
    boot = (counts@np.nan_to_num(a))/(counts@np.isfinite(a).astype(float))
    means = np.nanmean(a,axis=0)
    lo,hi = np.percentile(boot,[2.5,97.5],axis=0)
    p = (1+(boot-means>=means-1e-14).sum(axis=0))/10001
    order = np.argsort(p)
    adj = np.empty_like(p)
    adj[order] = np.minimum(1,np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)))
    save("paired.csv","signal bps minutes ref pairs delta lo hi p holm",
         [label+[np.isfinite(a[:,i]).sum(),means[i],lo[i],hi[i],p[i],adj[i]]
          for i,label in enumerate(labels)])
    fig,axes = plt.subplots(2,1,figsize=(11,6),layout="constrained")
    bound = max(abs(np.nanmean(x)) for x in series.values())
    for ax,c in zip(axes,(22,44)):
        z = np.array([[np.nanmean(series[name,c,h]) for h in H] for name in NAMES])
        ax.imshow(z,cmap="RdBu",vmin=-bound,vmax=bound,aspect="auto")
        ax.set_xticks(range(len(H)),H)
        ax.set_yticks(range(5),NAMES)
        ax.set_title(f"Simulation · {c} bp round trip · holding minutes")
        for (i,j),value in np.ndenumerate(z):
            ax.text(j,i,f"{value:+.3f}",ha="center",va="center",
                    color="white" if abs(value)>.55*bound else "black")
    fig.suptitle("Mean net USDT per complete 14-day episode | 100 USDT initial | 185 starts")
    fig.savefig(DEST/"comparison.png",dpi=150)
    plt.close(fig)
