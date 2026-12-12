import csv
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from exp01_early_replay import PRIOR, OUT, audit


def report():
    previous = [json.loads((PRIOR/f"{i:03}.json").read_text()) for i in range(185)]
    weights = np.random.default_rng(27011).integers(185,size=(10000,47))
    draws = ((weights[:,:,None]+np.arange(4))%185).reshape(10000,-1)[:,:185]
    counts = np.array([np.bincount(row,minlength=185) for row in draws],float)
    summaries = []
    differences = []
    labels = []
    series = {}
    for name in ("E1","E2","E3","E4"):
        episodes = [json.loads((OUT/name/f"{i:03}.json").read_text()) for i in range(185)]
        assert [e["origin"] for e in episodes]==[e["origin"] for e in previous]
        for cost in ("22","44"):
            records = [e["records"][cost] for e in episodes]
            for e,r in zip(episodes,records):
                audit(r)
                for sid,entry,end,*_ in r["trades"]:
                    idx = (entry-1-e["origin"]*3)//36
                    assert e["leaders"][idx]==sid and end-entry==288
            x = np.array([r["net"] for r in records],float)
            series[name,cost] = x
            complete = [r for r in records if r["unknown"] is None]
            finite = x[np.isfinite(x)]
            row = [name,cost,sum(e["triggers"] for e in episodes),len(complete),185-len(complete),
                   sum(len(r["trades"]) for r in complete),sum(not r["trades"] for r in complete),
                   sum(r["stopped"] for r in complete),int((x>0).sum()),finite.mean(),np.median(finite),
                   finite.min(),finite.max(),(finite.sum()-finite.max())/(len(finite)-1)]
            summaries.append(row)
            print(row[:9],np.round(row[9:],4))
            for ref in ("cash","random","btc"):
                base = np.zeros(185) if ref=="cash" else np.array([e["records"][cost+"/"+ref]["net"] for e in previous],float)
                labels.append([name,cost,ref])
                differences.append(x-base)
    a = np.array(differences).T
    boot = (counts@np.nan_to_num(a))/(counts@np.isfinite(a).astype(float))
    means = np.nanmean(a,axis=0)
    lo,hi = np.percentile(boot,[2.5,97.5],axis=0)
    p = (1+(boot-means>=means-1e-14).sum(axis=0))/10001
    order = np.argsort(p)
    adj = np.empty_like(p)
    adj[order] = np.minimum(1,np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)))
    with (OUT/"summary.csv").open("w",newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow("signal cost_bps triggers complete unknown trades idle stopped wins mean median worst best without_best".split())
        writer.writerows(summaries)
    with (OUT/"paired.csv").open("w",newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow("signal cost_bps ref pairs mean low high p holm".split())
        for j,label in enumerate(labels):
            writer.writerow(label+[np.isfinite(a[:,j]).sum(),means[j],lo[j],hi[j],p[j],adj[j]])
            if label[1]=="22":
                print(label,np.round([means[j],lo[j],hi[j],adj[j]],4))
    fig,ax=plt.subplots(figsize=(10,4.5),layout="constrained")
    for offset,cost,color in ((.11,"22","#006c70"),(-.11,"44","#ba6227")):
        ids=[j for j,k in enumerate(labels) if k[1:]==[cost,"cash"]]
        y=np.arange(4)+offset
        ax.hlines(y,lo[ids],hi[ids],color=color,lw=2)
        ax.scatter(means[ids],y,color=color,label=cost+" б.п.")
    ax.axvline(0,color="black",lw=.9)
    ax.set_yticks(range(4),["Всплеск оборота","Пробой после сжатия","Активные покупки","Рост связанной пары"])
    ax.invert_yaxis()
    ax.grid(axis="x",alpha=.2)
    ax.legend()
    ax.set_xlabel("Средний итог за 14 суток, USDT · 95% интервалы по полным эпизодам")
    ax.set_title("185 дат старта · 100 USDT на запуск · расходы на цикл")
    fig.savefig(OUT/"comparison.png",dpi=150)
