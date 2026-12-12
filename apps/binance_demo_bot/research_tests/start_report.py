"""Paired episode bootstrap. Preserve missing dates in the resampling grid."""
import csv
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from exp01_starts import OUT, PERIOD, audit


def report():
    episodes = [json.loads((OUT/f"{i:03}.json").read_text()) for i in range(185)]
    assert np.all(np.diff([x["origin"] for x in episodes])==PERIOD)
    keys = sorted(episodes[0]["records"])
    rows = []
    contrasts = []
    labels = []
    for key in keys:
        records = [x["records"][key] for x in episodes]
        for row in records:
            audit(row)
        values = np.array([r["net"] for r in records],float)
        valid = [r for r in records if r["net"] is not None]
        wins = values[values>0]
        rows.append([key,len(valid),185-len(valid),sum(len(x["trades"]) for x in valid),
                     sum(not x["trades"] for x in valid),sum(x["stopped"] for x in valid),
                     len(wins),np.nanmean(values),np.nanmedian(values),np.nanmin(values),np.nanmax(values),
                     max(wins)/wins.sum() if len(wins) else 0])
        cost = key.split("/")[0]
        for ref in ("cash","random","btc"):
            base = np.zeros(185) if ref=="cash" else np.array([x["records"][cost+"/"+ref]["net"] for x in episodes],float)
            labels.append([key,ref])
            contrasts.append(values-base)
    with (OUT/"summary.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow("key complete unknown trades idle stopped wins mean median min max top_win_share".split())
        w.writerows(rows)
    x = np.array(contrasts).T
    rng = np.random.default_rng(27011)
    starts = rng.integers(185,size=(10000,47))
    sample = ((starts[:,:,None]+np.arange(4))%185).reshape(10000,-1)[:,:185]
    weight = np.array([np.bincount(row,minlength=185) for row in sample],float)
    boot = (weight@np.nan_to_num(x))/(weight@np.isfinite(x).astype(float))
    mean = np.nanmean(x,axis=0)
    p = (1+(boot-mean>=mean-1e-14).sum(axis=0))/10001
    rank = np.argsort(p)
    holm = np.empty_like(p)
    holm[rank] = np.minimum(1,np.maximum.accumulate(p[rank]*np.arange(len(p),0,-1)))
    ci = np.percentile(boot,[2.5,97.5],axis=0).T
    with (OUT/"paired.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow("key reference count mean lo hi holm".split())
        for j,label in enumerate(labels):
            w.writerow([*label,int(np.isfinite(x[:,j]).sum()),mean[j],*ci[j],holm[j]])
    print("compared",len(labels),"min Holm",holm.min())
    for row in sorted([r for r in rows if r[0].startswith("22/")],key=lambda r:-r[7]):
        print(row[0],*row[1:7],*[round(float(v),3) for v in row[7:]])
    main = [r for r in rows if r[0].startswith("22/") and r[0].count("/")==1]
    main.sort(key=lambda r:r[7])
    titles = dict(btc="BTC с защитой",random="Случайный выбор",volume="Оборот",growth="Рост",residual="Остаточный рост",fall="Падение",reverse="Остаточное падение")
    fig,ax=plt.subplots(figsize=(10,5),layout="constrained")
    for i,row in enumerate(main):
        j=labels.index([row[0],"cash"])
        ax.plot(ci[j],[i,i],color="#24716a",lw=3)
        ax.scatter(mean[j],i,s=54,color="#17324b",zorder=3)
        ax.scatter(row[8],i,s=42,marker="D",color="#dc7728",zorder=3)
    ax.set_yticks(range(len(main)),[titles[r[0].split("/")[1]] for r in main])
    ax.axvline(0,lw=1,color="black")
    ax.grid(axis="x",alpha=.2)
    ax.set_title("185 дат старта  •  100 USDT на эпизод  •  расходы 22 б.п.")
    ax.set_xlabel("Результат за 14 суток, USDT   |   круг — среднее и 95% интервал, ромб — медиана")
    fig.savefig(OUT/"comparison.png",dpi=150)
