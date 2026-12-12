from pathlib import Path
import csv, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
d=Path(__file__).resolve().parents[1]/".runtime"/"exp01-economic"
rows=list(csv.DictReader((d/"h02-separate-episodes.csv").open()))
hs=["5","15","30","60","120","240","480","1440","2880"]
names=["5 мин","15 мин","30 мин","1 ч","2 ч","4 ч","8 ч","24 ч","48 ч"]
fig,(ax,bx)=plt.subplots(2,1,figsize=(13,8),layout="constrained",height_ratios=[2,1])
for cost,color,offset in [("22","#126665",-.18),("44","#d58238",.18)]:
    values=np.array([[float(r["net"]) for r in rows if r["cost"]==cost and r["horizon"]==h and r["full"]=="True" and r["unknown"]=="False"] for h in hs])
    print(cost,values.shape,values.mean(axis=1).round(4))
    if cost=="22":
        img=ax.imshow(values,cmap="RdBu",vmin=-2,vmax=2,aspect="auto")
        ax.set_yticks(range(9),names)
        dates=[r["start"][:7] for r in rows if r["cost"]==cost and r["horizon"]=="5" and r["full"]=="True"]
        ax.set_xticks(range(28),dates,rotation=45,ha="right",fontsize=8)
        fig.colorbar(img,ax=ax,extend="both",label="USDT за эпизод")
        ax.set_title("BTCUSDT  •  28 отдельных запусков по 100 USDT  •  расходы 22 б.п. на цикл")
    bx.bar(np.arange(9)+offset,values.mean(axis=1),width=.36,color=color,label=cost+" б.п.")
bx.set_xticks(range(9),names)
bx.axhline(0,color="black",lw=.8)
bx.set_ylabel("Средний результат, USDT")
bx.set_title("Сравнение расходов при одинаковых датах старта")
bx.legend()
fig.savefig(d/"h02-episodes.png",dpi=135)
