import sqlite3,sys,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
d=Path(__file__).resolve().parents[1]/".runtime"/"exp01-economic"
db=sqlite3.connect((d/"common-h02.sqlite").as_uri()+"?mode=ro",uri=True)
n,entries=db.execute("select count(*),sum(n) from pairs").fetchone()
print(n,entries,flush=True)
if n!=797:sys.exit(2)
by_pair=sum(np.frombuffer(x[0]).reshape(2,9) for x in db.execute("select sums from pairs"))
days=list(db.execute("select day,n,sums from days order by day"))
a=np.array([np.frombuffer(x[2]).reshape(2,9) for x in days])
assert np.allclose(a.sum(axis=0),by_pair) and sum(x[1] for x in days)==entries
dates=np.array([x[0] for x in days]).astype('datetime64[D]')
counts=np.array([x[1] for x in days])
mask=(dates>=np.datetime64("2019-11-01")) & (dates<np.datetime64("2026-12-09"))
report=dict(n=entries,pairs=n,pairs_with_support=db.execute("select count(*) from pairs where n>0").fetchone()[0],all_bps=(by_pair/entries).tolist(),test_bps=(a[mask].sum(axis=0)/counts[mask].sum()).tolist())
print(report)
(d/"h02-matched.json").write_text(json.dumps(report,indent=2))
r=json.loads((d/"btc-replay.json").read_text())
h=[5,15,30,60,120,240,480,1440,2880]
fig,ax=plt.subplots(2,1,figsize=(11,7),layout='constrained')
for delay,color,label in [(0,'#006b75','Первая доступная свеча'),(1,'#db7034','Задержка ещё 5 минут')]:
    ax[0].plot(range(9),by_pair[delay]/entries-22,'o-',color=color,label=label)
    ax[1].plot(range(9),[r[f'{delay}/22/{k}']['equity']-100 for k in h],'o-',color=color,label=label)
for axis in ax:
    axis.axhline(0,color='black',lw=.8)
    axis.set_xticks(range(9),['5 м','15 м','30 м','1 ч','2 ч','4 ч','8 ч','24 ч','48 ч'])
    axis.grid(alpha=.18)
    axis.legend()
ax[0].set_title(f'Рынок · {entries:,} общих входов · после 22 б.п. расходов')
ax[0].set_ylabel('Среднее, б.п.')
ax[1].set_title('BTCUSDT · симуляция с остановкой новых входов при просадке 1 USDT')
ax[1].set_ylabel('Результат, USDT')
fig.savefig(d/'h02-chart.png',dpi=130)
