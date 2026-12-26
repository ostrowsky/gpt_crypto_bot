"""Public daily flow and BTC derivatives; no authenticated APIs."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import json
import csv
import io
import zipfile
from concurrent.futures import ThreadPoolExecutor
from urllib.error import HTTPError
from urllib.request import urlopen
from urllib.parse import quote
import time
import numpy as np
import audit_p6_b_null as b

ROOT = b.ROOT/"daily"
H = b.m.bridge.ROOT
END = int(np.datetime64("2026-12-26","D").astype(int))
DAY = 86400000
BASE = "https://data.binance.vision/data/"


def fetch(url):
    for i in range(5):
        try:
            with urlopen(url,timeout=30) as f:
                return f.read()
        except HTTPError as e:
            if e.code in (404,400):
                return None
            if e.code in (418,429):
                time.sleep(int(e.headers.get("Retry-After","60")))
        except OSError:
            pass
        time.sleep(2**i)
    raise RuntimeError(url)


def archive(key):
    raw = fetch(BASE+quote(key))
    if raw is None:
        return []
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        return [row for row in csv.reader(z.read(z.namelist()[0]).decode("utf8").splitlines())
                if row and row[0][0].isdigit()]


def flow(sym):
    z = np.load(H/(sym+".npy"),mmap_mode="r")
    available = set((z[:,0]//24).astype(int))
    start = min(available)
    values = {}
    while start < END:
        raw = fetch("https://data-api.binance.vision/api/v3/klines?interval=1d&limit=1000&symbol="+quote(sym)
                    +"&startTime="+str(start*DAY)+"&endTime="+str(END*DAY-1))
        if not raw:
            break
        rows = json.loads(raw)
        for r in rows:
            values[int(r[0])//DAY] = [float(r[7]),float(r[10])]
        if len(rows)<1000 or int(rows[-1][0])//DAY < start:
            break
        start = int(rows[-1][0])//DAY+1
    missing = available-set(values)
    if missing:
        import audit_p6_external as e
        for path in e.source.cache_files("S",sym):
            if path.exists():
                with np.load(path) as f:
                    t,q,v = f["t"]//DAY,f["qv"],f["tq"]
                    for day in missing:
                        idx = t==day
                        if idx.sum()==6:
                            values[day]=[q[idx].sum(),v[idx].sum()]
        months = set()
        for day in available-set(values):
            date = str(np.datetime64(int(day),"D"))
            months.add(date if date>="2026-12" else date[:7])
        for date in sorted(months):
            freq = "monthly" if len(date)==7 else "daily"
            for r in archive(f"spot/{freq}/klines/{sym}/1d/{sym}-1d-{date}.zip"):
                stamp = int(r[0])
                values[stamp//(DAY*1000 if stamp>=10**15 else DAY)] = [float(r[7]),float(r[10])]
    return [[int(k),*values[k]] for k in sorted(available & set(values))]


def download(job):
    kind,label = job
    path = ROOT/kind/(label+".json")
    if path.exists():
        return
    try:
        if kind=="spot":
            data = flow(label)
        elif kind=="oi":
            rows = archive(f"futures/um/daily/metrics/BTCUSDT/BTCUSDT-metrics-{label}.zip")
            data = [[r[0],float(r[2])] for r in rows if r[2] and r[0].startswith(label)]
        elif kind=="liq":
            rows = archive(f"futures/cm/daily/liquidationSnapshot/BTCUSD_PERP/BTCUSD_PERP-liquidationSnapshot-{label}.zip")
            data = [[r[1],float(r[9])] for r in rows if r[9] and int(r[0])//DAY==int(np.datetime64(label,"D").astype(int))]
        else:
            start = int(np.datetime64(label+"-01","D").astype(int))*DAY
            raw = fetch("https://fapi.binance.com/fapi/v1/fundingRate?symbol=BTCUSDT&limit=1000&startTime="+str(start))
            data = [[int(r["fundingTime"]),float(r["fundingRate"])] for r in json.loads(raw or "[]")]
            if not data:
                data = [[int(r[0]),float(r[2])] for r in archive(f"futures/um/monthly/fundingRate/BTCUSDT/BTCUSDT-fundingRate-{label}.zip")]
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(data,default=float))
        temp.replace(path)
    except Exception as exc:
        print("ERROR",kind,label,repr(exc),flush=True)


def collect():
    jobs = []
    for k in ("spot","oi","liq","fund"):
        (ROOT/k).mkdir(parents=True,exist_ok=True)
    for k,date in [("oi","2020-09-01"),("liq","2023-06-25")]:
        jobs.extend((k,str(np.datetime64(j,"D"))) for j in range(int(np.datetime64(date,"D").astype(int)),END))
    jobs.extend(("fund",str(month)) for month in np.arange("2019-09","2027-01",dtype="datetime64[M]"))
    jobs.extend(("spot",s) for s in b.m.bridge.a.sample()["symbols"])
    with ThreadPoolExecutor(10) as pool:
        list(pool.map(download,jobs))


if __name__=="__main__":
    collect()
