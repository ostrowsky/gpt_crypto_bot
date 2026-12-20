"""Cache public inputs for the frozen P6 market audit. No API keys."""
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone
import io
import json
from pathlib import Path
import time
from urllib.error import HTTPError
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / ".runtime/p6_market_20261220"
LOCAL = ROOT.parent / "claude_crypto_bot/trader/runtime/bookdepth"
START = date(2023, 1, 1)
END = date(2026, 12, 16)
HOUR = 3600000
ASSETS = ("btc", "eth")
IN, EX = "FlowInExNtv", "FlowOutExNtv"


def get(url):
    for attempt in range(4):
        try:
            with urlopen(url, timeout=30) as response:
                return response.read()
        except OSError as exc:
            if isinstance(exc, HTTPError) and exc.code == 404:
                return None
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def utc_ms(value):
    stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return int(stamp.replace(tzinfo=stamp.tzinfo or timezone.utc).timestamp()*1000)


def parse(text, day):
    start = utc_ms(day)
    pairs = {}
    last = set()
    for line in text.splitlines()[1:]:
        stamp, level, _, amount = line.split(",")[:4]
        if abs(float(level)) != 1:
            continue
        t = utc_ms(stamp)-start
        if not 0 <= t < 24*HOUR:
            raise ValueError(stamp)
        if t % HOUR >= HOUR-300000:
            last.add(t//HOUR)
        pairs.setdefault(t, {})[float(level)] = float(amount)
    values = [[] for _ in range(24)]
    for t, row in pairs.items():
        if len(row) == 2 and row[1]+row[-1] > 0:
            values[t//HOUR].append((row[-1]-row[1])/(row[-1]+row[1]))
    return {start+(h+1)*HOUR: float(np.mean(values[h])) for h in last if values[h]}


def fetch(task):
    symbol, day = task
    path = OUT / f"{symbol}-{day}.json"
    if not path.exists():
        url = ("https://data.binance.vision/data/futures/um/daily/bookDepth/"
               f"{symbol}/{symbol}-bookDepth-{day}.zip")
        data = get(url)
        if data is None:
            return {}
        with ZipFile(io.BytesIO(data)) as archive:
            result = parse(archive.read(archive.namelist()[0]).decode("utf8"), day)
        path.write_text(json.dumps(result, allow_nan=False))
    return {int(k): v for k, v in json.loads(path.read_bytes()).items()}


def prepare(asset):
    path = OUT / f"{asset}-flows.json"
    if not path.exists():
        url = ("https://community-api.coinmetrics.io/v4/timeseries/asset-metrics?"
               f"assets={asset}&metrics={IN},{EX}&start_time=2017-01-01&end_time={END}"
               "&page_size=10000&paging_from=start")
        raw = get(url)
        reply = json.loads(raw)
        assert not reply.get("next_page_url") and reply["data"]
        assert all(r["asset"] == asset for r in reply["data"])
        path.write_bytes(raw)
    sym = asset.upper()+"USDT"
    cache = LOCAL / (sym+".npz")
    book = {}
    if cache.exists():
        with np.load(cache, allow_pickle=False) as z:
            assert np.all(np.diff(z["t"]) > 0) and not (z["t"] % HOUR).any()
            book.update({int(k): float(v) for k, v in zip(z["t"], z["imb1_mean"]) if np.isfinite(v)})
    days = []
    for i in range(START.toordinal(), END.toordinal()+1):
        day = date.fromordinal(i).isoformat()
        start = utc_ms(day)
        if any(start+j*HOUR not in book for j in range(1, 25)):
            days.append((sym, day))
    print(asset, len(days), "daily archives requested", flush=True)
    with ThreadPoolExecutor(6) as pool:
        for row in pool.map(fetch, days):
            book.update(row)
    hours = np.arange(utc_ms(str(START))+HOUR, utc_ms(str(END))+21*HOUR, HOUR)
    series = np.array([book.get(h, np.nan) for h in hours])
    assert np.all(np.abs(series[np.isfinite(series)]) <= 1)
    np.savez(OUT / f"{asset}-depth.npz", t=hours, imbalance=series)
    print(asset, len(hours), "hours, missing", np.isnan(series).sum(), flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    for name in ASSETS:
        prepare(name)
