"""Public market data only. See docs/specs/p6-external.md."""
import asyncio
import io
import json
from pathlib import Path
import re
import sys
import zipfile
import xml.etree.ElementTree as ET
from urllib.parse import quote

import aiohttp
import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_p6_tiers as prev
from audit_p6_tiers import a, st, t

OUT = a.ROOT/".runtime/p6_external_20261220"
PUBLIC = a.ROOT/".runtime/public_traders_20261220"
ROOT = st.w.ROOT
STEP = 14400000
MIN = 60000
DAY = 86400000
DEC = 1796083200000


def symbols():
    direct = set(json.loads((PUBLIC/"derivatives_symbols.json").read_bytes()))
    aliases = json.loads((ROOT/"p6/perps.json").read_bytes())
    return {**{k: k for k in direct}, **{k: v for k, v in aliases.items() if v in direct}}


def base():
    d, h, _, _ = st.load_data()
    delayed = prev.choose("D", d, h, None)
    return d, {"raw": np.zeros(len(h), int), "D": delayed}


def cache_files(kind, sym):
    if kind == "S":
        return [ROOT/"p6/taker"/(sym+".npz")]
    if kind == "F":
        return [ROOT/"funding"/(sym+"_funding.npz"), ROOT/"p6/funding"/(sym+".npz")]
    return [ROOT/"metrics_um"/(sym+".npz"), ROOT/"p6/metrics_um"/(sym+".npz")]


def filename(kind, sym, period):
    assert re.fullmatch(r"\w+", sym) and re.fullmatch(r"[0-9-]+", period)
    return OUT/"sources"/kind/(sym+"_"+period+(".json" if kind == "R" else ".zip"))


def url(kind, sym, period):
    host = "https://data.binance.vision/data/"
    if kind == "R":
        return ("https://fapi.binance.com/fapi/v1/fundingRate?symbol="+sym+
                "&startTime="+str(DEC)+"&endTime="+str(DEC+16*DAY)+"&limit=500")
    if kind == "S":
        freq = "monthly" if len(period) == 7 else "daily"
        return host+f"spot/{freq}/klines/{sym}/4h/{sym}-4h-{period}.zip"
    if kind == "O":
        return host+f"futures/um/daily/metrics/{sym}/{sym}-metrics-{period}.zip"
    return host+f"futures/um/monthly/fundingRate/{sym}/{sym}-fundingRate-{period}.zip"


def periods(times, unit):
    return set(times.astype("datetime64[ms]").astype("datetime64["+unit+"]").astype(str).tolist())


def plan():
    d, plans = base()
    mapping = symbols()
    jobs = set()
    for i, symbol in enumerate(d["symbols"]):
        sym = str(symbol)
        ids = np.flatnonzero(d["sid"] == i)
        if not len(ids):
            continue
        delay = plans["D"][ids]
        times = np.unique(np.r_[d["times"][ids, 0], d["times"][ids, delay.clip(0)]])*STEP
        fut = mapping.get(sym)
        for kind, name in (("S", sym), ("O", fut), ("F", fut)):
            if name is None:
                continue
            values = []
            for path in cache_files(kind, name):
                if path.exists():
                    with np.load(path, allow_pickle=False) as z:
                        values.append(z["t"].astype(np.int64))
            known = np.unique(np.concatenate(values)) if values else np.array([], dtype=np.int64)
            if kind == "S":
                wanted = np.unique((times[:, None]-STEP*np.arange(1, 5)).ravel())
                gap = np.setdiff1d(wanted, known)
                files = periods(gap[gap < DEC], "M") | periods(gap[gap >= DEC], "D")
            elif kind == "O":
                gap = times[~(np.isin(times-STEP, known) & np.isin(times-10*MIN, known))]
                files = periods(gap-STEP, "D")
            else:
                index = np.searchsorted(known, times)-1
                missing = (index < 0)
                if len(known):
                    missing |= times-known[index] > 8*3600000
                bounds = times[missing]
                files = periods(np.r_[bounds-1, bounds-12*3600000], "M")
                if "2026-12" in files:
                    files.remove("2026-12")
                    jobs.add(("R", name, "2026-12"))
            for period in files:
                jobs.add((kind, name, period))
    return sorted(jobs)


async def listed(client, kind, sym):
    prefix = url(kind, sym, "2025-01-01").split(".vision/")[1].rsplit("/", 1)[0]+"/"
    endpoint = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision?prefix="+quote(prefix)
    marker, periods_found = "", set()
    for _ in range(9):
        async with client.get(endpoint+marker) as res:
            res.raise_for_status()
            xml = ET.fromstring(await res.read())
        keys = [x.text for x in xml.findall("./{*}Contents/{*}Key")]
        for key in keys:
            if key.endswith(".zip"):
                periods_found.add(key[-14:-4] if kind == "O" else key[-11:-4])
        if xml.findtext("{*}IsTruncated") == "false":
            return periods_found
        marker = "&marker="+quote(keys[-1])
    raise ValueError("unbounded listing")


async def filter_jobs(jobs, workers):
    path = OUT/"listings.json"
    if path.exists():
        listings = json.loads(path.read_bytes())
    else:
        listings = {}
        queue = list(set((k, s) for k, s, _ in jobs if k in "OF"))
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=25)) as client:
            async def worker():
                while queue:
                    k, s = queue.pop()
                    try:
                        listings[k+s] = sorted(await listed(client, k, s))
                    except Exception as exc:
                        if len(queue) % 50 == 0:
                            print(type(exc).__name__, str(exc)[:90])
                    if len(queue) % 150 == 0:
                        print("listing", len(queue), len(listings), flush=True)
            await asyncio.gather(*(worker() for _ in range(workers)))
        path.write_text(json.dumps(listings))
    return [(k, s, p) for k, s, p in jobs if k+s not in listings or p in listings[k+s]]


async def download(jobs, workers=24):
    jobs = await filter_jobs(jobs, workers)
    log = OUT/"requests.tsv"
    missing = set()
    if log.exists():
        missing = {tuple(line.split()[:3]) for line in log.read_text().splitlines() if line.endswith("\t404")}
    existing = {f for k in "SOFR" for f in (OUT/"sources"/k).iterdir()}
    tasks = [q for q in jobs if q not in missing and filename(*q) not in existing]
    np.random.default_rng(20261220).shuffle(tasks)
    tasks.sort(key=lambda q: "OFSR".index(q[0]))
    print("remaining", len(tasks), flush=True)
    counts = {}
    total = len(tasks)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=25)) as client:
        with log.open("a", encoding="utf8") as journal:
            async def worker():
                while tasks:
                    key = tasks.pop()
                    path = filename(*key)
                    for retry in range(3):
                        try:
                            async with client.get(url(*key)) as res:
                                code = res.status
                                if code == 200:
                                    raw = await res.read()
                                    if key[0] == "R":
                                        assert isinstance(json.loads(raw), list)
                                    else:
                                        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                                            assert len(archive.filelist) == 1 and not archive.testzip()
                                    tmp = path.with_suffix(".part")
                                    tmp.write_bytes(raw)
                                    tmp.replace(path)
                                    break
                                if code in (403, 404, 400, 451):
                                    break
                                if code == 429:
                                    await asyncio.sleep(15)
                        except Exception as exc:
                            code = type(exc).__name__
                        await asyncio.sleep(1+retry*2)
                    journal.write("\t".join((*key, str(code)))+"\n")
                    counts[str(code)] = counts.get(str(code), 0)+1
                    n = sum(counts.values())
                    if n % 500 == 0 or n == 25:
                        journal.flush()
                        print(n, total, counts, flush=True)
                    if n >= 25 and counts.get("200", 0)+counts.get("404", 0) == 0:
                        raise RuntimeError(counts)
                    if key[0] == "R":
                        await asyncio.sleep(1.9)
            await asyncio.gather(*(worker() for _ in range(workers)))
    print(counts, flush=True)


if __name__ == "__main__":
    for typ in "SOFR":
        (OUT/"sources"/typ).mkdir(exist_ok=True, parents=True)
    path = OUT/"plan.json"
    if not path.exists():
        path.write_text(json.dumps(plan()))
    jobs = json.loads(path.read_bytes())
    print({k: sum(x[0] == k for x in jobs) for k in "SOFR"}, flush=True)
    if "--plan" not in sys.argv:
        asyncio.run(download([tuple(q) for q in jobs]))
