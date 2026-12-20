"""Read-only public archives for docs/specs/p6-flow.md."""
import asyncio
import io
import json
import sys
import zipfile
from pathlib import Path
from urllib.parse import quote
from xml.etree import ElementTree

import aiohttp
import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_p6_external as x
from fetch_p6_external import DEC, MIN, STEP, cache_files, periods, symbols

OUT = x.a.ROOT/".runtime/p6_flow_20261220"


def url(kind, sym, period):
    if kind != "U":
        return x.source.url(kind, sym, period)
    freq = "daily" if len(period) > 7 else "monthly"
    return (f"https://data.binance.vision/data/futures/um/{freq}/klines/"
            f"{sym}/4h/{sym}-4h-{period}.zip")


def needed():
    mapping = symbols()
    d = x.t.sample()
    old = {k: {p.stem for p in (x.OUT/"sources"/k).glob("*.zip")} for k in "SO"}
    oi = json.loads((x.OUT/"listings.json").read_bytes())
    jobs = set()
    for sid, pair in enumerate(d["symbols"]):
        times = np.unique(d["times"][d["sid"] == sid][d["slots"][d["sid"] == sid]])*STEP
        if not times.size:
            continue
        sym = str(pair)
        perp = mapping.get(sym)
        for kind, ticker in (("S", sym), ("U", perp), ("O", perp)):
            if not ticker:
                continue
            if kind == "U":
                # Trim prelisting dates against the perpetual inventory below.
                gap = (times[:, None]-np.arange(1, 5)*STEP).ravel()
            else:
                stamps = []
                for file in cache_files(kind, ticker):
                    if file.exists():
                        with np.load(file, allow_pickle=False) as z:
                            stamps.append(z["t"])
                known = np.unique(np.concatenate(stamps)) if stamps else np.array([], np.int64)
                if kind == "S":
                    want = (times[:, None]-np.arange(1, 199)*STEP).ravel()
                    gap = np.setdiff1d(want, known)
                else:
                    gap = times[~(np.isin(times-STEP, known) & np.isin(times-10*MIN, known))]-STEP
            if kind == "O":
                dates = periods(gap, "D")
                dates.intersection_update(oi.get(kind+ticker, dates))
            else:
                dates = periods(gap[gap < DEC], "M") | periods(gap[gap >= DEC], "D")
            jobs.update((kind, ticker, date) for date in dates if ticker+"_"+date not in old.get(kind, ()))
    return sorted(jobs)


async def inventory(client, ticker, daily):
    period = "2026-12-01" if daily else "2026-11"
    prefix = url("U", ticker, period).split(".vision/")[1].rsplit("/", 1)[0]+"/"
    endpoint = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision?prefix="+quote(prefix)
    marker = "&marker="+quote(prefix+ticker+"-4h-2026-11-30.zip.CHECKSUM") if daily else ""
    async with client.get(endpoint+marker) as response:
        response.raise_for_status()
        tree = ElementTree.fromstring(await response.read())
    assert tree.findtext("{*}IsTruncated") == "false"
    return sorted(it.text[-len(period)-4:-4] for it in tree.findall("./{*}Contents/{*}Key")
                  if it.text.endswith(".zip"))


def target(kind, sym, period):
    return OUT/kind/x.source.filename(kind, sym, period).name


async def run(jobs):
    timeout = aiohttp.ClientTimeout(total=30)
    async with aiohttp.ClientSession(timeout=timeout) as client:
        index = OUT/"inventory.json"
        available = json.loads(index.read_bytes()) if index.exists() else {}
        todo = list({(s, len(p) == 10) for k, s, p in jobs if k == "U" and s+str(len(p)) not in available})

        async def listing():
            while todo:
                sym, daily = todo.pop()
                for _ in range(3):
                    try:
                        available[sym+str(10 if daily else 7)] = await inventory(client, sym, daily)
                        break
                    except (aiohttp.ClientError, asyncio.TimeoutError, ElementTree.ParseError):
                        await asyncio.sleep(1)

        await asyncio.gather(*(listing() for _ in range(20)))
        index.write_text(json.dumps(available))
        active = [j for j in jobs if j[0] != "U" or j[2] in available.get(j[1]+str(len(j[2])), [j[2]])]
        (OUT/"active.json").write_text(json.dumps(active))
        todo = [j for j in active if not target(*j).exists()]
        np.random.default_rng(20261220).shuffle(todo)
        todo.sort(key=lambda j: j[0])
        print("requested", {k: sum(j[0] == k for j in todo) for k in "SUO"}, flush=True)
        size = len(todo)
        counts = {}
        with (OUT/"requests.tsv").open("a", encoding="utf8") as log:
            async def worker():
                while todo:
                    j = todo.pop()
                    path = target(*j)
                    for retry in range(4):
                        try:
                            async with client.get(url(*j)) as response:
                                status = str(response.status)
                                if response.status == 200:
                                    raw = await response.read()
                                    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                                        assert len(archive.filelist) == 1 and not archive.testzip()
                                    temp = path.with_suffix(".part")
                                    temp.write_bytes(raw)
                                    temp.replace(path)
                                    break
                                if status in ("404", "403", "451"):
                                    break
                                if status == "429":
                                    await asyncio.sleep(20)
                        except (aiohttp.ClientError, asyncio.TimeoutError, zipfile.BadZipFile) as exc:
                            status = type(exc).__name__
                        await asyncio.sleep(1+retry*2)
                    log.write("\t".join((*j, status))+"\n")
                    counts[status] = counts.get(status, 0)+1
                    n = sum(counts.values())
                    if n % 500 == 0 or n == 25:
                        log.flush()
                        print(n, size, counts, flush=True)
                    if n >= 25 and not counts.get("200") and not counts.get("404"):
                        raise RuntimeError(counts)
            await asyncio.gather(*(worker() for _ in range(24)))
        print(counts, flush=True)


if __name__ == "__main__":
    for kind in "SUO":
        (OUT/kind).mkdir(parents=True, exist_ok=True)
    path = OUT/"plan.json"
    if not path.exists():
        path.write_text(json.dumps(needed()))
    if "--plan" not in sys.argv:
        asyncio.run(run(json.loads(path.read_bytes())))
