"""Bounded-memory archive replay. No authenticated endpoints."""
import io
import json
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen
from urllib.error import HTTPError
from xml.etree import ElementTree
import numpy as np
import pandas as pd

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_btc_watch as btc
from audit_p6_timing import sample

ROOT = Path(__file__).resolve().parents[1]/".runtime/impulse659"
BASE = "https://data.binance.vision/"


def fetch(url):
    for i in range(4):
        try:
            with urlopen(url, timeout=40) as response:
                return response.read()
        except HTTPError as exc:
            if exc.code == 404:
                return None
            time.sleep(2**i)
        except OSError:
            time.sleep(2**i)
    raise RuntimeError("network retries exhausted")


def inventory(symbol):
    prefix = f"data/spot/monthly/klines/{symbol}/1m/"
    data = fetch("https://s3-ap-northeast-1.amazonaws.com/data.binance.vision?prefix="+quote(prefix))
    tree = ElementTree.fromstring(data)
    assert tree.findtext("{*}IsTruncated") == "false"
    dates = sorted(k.text[-11:-4] for k in tree.findall("./{*}Contents/{*}Key")
                   if k.text.endswith(".zip") and k.text[-11:-4] < "2026-12")
    if not dates:
        raise ValueError("empty list")
    return dates


def archive(symbol, date):
    freq = "daily" if len(date) > 7 else "monthly"
    key = f"data/spot/{freq}/klines/{symbol}/1m/{symbol}-1m-{date}.zip"
    raw = fetch(BASE+quote(key))
    if raw is None:
        return None
    with zipfile.ZipFile(io.BytesIO(raw)) as f, f.open(f.namelist()[0]) as stream:
        z = pd.read_csv(stream, header=None, usecols=[0, 1, 2, 4, 5, 9], dtype=float).to_numpy()
    if z[0, 0] > 1e14:
        z[:, 0] /= 1000
    return normalize(z)


def normalize(z):
    if not np.isfinite(z).all():
        raise ValueError("bad minute series")
    if (np.diff(z[:, 0]) <= 0).any():
        frame = pd.DataFrame(z).drop_duplicates()
        z = frame.drop_duplicates(subset=[0], keep=False).sort_values(0).to_numpy()
        if not len(z):
            raise ValueError("no unambiguous minutes")
    return z


def update(state, z):
    tail = np.asarray(state["tail"], float).reshape(-1, 6)
    if len(tail) and z[0, 0] <= tail[-1, 0]:
        raise ValueError("overlap")
    all_rows = np.vstack((tail, z))
    indices = btc.events(all_rows, deduplicate=False)
    for i in indices:
        stamp = int(all_rows[i, 0])
        if stamp-state["last"] > 120*60000:
            buy = all_rows[i+1, 1]
            net = all_rows[i+121, 1]/buy*.9985/1.0015-1
            top = all_rows[i+1:i+121, 2].max()/buy-1
            state["events"].append([stamp, net, top])
        state["last"] = stamp
    state["gaps"] += int((np.diff(all_rows[max(0, len(tail)-1):, 0]) != 60000).sum())
    state["tail"] = all_rows[-187:].tolist()
    state["bars"] += len(z)
    state.setdefault("start", int(z[0, 0]))
    state["end"] = int(z[-1, 0])


def store(path, state):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def run_symbol(symbol):
    path = ROOT/(symbol+".json")
    try:
        if path.exists():
            state = json.loads(path.read_bytes())
        else:
            dates = inventory(symbol)
            if dates[-1] == "2026-11":
                dates += [f"2026-12-{i:02d}" for i in range(1, 22)]
            state = dict(dates=dates, bars=0, events=[], last=0, tail=[], cursor=0, gaps=0, missing=[])
            store(path, state)
        for i in range(state["cursor"], len(state["dates"])):
            if (ROOT/"STOP").exists():
                return
            date = state["dates"][i]
            z = archive(symbol, date)
            if z is not None:
                update(state, z)
            else:
                state["missing"].append(date)
            state["cursor"] = i+1
            if i % 4 == 3:
                store(path, state)
        store(path, state)
        print(symbol, state["bars"], len(state["events"]), flush=True)
    except Exception as exc:
        print("ERROR", symbol, type(exc).__name__, str(exc)[:100], flush=True)
        return symbol


def main():
    ROOT.mkdir(exist_ok=True, parents=True)
    names = list(sample()["symbols"])
    assert len(set(names)) == 659
    np.random.default_rng(20261222).shuffle(names)
    for attempt in range(3):
        if not names or (ROOT/"STOP").exists():
            break
        with ThreadPoolExecutor(10) as pool:
            names = [s for s in pool.map(run_symbol, names) if s]
    print("remaining", names, flush=True)


if __name__ == "__main__":
    main()
