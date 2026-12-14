"""EXP-01-R, frozen local Spot/USDT archive. No network or trading imports."""
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import sqlite3
import sys
import time
import numpy as np
from exp01_h02 import HORIZONS, STEP, DAY, load_pair, matched

APP = Path(__file__).resolve().parents[2]
DATA = APP/".runtime/exp01-economic"
OUT = APP/".runtime/exp01-replay-1214"
ZERO = int(np.datetime64("2017-08-01", "D").astype(int))
LIMIT = int(np.datetime64("2026-12-11", "D").astype(int))
BLOCKS = (LIMIT-ZERO+13)//14
Q = np.array([.1, .5, .9])
COSTS = (12, 22, 35, 44, 50, 80)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def atomic(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False), encoding="utf8")
    os.replace(tmp, path)


def save(path, tag, **values):
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **values)
    os.replace(tmp, path)
    atomic(path.with_suffix(".json"), dict(tag=tag, sha=digest(path)))


def ready(path, tag):
    try:
        v = json.loads(path.with_suffix(".json").read_text())
        return v["tag"] == tag and digest(path) == v["sha"]
    except (FileNotFoundError, ValueError, KeyError):
        return False


def pinball(y, pred):
    error = y[:, None]-pred
    return np.maximum(Q*error, (Q-1)*error).mean(0)


def groups(a, ids):
    # ids point to execution 5m AFTER decision. Last known index = ids - 2.
    last = ids-2
    liquid = a[last, 5]+a[last-1, 5]+a[last-2, 5] >= 15000
    return (4*(a[last, 4] >= a[last-287, 1])+2*liquid+
            (a[last, 4] >= a[last-2, 1])).astype(int)


def excursions(a, ids):
    # Sparse range maxima/minima with earliest tie; binary search for
    # the longest safe prefix using the same interval tables.
    left = int(ids[0])
    a = a[left:ids[-1]+576]
    ids = (ids-left).astype(np.int32)
    op, hi, lo, _ = a.T
    price = op[ids]
    upper, lower = price*1.005, price*.995
    top = [np.arange(len(a), dtype=np.int32)]
    bottom = [top[0]]
    for k in range(9):
        size = 1 << k
        for table, val, better in ((top, hi, np.greater), (bottom, lo, np.less)):
            prev = table[-1]
            x, y = prev[:-size], prev[size:]
            table.append(np.where(better(val[y], val[x]), y, x))
    stop = ids.copy()
    for k in reversed(range(10)):
        end = stop+(1 << k)
        loc = np.minimum(stop, len(top[k])-1)
        ok = (end <= ids+576) & (hi[top[k][loc]] < upper) & (lo[bottom[k][loc]] > lower)
        stop = np.where(ok, end, stop)
    ix = np.minimum(stop, len(a)-1)
    side = np.select([op[ix] >= upper, op[ix] <= lower, (hi[ix] >= upper) & (lo[ix] <= lower),
                      hi[ix] >= upper], [0, 1, 2, 0], default=1)
    out = np.empty((len(ids), 9, 6))
    for j, width in enumerate(HORIZONS//5):
        k = int(width).bit_length()-1
        tail = ids+width-(1 << k)
        for col, table, val, better in ((0, top, hi, np.greater), (1, bottom, lo, np.less)):
            x, y = table[k][ids], table[k][tail]
            i = np.where(better(val[y], val[x]), y, x)
            out[:, j, col] = (val[i]/price-1)*10000
            out[:, j, col+2] = (i-ids)*5
        hit = stop < ids+width
        out[:, j, 4] = np.where(hit, side, 3)
        out[:, j, 5] = np.where(hit, (stop-ids)*5, 0)
    return out


def describe(a):
    ts = a[:, 0].astype(np.int64)
    if len(a) and (ts[0] < ZERO*DAY or ts[-1] >= LIMIT*DAY):
        raise ValueError("cutoff")
    ids, gains = matched(ts, a[:, 1], a[:, 4])
    base = np.flatnonzero((ts % (3*STEP)) == 2*STEP)
    base = base[base >= 2]
    valid = base[ts[base]-ts[base-2] == 2*STEP]
    last = valid[valid >= 287]
    last = last[ts[last]-ts[last-287] == 287*STEP]
    eligible = last+2
    available = np.bincount(groups(a, eligible), minlength=8)
    mask = ids >= 289
    mask[mask] = ts[ids[mask]-2]-ts[ids[mask]-289] == 287*STEP
    idx = ids[mask]
    g = groups(a, idx)
    block = ((ts[idx]-STEP)//DAY-ZERO)//14
    cells = g*BLOCKS+block
    counts = np.bincount(cells, minlength=BLOCKS*8).reshape(8, BLOCKS)
    sums = np.zeros((8, BLOCKS, 9))
    for j in range(9):
        sums[:, :, j] = np.bincount(cells, weights=gains[mask, 0, j],
                                     minlength=BLOCKS*8).reshape(8, BLOCKS)
    paths = np.zeros((9, 9, 9))
    for left in range(0, len(ids), 16384):
        sl = slice(left, left+16384)
        e = excursions(a[:, 1:5], ids[sl])
        stats = np.concatenate((e[:, :, :4], e[:, :, 5:6],
                                e[:, :, 4:5] == np.arange(4)), axis=2)
        paths[8] += stats.sum(0)
        sub = stats[mask[sl]]
        group = g[np.searchsorted(idx, ids[sl][mask[sl]])]
        for k in np.unique(group):
            paths[k] += sub[group == k].sum(0)
    # Daily midnight sample; outcome validity depends only on its own 24h window.
    midnight = eligible[(ts[last]+STEP) % DAY == 0]
    mid = midnight[midnight+287 < len(a)]
    mid = mid[ts[mid+287]-ts[mid-2] == 289*STEP]
    daily = np.column_stack([(ts[mid]-STEP)//DAY, groups(a, mid),
                             (a[mid+287, 4]/a[mid, 1]-1)*10000])
    record = [len(a), ts[0] if len(a) else 0, ts[-1] if len(a) else 0,
              len(valid), len(ids), len(idx), len(midnight), len(mid)]
    return dict(meta=np.asarray(record), total=gains.sum(0), available=available,
                counts=counts, sums=sums, paths=paths, daily=daily)


def register():
    OUT.mkdir(exist_ok=True)
    (OUT/"pairs").mkdir(exist_ok=True)
    files = sorted((DATA/"daily-index").glob("*.json"))
    if len(files) != 797:
        raise ValueError("catalog incomplete")
    pairs = {}
    for f in files:
        v = json.loads(f.read_text())
        prior = DATA/"archive-index"/f.name
        pairs[f.stem] = [v["symbol"], digest(f), digest(prior) if prior.exists() else None]
    if len(set(v[0] for v in pairs.values())) != 797:
        raise ValueError("duplicate symbol")
    sources = {p.name: digest(p) for p in [Path(__file__), Path(__file__).with_name("exp01_h02.py"),
               DATA/"statistical-registration-v1.json", DATA/"walk-forward.json",
               DATA/"common-h02.sqlite", DATA/"catalog-census.json"]}
    obj = dict(pairs=pairs, sources=sources, python=platform.python_version(), numpy=np.__version__,
               costs=COSTS, minutes=HORIZONS.tolist(), seed=27011, draws=10000, workers=3,
               scope="SIMULATION", cutoff="2026-12-11T00:00Z", promotion=False)
    atomic(OUT/"inputs.json", obj)


def run(worker, limit=None):
    tag = digest(OUT/"inputs.json")
    config = json.loads((OUT/"inputs.json").read_text(encoding="utf8"))
    for path in (Path(__file__), Path(__file__).with_name("exp01_h02.py"), DATA/"common-h02.sqlite"):
        if config["sources"][path.name] != digest(path):
            raise ValueError(path)
    from datetime import datetime, timezone
    import ctypes
    def peak():
        if sys.platform != "win32":
            return None
        counters = (ctypes.c_size_t*11)()
        if ctypes.windll.psapi.GetProcessMemoryInfo(-1, ctypes.byref(counters), ctypes.sizeof(counters)):
            return int(counters[1])
        return None
    db = sqlite3.connect((DATA/"common-h02.sqlite").resolve().as_uri()+"?mode=ro", uri=True)
    completed = resumed = 0
    with (OUT/f"worker-{worker}.jsonl").open("a", encoding="utf8") as log:
        for i, (key, (sym, daily, monthly)) in enumerate(config["pairs"].items()):
            if i % 3 != worker:
                continue
            path = OUT/"pairs"/(key+".npz")
            if ready(path, tag):
                resumed += 1
                continue
            f = DATA/"daily-index"/(key+".json")
            prev = DATA/"archive-index"/f.name
            if daily != digest(f) or monthly != (digest(prev) if prev.exists() else None):
                raise ValueError(sym)
            start = time.monotonic()
            result = describe(load_pair(DATA, f, with_volume=True))
            n, sums = db.execute("SELECT n,sums FROM pairs WHERE symbol=?", (sym,)).fetchone()
            if n != result["meta"][4]:
                raise ValueError(sym)
            np.testing.assert_allclose(result["total"], np.frombuffer(sums).reshape(2, 9),
                                       rtol=1e-9, atol=1e-5)
            save(path, tag, **result)
            completed += 1
            entry = dict(utc=datetime.now(timezone.utc).isoformat(), symbol=sym, n=n,
                         peak_bytes=peak(), resumed=resumed, elapsed=time.monotonic()-start)
            print(json.dumps(entry), file=log, flush=True)
            if completed % 40 == 0:
                print(worker, completed, sym, flush=True)
            if limit and completed >= limit:
                break
    db.close()
    print("worker", worker, completed, "reused", resumed, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "register":
        register()
    else:
        run(int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else None)
