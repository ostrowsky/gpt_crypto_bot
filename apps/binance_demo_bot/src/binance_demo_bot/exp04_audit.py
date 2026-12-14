"""EXP-04.1. Offline validation of frozen H04 Top-1 outcomes. No model imports."""
from datetime import datetime, timezone
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

import exp01_h02 as candles

APP = Path(__file__).resolve().parents[2]
ROOT = APP/".runtime"/"exp01-economic"
REF = ROOT.parent/"exp01-replay-1214"
DATA = ROOT/"h04-results"
OUT = ROOT.parent/"exp04"/"audit41"
METHODS = ("random", "volume", "momentum", "ridge", "rmse", "query", "lambda")
H = candles.HORIZONS
CUTOFF = int(np.datetime64("2026-12-11", "D").astype(int))*288


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def get(path):
    return json.loads(path.read_text(encoding="utf8"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(path, expected):
    require(sha(path) == expected, str(path))


def write(path, content):
    temp = path.with_suffix(".writing")
    temp.write_text(json.dumps(content, allow_nan=False, ensure_ascii=False), encoding="utf8")
    os.replace(temp, path)


def checkpoint(path, tag, **data):
    temp = path.with_suffix(".partial")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, **data)
    os.replace(temp, path)
    write(path.with_suffix(".json"), [tag, sha(path)])


def ready(path, tag):
    side = path.with_suffix(".json")
    return path.exists() and side.exists() and get(side) == [tag, sha(path)]


def clock(path, delta):
    total = (get(path)["seconds"] if path.exists() else 0) + delta
    write(path, dict(seconds=total, status="INCOMPLETE"))
    if total >= 86400:
        raise TimeoutError("24h")
    return total


def gaps(t, end):
    require(len(t) and t[-1] < end and np.all(np.diff(t) > 0), "timestamp")
    out = []
    for i in np.flatnonzero(np.diff(np.r_[t, end]) > 1):
        left = int(t[i])+1
        if i+1 == len(t):
            out.append((left, end, "END" if end-left >= 12 else "UNKNOWN"))
        else:
            right = int(t[i+1])
            out.append((left, right, "LONG" if right-left >= 12 else "SHORT"))
    return out


def intersections(entry, length, groups):
    ids = [[] for _ in entry]
    prior = np.zeros(len(entry), bool)
    for j, (lo, hi, _) in enumerate(groups):
        for i in np.flatnonzero((entry < hi) & (entry+length > lo)):
            ids[i].append(j)
            prior[i] |= entry[i] > lo
    return ids, prior


def raw(t, op, close, entry, end, length):
    # H04 also requires the 5 min between decision and entry.
    i = np.searchsorted(t, entry-1)
    j = i+length
    r = np.full(len(i), np.nan, dtype=np.float32)
    k = np.flatnonzero((entry+length <= end) & (j < len(t)))
    k = k[(t[i[k]] == entry[k]-1) & (t[j[k]] == entry[k]+length-1)]
    r[k] = (close[j[k]]/op[i[k]+1]-1)*10000
    return r


def compare(x, y):
    require(np.array_equal(x, y, equal_nan=True), "H04 label mismatch")


def embargo(last, boundary):
    require(last+192 < boundary, "48h embargo")


def validate_leaders(ids, universe, size):
    require(np.all((universe >= 0) & (universe <= size)), "universe")
    require(np.all(np.where(universe[:, None] == 0, ids == -1,
                            (ids >= 0) & (ids < size))), "leaders")


def tick(s):
    return int(datetime.fromisoformat(s).timestamp())//900


def freeze():
    reg = get(REF/"inputs.json")
    for name in ("walk-forward.json", "statistical-registration-v1.json"):
        verify(ROOT/name, reg["sources"][name])
    symbols = get(DATA/"symbols.json")
    require(len(symbols) == len(set(symbols)) == 797 and
            symbols == sorted(v[0] for v in reg["pairs"].values()), "symbols")
    folds = get(ROOT/"walk-forward.json")["folds"]
    require(len(folds) == 29, "fold count")
    records = []
    start = tick("2019-11-01T00:00:00+00:00")
    for i, fold in enumerate(folds, 1):
        folder = DATA/str(i)
        done = get(folder/"done.json")
        require(done["fold"] == fold and fold["fold"] == i and
                fold["full_calendar_fold"] == (i < 29), "split")
        tune, first, end = [tick(fold[x]) for x in ("tune_from", "test_from", "test_end")]
        require(start == first < end, "calendar")
        for phase, limit in (("train", tune), ("validation", first)):
            embargo(done[phase+"_max"], limit)
            key = "train" if phase == "train" else "tune"
            require(tick(fold[key+"_decisions_before"]) == limit-192 and
                    tick(fold[key+"_labels_available_before"]) == limit, key)
        path = folder/"test.npz"
        verify(path, done["sha256"])
        with np.load(path) as z:
            u, ids, g = z["universe"], z["leaders"], z["gain"]
            require(int(z["start"]) == first and ids.shape == (end-first, 7) and
                    g.shape == (len(ids), 7, 4, 9) and u.shape == (len(ids),), "shape")
            validate_leaders(ids, u, len(symbols))
            require(u.sum() == done["candidates"] and (u > 0).sum() == done["test_groups"], "groups")
            require(np.isnan(g[u == 0]).all() and not np.isinf(g).any(), "absence")
            records.append((np.arange(first, end)*3+1, np.full(len(ids), end*3),
                            ids, g[:, :, 0, :].copy()))
        start = end
    require(start*3 == CUTOFF, "cut")
    return [np.concatenate(v) for v in zip(*records)]


def worker(number, count, tag):
    reg = get(REF/"inputs.json")["pairs"]
    with (REF/"pairs.csv").open() as f:
        lengths = {x["symbol"]: int(x["bars"]) for x in csv.DictReader(f)}
    with np.load(OUT/"decisions.npz") as z:
        e, end, ids, y = [z[k] for k in ("entry", "end", "ids", "y")]
    rows, cols = np.where(ids >= 0)
    key = ids[rows, cols]
    order = np.argsort(key, kind="stable")
    sorted_ids = key[order]
    for sid, sym in enumerate(get(DATA/"symbols.json")):
        if sid % count != number:
            continue
        path = OUT/"pairs"/f"{sid:03}.npz"
        name = hashlib.sha256(sym.encode()).hexdigest()
        item, daily, monthly = reg[name]
        require(item == sym, sym)
        idx = ROOT/"daily-index"/(name+".json")
        verify(idx, daily)
        arc = ROOT/"archive-index"/idx.name
        if monthly:
            verify(arc, monthly)
        else:
            require(not arc.exists(), sym)
        if ready(path, tag):
            continue
        a, b = np.searchsorted(sorted_ids, [sid, sid+1])
        sel = order[a:b]
        row, col = rows[sel], cols[sel]
        bars = candles.load_pair(ROOT, idx)
        require(len(bars) == lengths[sym], sym+" length")
        t = bars[:, 0].astype(np.int64)//candles.STEP
        g = gaps(t, CUTOFF) if len(t) else []
        enter = e[row]
        for j, h in enumerate(H):
            v = raw(t, bars[:, 1], bars[:, 4], enter, end[row], h//5)
            if not np.array_equal(y[row, col, j], v, equal_nan=True):
                diff = (y[row, col, j] != v) & ~(np.isnan(y[row, col, j]) & np.isnan(v))
                k = np.flatnonzero(diff)[0]
                raise ValueError((sym, int(enter[k]), METHODS[col[k]], h, y[row[k], col[k], j], v[k]))
        def lookup(ticks, field):
            pos = np.searchsorted(t, ticks)
            values = np.full(len(pos), np.nan)
            k = np.flatnonzero(pos < len(t))
            k = k[t[pos[k]] == ticks[k]]
            values[k] = bars[pos[k], field]
            return values
        unique = np.unique(enter)
        checkpoint(path, tag, rows=len(t), symbol=sym, checks=len(sel)*len(H),
                   raw_hash=hashlib.sha256(bars.tobytes()).hexdigest(),
                   gaps=json.dumps(g), starts=unique, prices=lookup(unique, 1),
                   closes=lookup(unique+287, 4))
        del bars, t
        print(sid, sym, len(sel), flush=True)


def batch(n):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/"pairs").mkdir(exist_ok=True)
    last = time.monotonic()
    def charge():
        nonlocal last
        now = time.monotonic()
        clock(OUT/"elapsed.json", now-last)
        last = now
    charge()
    paths = [Path(__file__), Path(candles.__file__), REF/"inputs.json", REF/"pairs.csv",
             DATA/"symbols.json", ROOT/"walk-forward.json", APP.parents[1]/"docs/specs/binance-demo-exp04.md"]
    paths.extend(DATA/str(i)/"done.json" for i in range(1,30))
    info = {x.name if x.name != "done.json" else x.parent.name+"/done.json": sha(x) for x in paths}
    info.update(python=sys.version, numpy=np.__version__)
    tag = hashlib.sha256(json.dumps(info).encode()).hexdigest()
    write(OUT/"inputs.json", dict(tag=tag, sources=info))
    e, end, ids, y = freeze()
    checkpoint(OUT/"decisions.npz", tag, entry=e, end=end, ids=ids, y=y)
    charge()
    processes = []
    try:
        for i in range(n):
            with (OUT/f"worker-{i}.log").open("a") as f:
                code = ("import sys;sys.path.insert(0,sys.argv[1]);import exp04_audit as a;"
                        f"a.worker({i},{n},'{tag}')")
                processes.append(subprocess.Popen([sys.executable, "-c", code, str(Path(__file__).parent)],
                                                  stdout=f, stderr=subprocess.STDOUT))
        while any(p.poll() is None for p in processes):
            time.sleep(5)
            charge()
            require(all(p.poll() in (None, 0) for p in processes), "check worker logs")
        require(all(p.returncode == 0 for p in processes), "worker failure")
        charge()
        write(OUT/"verified.json", dict(tag=tag, workers=n, completed=datetime.now(timezone.utc).isoformat()))
    finally:
        for p in processes:
            if p.poll() is None:
                p.terminate()
                p.wait()


def stats(values):
    x = np.sort(values[np.isfinite(values)].astype(float))
    n = len(x)
    trim = n//100
    q = np.quantile(x, [.01, .05, .5, .95, .99]) if n else [None]*5
    loss = float(-x[x < 0].sum())
    s = dict(n=n, mean=x.mean() if n else None, trim=x[trim:n-trim].mean() if n else None,
             q01=q[0], q05=q[1], median=q[2], q95=q[3], q99=q[4], loss=loss)
    for label, den in (("001", 1000), ("01", 100), ("05", 20)):
        k = (n+den-1)//den
        amount = float(np.maximum(-x[:k], 0).sum())
        s.update({"k"+label: k, "loss"+label: amount, "share"+label: amount/loss if loss else None})
    return s


def chains(entry, symbol, x, length):
    neg = np.flatnonzero(x < 0)
    k = neg[np.lexsort((entry[neg], symbol[neg]))]
    first = np.flatnonzero((np.diff(symbol[k]) != 0) | (np.diff(entry[k]) >= length))+1
    pos = np.r_[0, first] if len(k) else np.array([], dtype=int)
    return k[pos], np.diff(np.r_[pos, len(k)])


def concentration(keys, x):
    k = x < 0
    names, inv, counts = np.unique(keys[k], return_inverse=True, return_counts=True)
    loss = np.bincount(inv, weights=-x[k])
    return sorted(zip(names, loss, counts), key=lambda v: -v[1])
