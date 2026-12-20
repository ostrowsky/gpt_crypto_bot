"""Offline spot, perpetual and OI alignment. See docs/specs/p6-flow.md."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch_p6_flow import OUT, MIN, STEP, cache_files, symbols, target, x

NA = -1
LABELS = "PMLATCF"
HORIZONS = [3, 6, 12, 18]


def save(name, obj):
    (OUT/(name+".json")).write_text(json.dumps(obj, allow_nan=False, default=np.generic.item), encoding="utf8")


def parse(path):
    if path.parent.name != "U":
        return x.parse_file(path)
    raw = path.read_bytes()
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        rows = list(x.market_rows("S", archive.read(archive.namelist()[0])))
    key = ("U", path.stem.rsplit("_", 1)[0])
    return key, (str(path), hashlib.sha256(raw).hexdigest()), np.asarray(rows, float)


def collect(paths, data, hashes):
    with ThreadPoolExecutor(max_workers=16) as pool:
        for key, record, rows in pool.map(parse, sorted(paths)):
            hashes.append(record)
            if rows.size:
                data[key].append(rows)


def local(key):
    kind, ticker = key
    parts, hashes = [], []
    if kind != "U":
        for path in cache_files(kind, ticker):
            if path.exists():
                hashes.append((str(path), x.a.digest(path)))
                with np.load(path, allow_pickle=False) as z:
                    if kind == "O":
                        stamp = z["t"]
                        idx = (stamp % STEP == 0) | (stamp % STEP == STEP-10*MIN)
                        parts.append(np.column_stack([stamp[idx], z["oi"][idx], stamp[idx], stamp[idx]]))
                    else:
                        parts.append(np.column_stack([z[f] for f in x.FIELDS["S"]]))
    return key, hashes, parts


def pack(data, hashes, name):
    arrays = {}
    for (kind, sym), pieces in data.items():
        if pieces:
            values = np.concatenate(pieces)[::-1]
            _, ix = np.unique(values[:, 0], return_index=True)
            arrays[kind+"_"+sym] = values[ix]
    path = OUT/(name+".npz")
    np.savez(path, **arrays)
    save(name, dict(hashes=hashes, digest=x.a.digest(path)))
    print(name, len(hashes), len(arrays), flush=True)


def previous():
    d = x.t.sample()
    mapping = symbols()
    pairs = [("S", str(s)) for s in d["symbols"]]
    pairs += [("O", s) for s in sorted({mapping[s] for s in d["symbols"] if s in mapping})]
    data, hashes = defaultdict(list), []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for key, records, parts in pool.map(local, pairs):
            data[key].extend(parts)
            hashes.extend(records)
    print("cache", len(hashes), flush=True)
    paths = [p for k in "SO" for p in (x.OUT/"sources"/k).glob("*.zip")]
    collect(paths, data, hashes)
    pack(data, hashes, "previous")


def current():
    tasks = json.loads((OUT/"active.json").read_bytes())
    files = {target(*job) for job in tasks}
    paths = {p for kind in "SOU" for p in (OUT/kind).glob("*.zip")}
    missing = files-paths
    absent = {target(*line.split()[:3]) for line in (OUT/"requests.tsv").read_text().splitlines()
              if line.endswith("\t404")}
    if missing-absent:
        raise RuntimeError(f"Missing downloads {len(missing-absent)}")
    data, hashes = defaultdict(list), []
    collect(files & paths, data, hashes)
    pack(data, hashes, "current")

def flag(valid, vote):
    return np.where(valid, vote, NA).astype(np.int8)


def fraction(q, buy):
    return buy.sum(1)/np.where(q.sum(1) > 0, q.sum(1), np.nan)


def flow(bars, spot, perp, start, end):
    # Chronological columns, last element is always t-1.
    px, q, buy = spot.transpose(2, 0, 1)
    good = (np.isfinite(spot).all(2) & (q > 0) & (buy >= 0) & (buy <= q)
            & np.isclose(px, bars[:, :, 4], rtol=1e-5, atol=1e-12))
    valid = lambda n: good[:, -n:].all(1)
    shares = np.column_stack([fraction(q[:, -n:], buy[:, -n:]) for n in HORIZONS])
    base = fraction(q[:, :-18], buy[:, :-18])
    wins = (shares > base[:, None]) & (shares > .5)
    persistence = flag(valid(198), wins[:, 0] & (wins.sum(1) >= 3))
    rising = bars[:, -1, 4] > bars[:, -1, 1]
    oi = np.isfinite(start) & np.isfinite(end) & (start > 0) & (end > 0)
    dropping = rising & (end < start)
    growing = rising & (end > start)
    ratio = buy[:, -4:]/np.where(q[:, -4:] > 0, q[:, -4:], np.nan)
    last = ratio[:, -1]
    prior = fraction(q[:, -4:-1], buy[:, -4:-1])
    mechanism = flag(valid(4) & oi, (last > .5) & (dropping | (growing & (last > prior))))
    timing = flag(valid(2) & oi, (last > .5) & ((last > ratio[:, -2]) | dropping))
    absorption = flag(valid(3) & np.isfinite(bars[:, -6:]).all((1, 2)),
                      (shares[:, 0] < .5) & (bars[:, -1, 4] >= bars[:, -3, 1])
                      & (bars[:, -3:, 3].min(1) > bars[:, -6:-3, 3].min(1)))
    price, vol, taker = perp.transpose(2, 0, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = price/px[:, -4:]
        aligned = np.minimum.reduce([np.abs(rel/k-1) for k in [1, 10, 100, 1000, 10000, 1000000]])
    futures = (np.isfinite(perp).all(2) & (vol > 0) & (taker >= 0)
               & (taker <= vol) & (aligned <= .1)).all(1)
    crossed = taker*2 > vol
    first = lambda z: np.where(z.any(1), z.argmax(1), z.shape[1])
    lead = flag(valid(4) & futures, (ratio[:, 0] <= .5) & ~crossed[:, 0] & (last > .5)
                & (first(ratio[:, 1:] > .5) < first(crossed[:, 1:])))
    return np.column_stack([persistence, mechanism, lead, absorption, timing,
                            flag(oi, dropping), flag(oi, growing)])


def combined(archives, key):
    pieces = [z[key] for z in archives if key in z]
    if not pieces:
        return np.empty((0, 4))
    rows = np.concatenate(pieces)[::-1]
    _, idx = np.unique(rows[:, 0], return_index=True)
    return rows[idx]


def compute(d, bars, archives, mapping):
    result = np.full((*d["slots"].shape, len(LABELS)), NA, np.int8)
    for sid, symbol in enumerate(d["symbols"]):
        watch = np.flatnonzero(d["sid"] == sid)
        rows, cols = np.where(d["slots"][watch])
        if not len(rows):
            continue
        times, inv = np.unique(d["times"][watch[rows], cols]*STEP, return_inverse=True)
        fut = mapping.get(symbol, "")
        frames = bars[symbol]
        stamps = times[:, None]-STEP*np.arange(198, 0, -1)
        prior = x.lookup(frames, stamps)
        candles = np.concatenate([stamps[:, :, None], prior], axis=2)
        spot = x.lookup(combined(archives, "S_"+symbol), stamps)
        perp = x.lookup(combined(archives, "U_"+fut), stamps[:, -4:])
        oi = combined(archives, "O_"+fut)
        start, end = x.lookup(oi, times-STEP)[:, 0], x.lookup(oi, times-10*MIN)[:, 0]
        result[watch[rows], cols] = flow(candles, spot, perp, start, end)[inv]
        if sid % 100 == 0:
            print(sid, flush=True)
    return result


def prepare():
    d = x.t.sample()
    meta = x.st.read("inputs")
    inputs = {key: json.loads((OUT/(key+".json")).read_bytes())["digest"] for key in ("previous", "current")}
    assert all(x.a.digest(OUT/(k+".npz")) == v for k, v in inputs.items())
    bars = x.st.w.OUT/"bars.npz"
    assert x.a.digest(bars) == meta["bars"]
    mapping = symbols()
    with np.load(bars) as z, np.load(OUT/"previous.npz") as past, np.load(OUT/"current.npz") as extra:
        flags = compute(d, z, [past, extra], mapping)
    np.save(OUT/"flow.npy", flags)
    save("inputs", dict(ledger=meta, mapping=mapping, **inputs, flow=x.a.digest(OUT/"flow.npy")))
    print("available", (flags >= 0).sum((0, 1)), "yes", (flags > 0).sum((0, 1)), flush=True)


if __name__ == "__main__":
    previous()
    current()
    prepare()
