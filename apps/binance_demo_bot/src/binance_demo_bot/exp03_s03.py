"""EXP-03.3 offline only."""
import csv
import hashlib
import io
import json
import sys
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]/".runtime"
DEST = ROOT/"exp03"
SHA = "79abdc4ec11e0b1780e787d29bf323efa73e51294f9621befaee1ab90a062d2b"
H = (1, 3, 6, 12, 24, 48, 72)
FAMILY = 126
START = 1572566400//300
BASKET = ["ETHUSDT", "BNBUSDT", "XRPUSDT", "LTCUSDT", "ADAUSDT", "BTCUSDT"]


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def events():
    raw = (DEST/"s02.csv").read_bytes()
    if sha(raw) != SHA:
        raise ValueError("changed S02 journal")
    rows = csv.DictReader(io.StringIO(raw.decode("utf8")))
    return [(int(r["slot"])*36+int(r["phase"])*6, r["pick"], r["control"]) for r in rows]


def schedule(ticks, eligible, hours):
    busy = 0
    result = []
    for j in np.flatnonzero(eligible):
        end = ticks[j]+6+hours*12
        if ticks[j] >= busy and end <= 4032:
            result.append(j)
            busy = end
    return result


def measure(a):
    q = a[:12, 2]
    liquid = bool(q.min() >= 1000 and q.sum() >= 60000)
    bars = a[18:]
    ix = np.array(H)*12-1
    ok = np.logical_and.accumulate(np.isfinite(bars).all(1))[ix]
    ok &= (bars[0, 2] > 0) & (bars[ix, 2] > 0)
    return liquid, np.where(ok, bars[ix, 1]/bars[0, 0]-1, np.nan)


def archive(sym, kind, period, stamps):
    key = f"data/spot/{kind}/klines/{sym}/5m/{sym}-5m-{period}.zip"
    h = sha(key.encode())
    path = ROOT/"exp01-economic"/(kind+"-5m")/h[:2]/(h+".zip")
    if not path.exists():
        return None
    blob = path.read_bytes()
    stamps[key] = sha(blob)
    if stamps[key] != json.loads(path.with_suffix(".json").read_text())["sha256"]:
        raise ValueError(key)
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        lines = z.read(z.namelist()[0]).splitlines()
    a = np.loadtxt(io.BytesIO(b"\n".join(dict.fromkeys(lines))), delimiter=",",
                   usecols=range(9), ndmin=2)
    raw, op, hi, lo, cl, v, end, q, n = a.T
    unit = np.where(raw >= 1e15, 1000, 1)
    t = raw/unit
    ok = ((t % 300000 == 0) & (end == (t+300000)*unit-1) & np.isfinite(a).all(1)
          & (lo > 0) & (lo <= np.minimum(op, cl)) & (hi >= np.maximum(op, cl))
          & (np.minimum(v, q) >= 0) & (n >= 0))
    ticks = (t[ok]//300000).astype(int)
    if len(np.unique(ticks)) != len(ticks):
        raise ValueError(key)
    return ticks, a[ok][:, [1, 4, 7]]


def extract(worker, workers):
    groups = defaultdict(list)
    for j, (tick, pick, control) in enumerate(events()):
        for leg, sym in enumerate([pick, control, *BASKET]):
            groups[sym].append((j, leg, tick))
    stamps = {}
    rows = []
    for sym in sorted(groups)[worker::workers]:
        entries = groups[sym]
        days = {(START+t+d)//288 for _, _, t in entries for d in (-12, 276, 564, 852, 869)}
        months = defaultdict(list)
        for day in sorted(days):
            date = datetime.fromtimestamp(day*86400, timezone.utc).date().isoformat()
            months[date[:7]].append(date)
        grid = np.full((4032*185+882, 3), np.nan)
        for month, dates in months.items():
            item = archive(sym, "monthly", month, stamps)
            pieces = [item] if item is not None else [archive(sym, "daily", d, stamps) for d in dates]
            for pair in pieces:
                if pair is None:
                    continue
                ticks, values = pair
                idx = ticks-START+12
                ok = (idx >= 0) & (idx < len(grid))
                grid[idx[ok]] = values[ok]
        for j, leg, t in entries:
            liquid, r = measure(grid[t:t+882])
            rows.append([j, leg, liquid, *r])
    np.savez(DEST/f"s03-{worker}.npz", rows=np.asarray(rows), hashes=json.dumps(stamps))
    print(worker, len(rows), len(stamps), flush=True)


def metrics(a, weights):
    # Weighted OLS with intercept, one row of frequencies per bootstrap draw.
    x, z, pick, ctrl = a.T
    y = pick-ctrl
    with np.errstate(divide="ignore", invalid="ignore"):
        m = (weights @ np.stack([x, z, y, pick, x*x, z*z, x*z, x*y, z*y], 1)
             / weights.sum(1)[:, None])
        u, v, d, p, xx, zz, xz, xy, zy = m.T
        xx, zz, xz = xx-u*u, zz-v*v, xz-u*v
        xy, zy = xy-u*d, zy-v*d
        det = xx*zz-xz*xz
        intercept = d-(u*(xy*zz-zy*xz)+v*(zy*xx-xy*xz))/det
    return np.stack([d, np.where(det > 1e-12*xx*zz, intercept, np.nan), p], 1)


def selection(t, eligible, hours):
    take = np.zeros(len(t), bool)
    for phase in range(6):
        ids = np.flatnonzero((t % 36 == phase*6) & eligible)
        for indices in np.split(ids, np.flatnonzero(np.diff(t[ids]//4032))+1):
            if not len(indices):
                continue
            ticks = t[indices] % 4032
            take[indices[schedule(ticks, np.ones(len(ticks), bool), hours)]] = True
    return take


def replay(t, returns, take):
    from exp03_s02 import fixed
    blocks = np.zeros((185, 6, 3, 5))
    ok = np.isfinite(returns).all(1)
    groups = defaultdict(list)
    for j in np.flatnonzero(take):
        groups[t[j]//4032, t[j] % 36//6].append(j)
    for (i, ph), ids in groups.items():
        if not ok[ids].all():
            blocks[i, ph] = np.nan
            continue
        r = returns[ids]
        basket = r[:, 2:7].mean(1)
        for c, bp in enumerate((22, 35, 44)):
            blocks[i, ph, c] = (basket.sum(), r[:, 7].sum(), fixed(r[:, 0], bp),
                                fixed(r[:, 1], bp), fixed(basket, bp))
    return blocks


def analyze(t, r, take, a, weights):
    valid = np.isfinite(a).all((1, 2, 3))
    n = int(valid.sum())
    used = take & valid[t//4032]
    summary = dict(scheduled=int(take.sum()), complete=n, used=int(used.sum()),
                   missing=int((take & ~np.isfinite(r).all(1)).sum()), status="UNKNOWN")
    if not used.any():
        return summary
    avg = a[valid].mean(1)
    phase = (a[valid, :, 0, 2]-a[valid, :, 0, 3]).mean(0)
    summary.update(phase=phase.tolist(), pick_control_basket=avg.mean(0)[:, 2:].tolist(),
                   gross_bp=(10000*r[used, :2].mean(0)).tolist())
    intervals = []
    for c in range(3):
        m = metrics(avg[:, c, :4], weights[:, valid])
        if not np.isfinite(m).all():
            return summary
        q = .025/FAMILY
        intervals.append(np.vstack([m[0], np.quantile(m[1:], [q, 1-q], axis=0)]))
    summary["point_lower_upper"] = np.array(intervals).tolist()
    if n >= 150:
        positive = (np.array(intervals)[:, 1] > 0).all() and (phase > 0).all()
        summary["status"] = "HISTORICAL_ONLY" if positive else "NOT_SHOWN"
    return summary


def main():
    t = np.array([x[0] for x in events()])
    data = np.full((len(t), 8, 8), np.nan)
    hashes = {}
    for i in range(6):
        with np.load(DEST/f"s03-{i}.npz") as part:
            a = part["rows"]
            data[a[:, 0].astype(int), a[:, 1].astype(int)] = a[:, 2:]
            hashes.update(json.loads(str(part["hashes"])))
    if not np.isfinite(data[:, :, 0]).all() or len(t) != 20296:
        raise ValueError("incomplete input")
    past = data[:, :2, 0].astype(bool)
    joint = past.all(1)
    draws = np.random.default_rng(27011).integers(185, size=(19999, 47, 1))
    idx = ((draws+np.arange(4)) % 185).reshape(19999, -1)[:, :185]
    weights = np.ones((20000, 185))
    weights[1:] = 0
    np.add.at(weights[1:], (np.arange(19999)[:, None], idx), 1)
    summary = dict(kind="SIMULATION", promotion=False, journal=SHA,
                   source=sha(Path(__file__).read_bytes()), archives=len(hashes),
                   total=len(t), liquid=past.sum(0).tolist(), joint=int(joint.sum()))
    arrays = dict(t=t, data=data, hashes=json.dumps(hashes, sort_keys=True))
    for k, h in enumerate(H):
        r = data[:, :, k+1]
        for tag, eligible in (("all", np.ones(len(t), bool)), ("liquid", joint)):
            key = f"{tag}_{h}"
            take = selection(t, eligible, h)
            a = replay(t, r, take)
            arrays[key] = a
            arrays[key+"_take"] = take
            summary[key] = analyze(t, r, take, a, weights)
    path = DEST/"s03.npz"
    np.savez(path, **arrays)
    summary["arrays"] = sha(path.read_bytes())
    (DEST/"s03.json").write_text(json.dumps(summary, allow_nan=False, indent=2))


if __name__ == "__main__":
    if len(sys.argv) == 2:
        extract(int(sys.argv[1]), 6)
    else:
        main()
