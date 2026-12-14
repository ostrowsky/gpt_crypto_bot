"""EXP-03.4 historical concentration study."""
import io
import json
import sys
import zipfile
from collections import defaultdict
from pathlib import Path
import numpy as np
import exp03_s03 as s

FAMILY = 756
GROUPS = (1, 5, 10, 20, 50, 100)
SOURCE = "2913ba60a906a3b0fa3d6c605dd87ef2e940130c467fe4b0cb495bb97d26d7e6"
SCORE = "836134c05d6e27e9aaa9fbe5bffbf70997856ddeac271399bf0d0ef694df0591"


def ranks(x, phase):
    result = np.full(len(x), 101)
    for p in range(6):
        ids = np.flatnonzero((phase == p) & np.isfinite(x) & (x != 1))
        for i in range(100, len(ids)):
            result[ids[i]] = 1+np.sum(x[ids[i-100:i]] >= x[ids[i]])
    return result


def support(n, counts):
    return n >= 150 and sum(counts) >= 100 and min(counts) > 0


def first(a):
    thresholds = np.array([1, 2, 3, 5])
    def when(mask):
        return np.where(mask.any(0), mask.argmax(0), len(a))
    up = when(a[:, 1, None]*100 >= a[0, 0]*(100+thresholds))
    down = when(a[:, 2, None]*100 <= a[0, 0]*(100-thresholds))
    return np.where(up < down, 0, np.where(up > down, 1, np.where(up < len(a), 2, 3)))


def source():
    path = s.DEST/"s03.npz"
    if s.sha(path.read_bytes()) != SOURCE:
        raise ValueError("S03 changed")
    return np.load(path)


def load_days(sym, days, hashes):
    by_file = defaultdict(list)
    for d in days:
        date = s.datetime.fromtimestamp(d*86400, s.timezone.utc).date().isoformat()
        for kind, period in (("monthly", date[:7]), ("daily", date)):
            key = f"data/spot/{kind}/klines/{sym}/5m/{sym}-5m-{period}.zip"
            if key in hashes:
                by_file[kind, key].append(d)
                break
    for (kind, key), dates in by_file.items():
        h = s.sha(key.encode())
        blob = (s.ROOT/"exp01-economic"/(kind+"-5m")/h[:2]/(h+".zip")).read_bytes()
        if s.sha(blob) != hashes[key]:
            raise ValueError(key)
        with zipfile.ZipFile(io.BytesIO(blob)) as z:
            raw = z.read(z.namelist()[0])
        # Select complete days from sorted Binance archives; use whole file
        # on missing midnight. Endpoint reconciliation below is mandatory.
        unit = 1000 if len(raw.split(b",", 1)[0]) >= 16 else 1
        parts = []
        for d in dates:
            pos = raw.find(str(d*86400000*unit).encode()+b",")
            if pos < 0 or (pos and raw[pos-1] != 10):
                parts = [raw]
                break
            end = raw.find(b"\n"+str((d+1)*86400000*unit).encode()+b",", pos)
            parts.append(raw[pos:] if end < 0 else raw[pos:end])
        lines = dict.fromkeys(b"\n".join(parts).splitlines())
        a = np.loadtxt(io.BytesIO(b"\n".join(lines)), delimiter=",", usecols=range(9), ndmin=2)
        t, op, hi, lo, cl, vol, end, q, n = a.T
        ts = t/unit
        ok = ((ts % 300000 == 0) & (end == (ts+300000)*unit-1) & np.isfinite(a).all(1)
              & (lo > 0) & (lo <= np.minimum(op, cl)) & (hi >= np.maximum(op, cl))
              & (np.minimum(vol, q) >= 0) & (n >= 0))
        ticks = (ts[ok]//300000).astype(int)
        if len(np.unique(ticks)) != len(ticks):
            raise ValueError(key)
        yield ticks, a[ok, 1:5]


def extract(worker, workers=5):
    with source() as f:
        hashes = json.loads(str(f["hashes"]))
        r = f["data"][:, 0, 1:]
    groups = defaultdict(list)
    for j, (tick, sym, _) in enumerate(s.events()):
        if np.isfinite(r[j]).any():
            groups[sym].append((j, tick+s.START+6))
    rows = []
    for sym in sorted(groups)[worker::workers]:
        days = set()
        for j, t in groups[sym]:
            length = max(h*12 for h, val in zip(s.H, r[j]) if np.isfinite(val))
            days.update(range(t//288, (t+length-1)//288+1))
        grid = np.full((4032*185+882, 4), np.nan)
        for ticks, vals in load_days(sym, days, hashes):
            idx = ticks-s.START
            ok = (idx >= 0) & (idx < len(grid))
            grid[idx[ok]] = vals[ok]
        for j, t in groups[sym]:
            for k in np.flatnonzero(np.isfinite(r[j])):
                a = grid[t-s.START:t-s.START+s.H[k]*12]
                if not np.isfinite(a).all() or abs(a[-1, 3]/a[0, 0]-1-r[j, k]) > 1e-10:
                    raise ValueError((sym, t, k))
                rows.append([j, k, *first(a)])
    np.save(s.DEST/f"s04-path-{worker}.npy", np.array(rows, dtype=np.int32))
    print(worker, len(rows), flush=True)


def evaluate(t, a, take, r, weights):
    valid = np.isfinite(a).all((1, 2, 3))
    used = take & valid[t//4032]
    counts = np.bincount(t[used] % 36//6, minlength=6)
    n = int(valid.sum())
    result = dict(status="UNKNOWN", complete=n, scheduled=int(take.sum()),
                  missing=int((take & ~np.isfinite(r).all(1)).sum()),
                  used=int(used.sum()), counts=counts.tolist())
    if not used.any():
        return result, used
    avg = a[valid].mean(1)
    phases = (a[valid, :, 0, 2]-a[valid, :, 0, 3]).mean(0)
    result.update(phase=phases.tolist(), gross_bp=(r[used, :2].mean(0)*10000).tolist(),
                  pick_control_basket=avg.mean(0)[:, 2:].tolist())
    intervals = []
    w = weights[:, valid]
    for c in range(3):
        m = s.metrics(avg[:, c, :4], w)
        if not np.isfinite(m).all():
            return result, used
        q = .025/FAMILY
        intervals.append(np.vstack([m[0], np.quantile(m[1:], [q, 1-q], axis=0)]))
    result["point_lower_upper"] = np.array(intervals).tolist()
    if support(n, counts):
        passed = (np.array(intervals)[:, 1] > 0).all() and (phases > 0).all()
        result["status"] = "HISTORICAL_ONLY" if passed else "NOT_SHOWN"
    return result, used


def financial():
    with source() as f:
        t, data = f["t"], f["data"]
        old = {k: f[k] for k in f.files if k.startswith(("all_", "liquid_"))}
    raw = (s.ROOT/"exp02/timing/scores.npy").read_bytes()
    if s.sha(raw) != SCORE:
        raise ValueError("scores changed")
    phase = t % 36//6
    score = np.load(io.BytesIO(raw))[phase, t//36]
    if not (np.isfinite(score) & (score > .0035)).all():
        raise ValueError("unmatched scores")
    if not np.array_equal(t, [x[0] for x in s.events()]):
        raise ValueError("journal mismatch")
    for p in range(6):
        if not (np.diff(t[phase == p]) > 0).all():
            raise ValueError("ordering")
    rank = ranks(score, phase)
    joint = data[:, :2, 0].astype(bool).all(1)
    draws = np.random.default_rng(27011).integers(185, size=(19999, 47, 1))
    ids = ((draws+np.arange(4)) % 185).reshape(19999, -1)[:, :185]
    weights = np.zeros((20000, 185))
    weights[0] = 1
    np.add.at(weights[1:], (np.arange(19999)[:, None], ids), 1)
    arrays = dict(t=t, score=score, rank=rank, joint=joint)
    results = {}
    for group in GROUPS:
        for tag, mask in (("all", np.ones(len(t), bool)), ("liquid", joint)):
            eligible = mask if group == 100 else mask & (rank <= group)
            for k, h in enumerate(s.H):
                base = f"{tag}_{h}"
                name = f"{base}_{group}"
                r = data[:, :, k+1]
                take = s.selection(t, eligible, h)
                a = s.replay(t, r, take)
                if group == 100:
                    np.testing.assert_equal(take, old[base+"_take"])
                    np.testing.assert_equal(a, old[base])
                result, used = evaluate(t, a, take, r, weights)
                result["eligible"] = int(eligible.sum())
                results[name] = result
                arrays[name] = a
                arrays[name+"_used"] = used
                arrays[name+"_take"] = take
        print("group", group, flush=True)
    np.savez(s.DEST/"s04-financial.npz", **arrays)
    (s.DEST/"s04-financial.json").write_text(json.dumps(results, allow_nan=False))


def finish():
    import csv
    paths = np.full((20296, 7, 4), -1, dtype=np.int8)
    for i in range(5):
        part = np.load(s.DEST/f"s04-path-{i}.npy")
        paths[part[:, 0], part[:, 1]] = part[:, 2:]
    with source() as f:
        np.testing.assert_equal((paths >= 0).all(2), np.isfinite(f["data"][:, 0, 1:]))
    results = json.loads((s.DEST/"s04-financial.json").read_text())
    file = s.DEST/"s04-financial.npz"
    with np.load(file) as f, (s.DEST/"s04.csv").open("w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["arm", "hours", "top_pct", "status", "eligible", "scheduled", "missing",
                    "blocks", "used", "positive_phases", "net22", "net35", "net44",
                    "control22", "basket22", "delta22", "adjusted22", "lower_delta", "upper_delta",
                    *[f"{label}_{b}pct" for b in (1, 2, 3, 5)
                      for label in ("up", "down", "ambiguous", "neither")]])
        for name, rec in results.items():
            tag, h, g = name.split("_")
            hits = paths[f[name+"_used"], s.H.index(int(h))]
            counts = [np.bincount(col, minlength=4).tolist() for col in hits.T]
            rec["first_up_down_ambiguous_neither"] = counts
            net = np.array(rec.get("pick_control_basket", [[None]*3]*3))
            stats = rec.get("point_lower_upper", [[[None]*3]*3])[0]
            w.writerow([tag, h, g, rec["status"], rec["eligible"], rec["scheduled"],
                        rec["missing"], rec["complete"], rec["used"],
                        sum(x > 0 for x in rec.get("phase", [])), *net[:, 0], *net[0, 1:],
                        *stats[0][:2], stats[1][0], stats[2][0], *np.ravel(counts)])
    np.save(s.DEST/"s04-hits.npy", paths)
    report = dict(kind="SIMULATION", promotion=False, source=s.sha(Path(__file__).read_bytes()),
                  inputs=[SOURCE, SCORE, s.SHA], arrays=s.sha(file.read_bytes()),
                  hits=s.sha((s.DEST/"s04-hits.npy").read_bytes()), results=results)
    (s.DEST/"s04.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    if len(sys.argv) == 1:
        financial()
    elif sys.argv[1] == "finish":
        finish()
    else:
        extract(int(sys.argv[1]))
