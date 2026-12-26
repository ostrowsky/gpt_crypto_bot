"""Public hour archive for offline P6 continuation study."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import io
import json
import zipfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import audit_impulse_universe as a

ROOT = a.ROOT.parent / "continuation659"


def valid_hours(data):
    return (np.isfinite(data).all(axis=1) & (data[:, 1:5] > 0).all(axis=1)
            & (data[:, 0] % 3600000 == 0) & (data[:, 5] >= 0))


def collect(sym):
    out = ROOT / (sym + ".npy")
    dates = json.loads((a.ROOT / (sym + ".json")).read_bytes())["dates"]
    if max(dates) >= "2026-11":
        dates = sorted(set(dates + [f"2026-12-{i:02d}" for i in range(1, 26)]))
    rows, absent = [], []
    if out.exists():
        prior = np.load(out)
        if max(dates) < "2026-12-25" or prior[-1, 0] >= int(np.datetime64("2026-12-25T23","h").astype(int)):
            return
        prior[:, 0] *= 3600000
        rows.append(pd.DataFrame(prior))
        absent = json.loads(out.with_suffix(".json").read_bytes())
        dates = sorted(set(absent + ["2026-12-25"]))
        absent = []
    for date in dates:
        freq = "daily" if len(date) > 7 else "monthly"
        key = f"data/spot/{freq}/klines/{sym}/1h/{sym}-1h-{date}.zip"
        raw = a.fetch(a.BASE+a.quote(key))
        if raw is None:
            absent.append(date)
            continue
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            frame = pd.read_csv(z.open(z.namelist()[0]), header=None, usecols=range(6), dtype=float)
        if frame.iloc[0, 0] > 1e14:
            frame[0] /= 1000
        rows.append(frame)
    data = pd.concat(rows).drop_duplicates().drop_duplicates(0, keep=False).sort_values(0).to_numpy(copy=True)
    good = valid_hours(data)
    if not good.all():
        print("EXCLUDED", sym, int((~good).sum()), data[~good][:1], flush=True)
        data = data[good]
    assert len(data)
    data[:, 0] /= 3600000
    assert (data[:, 0] % 1 == 0).all()
    out.with_suffix(".json").write_text(json.dumps(absent))
    np.save(out.with_suffix(".tmp.npy"), data)
    out.with_suffix(".tmp.npy").replace(out)
    print(sym, len(data), flush=True)


def safe(sym):
    try:
        collect(sym)
    except Exception as exc:
        print("ERROR", sym, repr(exc)[:120], flush=True)


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    with ThreadPoolExecutor(12) as pool:
        list(pool.map(safe, a.sample()["symbols"]))
