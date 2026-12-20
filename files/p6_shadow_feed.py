"""Public 4h OHLCV only, no authenticated endpoints."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import time
from urllib.request import urlopen
from urllib.parse import quote
import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_p6_attribution import OUT, t, x

ROOT = OUT/"shadow"
API = "https://data-api.binance.vision/api/v3/"


def now():
    return int(time.time()*1000)//x.STEP


def request(path):
    with urlopen(API+path, timeout=20) as r:
        return json.load(r)


def collect(clock):
    folder = ROOT/"rolling"
    folder.mkdir(exist_ok=True, parents=True)
    trading = {r["symbol"] for r in request("exchangeInfo")["symbols"]
               if r["status"] == "TRADING" and r["isSpotTradingAllowed"]}
    names = sorted(set(t.sample()["symbols"]) & trading)
    assert "BTCUSDT" in names

    def get(sym):
        path = folder/(sym+".npy")
        bootstrap = ROOT/str(clock)/path.name
        old = np.load(path) if path.exists() else np.empty((0, 6))
        if len(old) and old[-1, 0] == clock*x.STEP:
            return True
        if bootstrap.exists():
            old = np.load(bootstrap)
            if old[-1, 0] == clock*x.STEP:
                np.save(path, old)
                return True
        for attempt in range(3):
            try:
                extend = len(old) and old[-1, 0] == (clock-1)*x.STEP
                limit = 2 if extend else 1000
                rows = request(f"klines?symbol={quote(sym)}&interval=4h&limit={limit}&endTime={clock*x.STEP}")
                z = np.array([r[:6] for r in rows], float)
                if z[-1, 0] != clock*x.STEP or not np.isfinite(z).all():
                    raise ValueError("stale")
                z[-1, 2:] = np.nan
                if extend and z[0, 0] == old[-1, 0]:
                    z = np.vstack((old[:-1], z))[-1000:]
                tmp = path.with_suffix(".tmp.npy")
                np.save(tmp, z)
                tmp.replace(path)
                return True
            except (OSError, ValueError, IndexError):
                time.sleep(2+attempt)
        return False

    with ThreadPoolExecutor(6) as pool:
        missing = [s for s, ok in zip(names, pool.map(get, names)) if not ok]
    print(clock, len(names), ascii(missing), flush=True)
    (folder/"coverage.json").write_text(json.dumps(dict(names=names, missing=missing)))
    return folder, names, missing


if __name__ == "__main__":
    collect(now())
