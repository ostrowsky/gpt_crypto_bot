"""Offline F v2 companion. See docs/specs/p6-froute.md."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_p6_regime5 as parent
import audit_p6_crashbridge as bridge

s = parent.s
OUT = parent.OUT/"froute"
START = s.a.START*4
END = s.a.END*4-START
DAY = 96


def raw(root, name):
    last = -1
    for store in ["history_bh", "history"]:
        path = root/store/(name+"_15m.npz")
        if not path.exists():
            continue
        with np.load(path) as f:
            stamp = f["t"]
            t = stamp//900000-START
            valid = (t > last) & (t < END) & (stamp % 900000 == 0)
            if not valid.any():
                continue
            a = np.column_stack([t[valid]]+[f[k][valid] for k in "ocv"])
            last = a[-1, 0]
            yield a


def load(root):
    turnover = np.full((END//DAY, 659), np.nan)
    first = np.full(659, END)
    sums, counts = np.zeros(END), np.zeros(END)
    paths = []
    for sid, name in enumerate(s.a.NAMES):
        chunks = list(raw(root, name))
        if not chunks:
            continue
        a = np.vstack(chunks)
        a = a[np.isfinite(a).all(1) & (a[:, 1:3] > 0).all(1) & (a[:, 3] >= 0)]
        if not len(a):
            continue
        assert np.all(np.diff(a[:, 0]) > 0)
        first[sid] = a[0, 0]//DAY
        for block in np.split(a, np.flatnonzero(np.diff(a[:, 0]) != 1)+1):
            t, o, c, v = block.T
            j = int(t[0])
            r = np.log(c/o)
            sums[j:j+len(r)] += r
            counts[j:j+len(r)] += 1
            paths.append((sid, j, r, np.log(o), np.log(c)))
            lo = -j % DAY
            n = (len(t)-lo)//DAY
            if n > 0:
                d = (j+lo)//DAY
                turnover[d:d+n, sid] = (c*v)[lo:lo+n*DAY].reshape(n, DAY).sum(1)
    membership = np.zeros_like(turnover, dtype=bool)
    for d in range(60, len(turnover)):
        past = turnover[d-30:d]
        ids = np.flatnonzero((first <= d-60) & np.isfinite(past[-2:]).all(0)
                             & (np.isfinite(past).sum(0) >= 20))
        if len(ids):
            rank = np.argsort(-np.nanmedian(past[:, ids], axis=0), kind="stable")
            membership[d, ids[rank[:100]]] = True
    print("coverage", (first < END).sum(), counts.sum(), membership.any(0).sum(), flush=True)
    return paths, sums/np.maximum(counts, 1), membership


def detect(n, hits):
    out = []
    for i in np.flatnonzero((n >= 50) & (2*hits >= n)):
        if not out or i >= out[-1]+97:
            out.append(int(i))
    return out


def replay(seed, paths, market, membership, short=False):
    rng = np.random.default_rng(seed)
    common = market*rng.choice([-1, 1], len(market))-np.log(np.cosh(market))
    n, hits = np.zeros(END), np.zeros(END)
    prices = {}
    for sid, j, r, o, c in paths:
        if seed:
            d = r-market[j:j+len(r)]
            y = common[j:j+len(r)]+d*rng.choice([-1, 1], len(d))-np.log(np.cosh(d))
            c = np.cumsum(y)
            o = np.r_[0., c[:-1]]
        prices.setdefault(sid, []).append((j, o))
        if len(c) <= 16:
            continue
        ix = np.arange(j+16, j+len(c))
        use = membership[ix//DAY, sid]
        n[ix] += use
        hits[ix] += use & (c[16:]-c[:-16] <= -.10)
    triggers = detect(n, hits)
    rows = []
    for i in triggers:
        at = i+2
        ids = np.flatnonzero(membership[i//DAY])
        offsets = np.array([0, 4, 8, 192, 384, 672, 960, 1344])
        if short:
            offsets = offsets[:3]
        gross = []
        for sid in ids:
            for start, o in prices[sid]:
                j = at-start
                if 0 <= j and j+offsets[-1]+DAY < len(o):
                    gross.append(np.exp(o[j+offsets+DAY]-o[j+offsets]))
                    break
        if len(gross) >= 50:
            a = np.mean(gross, axis=0)*s.b.FEE-1
            if short:
                rows.append([at, len(ids), len(gross), *a])
                continue
            rows.append([seed, at, len(ids), len(gross), *a[:3], a[3:].mean(),
                         a[0]-a[3:].mean()])
    print("crash", seed, len(triggers), len(rows), flush=True)
    return rows


def sensitivity(panel):
    rows = replay(0, *panel, short=True)
    f = pd.DataFrame(rows, columns="at names valid net delay1 delay2".split())
    f.to_csv(OUT/"short.csv", index=False)
    print("short coverage", f.mean(), f.net.min(), (f.net > 0).sum())


def run(root):
    OUT.mkdir(exist_ok=True)
    panel = load(Path(root))
    sensitivity(panel)
    rows = []
    for seed in range(21):
        rows.extend(replay(seed, *panel))
    f = pd.DataFrame(rows, columns="seed at names valid net delay1 delay2 later excess".split())
    f["month"] = pd.to_datetime((f["at"]+START)*15, unit="m").dt.strftime("%Y%m").astype(int)
    f.to_csv(OUT/"crash.csv", index=False)
    a = f[f.seed == 0]
    null = f[f.seed > 0].groupby("seed").excess.agg(["count", "mean"])
    print(a.mean(), a.net.median(), a.net.min(), (a.net > 0).sum(), bridge.limits(a))
    print("no2/no21/cost", a.net.sort_values().iloc[:-2].mean(), a.net[a.month//100 != 2021].mean(),
          (1+a.net.mean())/s.b.FEE*.995/1.005-1)
    print(null["count"].agg(["min", "max"]), (null["mean"] < a.excess.mean()).sum(), len(null))


if __name__ == "__main__":
    run(sys.argv[1])
