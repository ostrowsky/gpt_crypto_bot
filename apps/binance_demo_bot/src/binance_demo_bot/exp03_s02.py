"""S02 matched control and label audit. No network."""
import csv
import json
from collections import Counter
from pathlib import Path
import numpy as np
import exp03 as e


def journal(path):
    return path.open("w", newline="", encoding="utf-8")


def recover(a):
    if a.shape != (36, 7) or not np.isfinite(a).all():
        return None, "gap"
    if min(a[0, 4], a[-1, 4]) <= 0:
        return None, "zero_volume"
    return float(a[-1, 3]/a[0, 0]-1), "restored"


def draw(vol, sid, phase, j):
    if not np.isfinite(vol[sid]) or vol[sid] <= 0:
        return None
    ids = np.flatnonzero(np.isfinite(vol) & (vol > 0))
    ids = ids[ids != sid]
    if not len(ids):
        return None
    dist = np.abs(np.log(vol[ids]/vol[sid]))
    pool = ids[np.argsort(dist, kind="stable")[:10]]
    return int(np.random.default_rng([27011, phase, j]).choice(pool))


def fixed(r, cost):
    path = np.cumsum(10*(np.asarray(r)-cost/10000))
    if np.any(100+path[:-1] < 10*(1+cost/10000)):
        return np.nan
    return float(path[-1]) if len(path) else 0.


def volatility(a):
    def rolling(x):
        acc = np.cumsum(x, axis=0, dtype=float)
        return acc[240:]-acc[:-240]

    n = rolling(np.isfinite(a))
    x = np.nan_to_num(a)
    with np.errstate(invalid="ignore", divide="ignore"):
        sd = np.sqrt(rolling(x*x)/n-(rolling(x)/n)**2)
    sd[(n < 160) | ~np.isfinite(a[240:])] = np.nan
    return sd


def run(v):
    root = v.tm.ROOT.parents[1]/"exp03"
    prior = json.loads((root/"s01.json").read_text())
    if e.digest(root/"blocks.npz") != prior["blocks"]:
        raise ValueError("S01 blocks changed")
    ids, mask, data, basket, btc = e.inputs(v)
    names = v.ex.SYMBOLS
    group = [names.index(x+"USDT") for x in ("ETH","BNB","XRP","LTC","ADA")]
    market = names.index("BTCUSDT")
    events = []
    original = np.zeros((185, 6, 3), int)
    for ph in range(6):
        sd = volatility(data[:, ph::6].T)
        sd[:, v.m.d.BAD] = np.nan
        sd[:, market] = np.nan
        for j in np.flatnonzero(mask[ph]):
            if j % 112 == 111:
                continue
            row = original[j//112, ph]
            row[0] += 1
            sid = ids[ph, j]
            k = e.target(j+240, ph)
            past = slice(k-7-239*6, k-6, 6)
            if e.size(data[sid, past], basket[past]) is None:
                continue
            row[1] += 1
            other = draw(sd[j], sid, ph, int(j))
            events.append((ph, j, sid, other, k))
            row[2] += not np.isfinite([data[sid, k], btc[k], basket[k]]).all()
        del sd
    np.testing.assert_equal(original, np.load(root/"blocks.npz")["counts"])
    paths = [[[] for _ in range(6)] for _ in range(185)]
    reasons = Counter()
    lost = np.zeros((185, 6), int)
    restored = np.zeros_like(lost)
    with journal(root/"s02.csv") as stream:
        w = csv.writer(stream)
        w.writerow("phase slot pick control pick_r basket_r btc_r control_r audit".split())
        for ph, j, sid, other, k in events:
            start = v.tm.START+36*j+6*ph+6
            audit = []
            values = []
            for leg, idx in zip(["pick", *(names[g] for g in group), "btc", "control"],
                                [sid, *group, market, other]):
                r = data[idx, k] if idx is not None else np.nan
                if not np.isfinite(r):
                    val, cause = (recover(v.ex.bars(idx, start, 36))
                                  if idx is not None else (None, "no_match"))
                    r = np.nan if val is None else val
                    audit.append(leg+"_"+cause)
                    reasons[audit[-1]] += 1
                values.append(r)
            i = j//112
            x = [values[0], np.mean(values[1:6]), values[6], values[7]]
            restored[i, ph] += not np.isfinite(x[:3]).all()
            lost[i, ph] += not np.isfinite(x).all()
            paths[i][ph].append(x)
            w.writerow([ph, j, names[sid], names[other] if other is not None else "",
                        *x, "|".join(audit)])
    out = np.zeros((185, 6, 9))
    for i, block in enumerate(paths):
        for ph, bets in enumerate(block):
            if not bets:
                continue
            x, y, b, ctrl = np.array(bets).T
            out[i, ph, :3] = y.sum(), b.sum(), (x-y).sum()
            for c, bp in enumerate(e.COSTS):
                out[i, ph, 3+2*c:5+2*c] = fixed(x, bp), fixed(ctrl, bp)
    counts = original.copy()
    counts[:, :, 2] = lost
    np.savez(root/"s02.npz", outcomes=out, counts=counts, unresolved_s01=restored)
    result = e.report(out, counts)
    result["basket_difference_bp"] = result.pop("raw_bp", None)
    result["pick_control"] = result.pop("pick_basket", None)
    result.update(s01_missing=int(original[:, :, 2].sum()), audit=dict(reasons),
                  s01_remaining=int(restored.sum()), s01_complete=int((restored.sum(1)==0).sum()),
                  source=e.digest(Path(__file__)), journal=e.digest(root/"s02.csv"),
                  blocks=e.digest(root/"s02.npz"), manifest=e.digest(v.tm.ROOT/"sha256.txt"),
                  kind="SIMULATION", promotion=False)
    text = json.dumps(result, indent=2, allow_nan=False)
    (root/"s02.json").write_text(text)
    print(text)


if __name__ == "__main__":
    import exp02_h11_h14 as v
    run(v)
