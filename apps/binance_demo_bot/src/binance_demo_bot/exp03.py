"""EXP-03 S01. Historical research only."""
import hashlib
import json
from pathlib import Path
import numpy as np

N = 185*112
COSTS = (22, 35, 44)


def target(t, phase):
    return t*6+phase+7


def complete(x):
    return np.isfinite(x).all(axis=1)


def size(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 160:
        return None
    vol = np.std([x[ok], y[ok]], axis=1)
    return vol.min()/vol if vol.min() > 0 else None


def net(r, weight, bp):
    f = bp/20000
    gain = (1+np.asarray(r))*(1-f)/(1+f)-1
    return float(100*(np.prod(1+np.asarray(weight)*gain)-1))


def alpha(y, a, b):
    design = np.column_stack((np.ones(len(y)), a, b))
    coef, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
    return coef[0] if rank == 3 else np.nan


def accept(n, lower, phases):
    return bool(n >= 150 and np.all(lower > 0) and np.all(phases > 0))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inputs(v):
    root = v.tm.ROOT
    stamps = v.prev.checksum(root)
    ids, _, _, _, mask = v.panel()
    names = v.ex.SYMBOLS
    if len(names) != 797 or ids.shape != (6, N):
        raise ValueError("unexpected universe or schedule")
    btc = names.index("BTCUSDT")
    group = [names.index(x+"USDT") for x in ("ETH","BNB","XRP","LTC","ADA")]
    data = np.full((797, (N+240)*6), np.nan)
    for i in range(797):
        path = root/f"s{i}.npz"
        if digest(path) != stamps[path.name]:
            raise ValueError(path)
        with np.load(path) as f:
            u = f["u"]
            if np.any(np.diff(u) <= 0) or np.any(u < 0) or np.any(u >= data.shape[1]):
                raise ValueError(path)
            data[i, u] = f["r"]
    return ids, mask & (ids != btc), data, data[group].mean(0), data[btc]


def simulate(ids, mask, data, basket, btc):
    mask = mask.copy()
    mask[:, -16:] = False
    # block, phase, [basket factor, BTC factor, raw spread sum, pick/basket nets]
    out = np.zeros((185, 6, 9))
    count = np.zeros((185, 6, 3), int)
    for i in range(185):
        for ph in range(6):
            events = []
            start = i*112
            for j in start+np.flatnonzero(mask[ph, start:start+111]):
                count[i, ph, 0] += 1
                k = target(j+240, ph)
                past = slice(k-7-239*6, k-6, 6)
                coin = data[ids[ph, j]]
                w = size(coin[past], basket[past])
                if w is None:
                    continue
                count[i, ph, 1] += 1
                events.append([coin[k], basket[k], btc[k], *w])
            if not events:
                continue
            count[i, ph, 2] = (~complete(np.asarray(events))).sum()
            if count[i, ph, 2]:
                out[i, ph] = np.nan
                continue
            x, y, b, wx, wy = np.asarray(events).T
            out[i, ph, :3] = y.sum(), b.sum(), (x-y).sum()
            for c, bp in enumerate(COSTS):
                out[i, ph, 3+2*c:5+2*c] = net(x, wx, bp), net(y, wy, bp)
    return out, count


def stats(rows):
    a, b = rows[:, :2].T
    result = []
    for c in range(3):
        x, y = rows[:, 3+2*c:5+2*c].T
        result.extend([(x-y).mean(), alpha(x-y, a, b), x.mean()])
    return result


def report(out, count):
    valid = complete(out.reshape(185, -1))
    n = int(valid.sum())
    result = dict(status="UNKNOWN", complete=n, removed=np.flatnonzero(~valid).tolist(),
                  signals_sized_missing=count.sum((0, 1)).tolist())
    if not n:
        return result
    rows = out.mean(1)
    means = out[valid].mean(0)
    phases = means[:, 3::2]-means[:, 4::2]
    total = int(count[valid, :, 1].sum())
    result.update(events=total, phase_spread=phases.tolist(),
                  raw_bp=10000*out[valid, :, 2].sum()/total if total else None,
                  pick_basket=means.mean(0)[3:].tolist())
    if n < 4 or not total:
        return result
    rng = np.random.default_rng(27011)
    draws = (rng.integers(185, size=(19999, 47, 1))+np.arange(4)) % 185
    samples = []
    for ix in draws.reshape(19999, -1)[:, :185]:
        kept = ix[valid[ix]]
        if len(kept) < 3:
            return result
        samples.append(stats(rows[kept]))
    point = stats(rows[valid])
    if not np.isfinite(samples).all() or not np.isfinite(point).all():
        return result
    lo, hi = np.quantile(samples, [.025/9, 1-.025/9], axis=0)
    result.update(point=point, lower=lo.tolist(), upper=hi.tolist())
    if n >= 150:
        result["status"] = "HISTORICAL_ONLY" if accept(n, lo, phases) else "NOT_SHOWN"
    return result


if __name__ == "__main__":
    import exp02_h11_h14 as v
    root = v.tm.ROOT
    dest = root.parents[1]/"exp03"
    dest.mkdir(exist_ok=True)
    out, count = simulate(*inputs(v))
    np.savez(dest/"blocks.npz", outcomes=out, counts=count)
    result = report(out, count)
    result.update(source=digest(Path(__file__)), manifest=digest(root/"sha256.txt"),
                  symbols=digest(root.parents[1]/"exp01-economic/h04-results/symbols.json"),
                  blocks=digest(dest/"blocks.npz"), kind="SIMULATION", promotion=False)
    text = json.dumps(result, indent=2, allow_nan=False)
    (dest/"s01.json").write_text(text)
    print(text)
