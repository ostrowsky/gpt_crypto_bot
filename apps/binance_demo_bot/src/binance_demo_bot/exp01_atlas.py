"""Stream valid pair checkpoints into a common-support atlas and quantile diagnostics."""
import json
from pathlib import Path
import numpy as np
from exp01_rediscovery import (OUT, DATA, ZERO, BLOCKS, DAY, HORIZONS, COSTS, Q,
                               digest, ready, pinball)
from exp01_reconcile import write, read, RANK, CONT, METHODS, NEXT


def common(x):
    return x[np.isfinite(x).all(axis=1)]


def forecast(daily, begin, end):
    fit = daily[(daily[:, 0] >= begin) & (daily[:, 0] < end)]
    base = np.quantile(fit[:, 2], Q)
    result = np.tile(base, (9, 1))
    for k in range(8):
        y = fit[fit[:, 1] == k, 2]
        if len(y):
            result[k] = np.quantile(y, Q)
    return result


def interval(w, counts, sums):
    total = w @ counts
    ok = total > 0
    return np.quantile((w @ sums)[ok]/total[ok], [.025, .975])


def check_counts(available, n, hits):
    if n > available or np.any(hits.sum(1) != n):
        raise ValueError("denominator mismatch")


def date(day):
    return str(np.datetime64(int(day), "D"))


def day(text):
    return int(np.datetime64(text[:10]).astype(int))


def quantiles(daily):
    results = []
    for fold in read(DATA/"walk-forward.json")["folds"]:
        begin = day(fold["train_from"])
        cut = day(fold["train_decisions_before"])
        left, right = day(fold["test_from"]), day(fold["test_end"])
        pred = forecast(daily, begin, cut)
        test = daily[(daily[:, 0] >= left) & (daily[:, 0]+1 < right)]
        for model in ("constant", "cell"):
            p = pred[-1] if model == "constant" else pred[test[:, 1].astype(int)]
            y = test[:, 2]
            hit = (y[:, None] <= p).mean(0)
            coverage = ((y >= p[..., 0]) & (y <= p[..., 2])).mean()
            results.append([fold["fold"], int(fold["full_calendar_fold"]), model, len(y),
                            *pinball(y, p), *hit, coverage, np.mean(p[..., 2]-p[..., 0])])
    write("quantiles.csv", "fold full model n loss10 loss50 loss90 hit10 hit50 hit90 coverage80 width_bp",
          results)


def compare():
    # Identical observed rows within each cohort; not a tradable membership rule.
    rows = []
    for i in range(1, 30):
        with np.load(RANK/str(i)/"test.npz") as f, np.load(CONT/f"{i}.npz") as g:
            for cohort, names, x in [("H04", METHODS, f["gain"][:, :, 0]),
                                     ("H07", NEXT, g["returns"])]:
                for k, h in enumerate(HORIZONS):
                    ok = common(x[:, :, k])
                    for name, v in zip(names, ok.T):
                        rows.append([cohort, i, h, name, len(v), len(x)-len(v), v.sum(dtype=float)])
    write("matched-ranking.csv", "family fold horizon method observed missing sum_bp", rows)


def main():
    tag = digest(OUT/"inputs.json")
    meta = read(OUT/"inputs.json")
    available = np.zeros(8, dtype=np.int64)
    counts = np.zeros((8, BLOCKS), dtype=np.int64)
    sums = np.zeros((8, BLOCKS, 9))
    total = np.zeros((2, 9))
    paths = np.zeros((9, 9, 9))
    sample, inventory = [], []
    for key, (sym, _, _) in meta["pairs"].items():
        path = OUT/"pairs"/(key+".npz")
        if not ready(path, tag):
            raise ValueError(f"not ready: {sym}")
        with np.load(path) as f:
            available += f["available"]
            counts += f["counts"]
            sums += f["sums"]
            total += f["total"]
            paths += f["paths"]
            sample.append(f["daily"])
            bars, t0, t1, candidates, n, classified, sampled, mature = f["meta"]
            check_counts(candidates, n, f["paths"][8, :, 5:])
            if f["counts"].sum() != classified:
                raise ValueError(sym)
            inventory.append([sym, bars, date(t0//DAY) if bars else "", date(t1//DAY) if bars else "",
                              candidates, n, candidates-n, classified, sampled, mature, digest(path)])
    write("pairs.csv", "symbol bars first last candidates n outside_common classified daily_n daily_mature sha256",
          sorted(inventory))
    quantiles(np.concatenate(sample))
    compare()
    n = sum(int(x[5]) for x in inventory)
    support = read(DATA/"h02-matched.json")
    if n != support["n"]:
        raise ValueError("matched count")
    np.testing.assert_allclose(total/n, support["all_bps"], atol=1e-7, rtol=0)
    np.savez_compressed(OUT/"aggregate.npz", counts=counts, sums=sums, total=total,
                        available=available, paths=paths, daily=np.concatenate(sample))
    rng = np.random.default_rng(27011)
    w = np.array([np.bincount(rng.integers(BLOCKS, size=BLOCKS), minlength=BLOCKS)
                  for _ in range(10000)], float)
    cells = []
    yearly = []
    for k in range(8):
        pop = counts[k].sum()
        check_counts(available[k], pop, paths[k, :, 5:])
        for j, h in enumerate(HORIZONS):
            gross = sums[k, :, j].sum()/pop
            lo, hi = interval(w, counts[k], sums[k, :, j])
            cells.append([k, h, available[k], pop, available[k]-pop, gross, lo-22, hi-22,
                          *(gross-c for c in COSTS)])
            for b in range(BLOCKS):
                yearly.append([date(ZERO+14*b), k, h, counts[k, b], sums[k, b, j]])
    write("map.csv", "group minutes available matched excluded gross low22 high22 net12 net22 net35 net44 net50 net80",
          cells)
    write("blocks.csv", "first_day group minutes matched gross_sum", yearly)
    summary = []
    for k in range(9):
        pop = n if k == 8 else counts[k].sum()
        for j, h in enumerate(HORIZONS):
            v = paths[k, j]
            hit = v[5:8].sum()
            summary.append([k, h, pop, *(v[:4]/pop), v[4]/hit if hit else None, *v[5:].astype(int)])
    write("excursions.csv", "group minutes matched mfe_bp mae_bp min_to_high min_to_low min_to_first_hit "
          "target_first stop_first ambiguous neither", summary)
    write("market.csv", "minutes n gross gross_delay10 net12 net22 net35 net44 net50 net80",
          [[h, n, *v, *(v[0]-c for c in COSTS)] for h, v in zip(HORIZONS, (total/n).T)])
    print("all pairs", len(inventory), "matched", n, "classified", counts.sum())


if __name__ == "__main__":
    main()
