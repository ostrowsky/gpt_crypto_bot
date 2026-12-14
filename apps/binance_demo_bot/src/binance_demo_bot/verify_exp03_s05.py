"""Standalone review: python verify_exp03_s05.py [directory]."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np


def rebuild(ticks, eligible):
    take = np.zeros(len(ticks), bool)
    until = {}
    for j in np.argsort(ticks):
        tick = int(ticks[j])
        key = tick % 36
        if eligible[j] and tick >= until.get(key, 0) and tick % 4032 <= 3990:
            take[j] = True
            until[key] = tick+42
    return take


def verify(root):
    pins = {"s03.npz": "2913ba60a906a3b0fa3d6c605dd87ef2e940130c467fe4b0cb495bb97d26d7e6",
            "scores.npy": "836134c05d6e27e9aaa9fbe5bffbf70997856ddeac271399bf0d0ef694df0591",
            "s02.csv": "79abdc4ec11e0b1780e787d29bf323efa73e51294f9621befaee1ab90a062d2b"}
    report = json.loads((root/"report.json").read_text())
    for name, expected in {**report["hashes"], **pins}.items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest() != expected:
            raise ValueError(name)
    with (root/"s02.csv").open(encoding="utf8") as f:
        original = list(csv.DictReader(f))
    with (root/"events.csv").open(encoding="utf8") as f:
        log = list(csv.DictReader(f))
    with np.load(root/"s03.npz") as f:
        t, a = f["t"], f["data"]
    np.testing.assert_equal(t, [36*int(r["slot"])+6*int(r["phase"]) for r in original])
    np.testing.assert_equal(t, [int(r["tick"]) for r in log])
    score = np.load(root/"scores.npy")[t % 36//6, t//36]
    keep = rebuild(t, (score != 1) & (a[:, 0, 0] == 1))
    np.testing.assert_equal(keep, [int(r["scheduled"]) for r in log])
    sums = np.zeros(185)
    counts = np.zeros(185)
    gross = []
    for j in np.flatnonzero(keep):
        choices = {name: a[j, i, 2] for i, name in enumerate(
                   ["ETHUSDT", "BNBUSDT", "XRPUSDT", "LTCUSDT", "ADAUSDT"], 2)
                   if a[j, i, 0] and name != original[j]["pick"]}
        np.testing.assert_equal("|".join(choices), log[j]["pool"])
        ret = a[j, 0, 2]
        if np.isfinite(ret):
            gross.append(ret)
        benchmark = np.mean(list(choices.values())) if choices else np.nan
        delta = 10000*(ret-benchmark)
        if np.isfinite(delta):
            sums[t[j]//4032] += delta
            counts[t[j]//4032] += 1
    table = np.loadtxt(root/"blocks.csv", delimiter=",", skiprows=1)
    np.testing.assert_allclose(table[:, 3:], np.column_stack([counts, sums]), atol=1e-9)
    np.testing.assert_allclose([np.mean(gross)*10000, sums.sum()/counts.sum()],
                               [report["absolute_gross_bp"], report["delta_bp"]])
    for scenario in report["planning"]:
        n, run = scenario["blocks"], scenario["run"]
        z, size = sums[-n:], counts[-n:]
        draws = []
        for stage in (0, 1):
            rng = np.random.default_rng([27011, n, run, stage])
            starts = rng.integers(n-run+1, size=(50000, (12+run-1)//run))
            ix = np.column_stack([starts[:, k//run]+k % run for k in range(12)])
            den = size[ix].sum(1)
            raw = np.divide(z[ix].sum(1), den, out=np.full(50000, -np.inf), where=den > 0)
            draws.append(raw-z.sum()/size.sum())
        crit = np.partition(draws[0], 47499)[47499]
        test = draws[1]
        est = [crit, np.mean(test > crit), np.mean(test+10 > crit), crit-np.partition(test, 10000)[10000]]
        np.testing.assert_allclose(est, [scenario[k] for k in ("critical", "size", "power", "mde")],
                                   atol=1e-9)
    print("Reproduced", int(keep.sum()), "scheduled,", int(counts.sum()), "paired, six power scenarios")


if __name__ == "__main__":
    verify(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent)
