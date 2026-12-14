"""Standalone EXP-04.1 checksum and arithmetic recheck. Python 3.11+ and numpy."""
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def require(ok, message):
    if not ok:
        raise ValueError(message)


def integrity(root):
    manifest = json.loads((root/"sha256.json").read_text(encoding="utf8"))
    for name, digest in manifest.items():
        f = (root/name).resolve()
        require(f.is_relative_to(root.resolve()), name)
        with f.open("rb") as stream:
            require(hashlib.file_digest(stream, "sha256").hexdigest() == digest, name)


def check(row, entry, ids, x, limit, length):
    def equal(key, expected):
        observed = row[key]
        if expected is None:
            require(observed in (None, ""), key)
        else:
            require(math.isclose(float(observed), expected, rel_tol=1e-10, abs_tol=1e-8), key)

    present = ids >= 0
    complete = entry+length <= limit
    known = np.isfinite(x)
    require(not (known & ~(present & complete)).any(), "non-causal value")
    values = np.sort(x[known].astype("float64"))
    n = len(values)
    equal("grid", len(ids))
    equal("n", n)
    equal("absent", np.count_nonzero(~present))
    equal("censored", np.count_nonzero(present & ~complete))
    equal("unknown", np.count_nonzero(present & complete & ~known))
    equal("mean", values.mean() if n else None)
    equal("median", np.median(values) if n else None)
    m = math.floor(.01*n)
    equal("trim", values[m:n-m].mean() if n else None)
    for q in (1,5,95,99):
        equal(f"q{q:02}", np.percentile(values,q) if n else None)
    losses = np.abs(np.minimum(values, 0))
    total = losses.sum()
    equal("loss", total)
    for suffix, fraction in (("001",.001),("01",.01),("05",.05)):
        k = math.ceil(n*fraction)
        equal("k"+suffix, k)
        amount = losses[:k].sum()
        equal("loss"+suffix, amount)
        equal("share"+suffix, amount/total if total else None)
    last = np.full(int(ids.max())+2, -10**10, dtype=np.int64)
    mask = x < 0
    index = np.flatnonzero(mask)
    equal("negative", len(index))
    count = np.zeros_like(last)
    groups = peak = 0
    first_loss = 0.0
    for i in index:
        s = ids[i]
        if entry[i] >= last[s]:
            groups += 1
            first_loss -= float(x[i])
            count[s] = 0
        count[s] += 1
        peak = max(peak, count[s])
        last[s] = entry[i]+length
    equal("chain_max", peak)
    equal("chain_count", groups)
    equal("first_loss_mean", -first_loss/groups if groups else None)


def verify(root):
    integrity(root)
    names = ("random","volume","momentum","ridge","rmse","query","lambda")
    horizons = (5,15,30,60,120,240,480,1440,2880)
    with np.load(root/"decisions.npz", allow_pickle=False) as z:
        t, end, ids, y = [z[k] for k in ("entry","end","ids","y")]
    require(y.shape == (249312,7,9) and np.all(np.diff(t) == 3), "shape")
    require(len(np.unique(end)) == 29 and np.all(end >= t), "folds")
    seen = set()
    with (root/"summary.csv").open(encoding="utf8") as f:
        for row in csv.DictReader(f):
            j = names.index(row["method"])
            h = horizons.index(int(row["minutes"]))
            require(row["scope"] in ("full","all"), "scope")
            key = (row["scope"], j, h)
            require(key not in seen, "duplicate")
            seen.add(key)
            k = end < end[-1] if row["scope"] == "full" else slice(None)
            check(row,t[k],ids[k,j],y[k,j,h],end[k],horizons[h]//5)
    require(len(seen)==126,"incomplete summary")
    with (root/"verified.csv").open(encoding="utf8") as f:
        pairs = list(csv.DictReader(f))
    require(len(pairs) == len(set(p["symbol"] for p in pairs)) == 797, "symbols")
    require(sum(int(p["checks"]) for p in pairs) == (ids>=0).sum()*9, "coverage")
    print("Verified 126 summaries, 797 symbol records and checksums. Raw candle replay separate.")


if __name__ == "__main__":
    verify(Path(__file__).resolve().parent)
