"""Run python verify_discovery.py in the extracted review directory. NumPy only."""
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import numpy as np


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def same(x, y):
    require(math.isclose(float(x), float(y), abs_tol=1e-7, rel_tol=1e-9), (x, y))


def audit(rows, bp):
    balance, free = 100., 0
    for key, sid, t, end, op, cl, qty, fee, cash in rows:
        require(free <= int(t) < int(end), key)
        free = int(end)
        entry = float(op)*float(qty)
        require(5 <= entry <= 30.000001 and entry+float(fee)/2 <= balance, key)
        same(entry*bp/10000, fee)
        balance += float(qty)*float(cl)-entry-float(fee)
        same(balance, cash)
    return balance-100


def adjust(p):
    out = [0.]*len(p)
    high = 0.
    for j, i in enumerate(sorted(range(len(p)), key=p.__getitem__)):
        high = max(high, p[i]*(len(p)-j))
        out[i] = min(high, 1.)
    return out


def verify(root):
    for name, expected in json.loads((root/"sha256.json").read_text()).items():
        path = (root/name).resolve()
        require(path.is_relative_to(root.resolve()), name)
        with path.open("rb") as f:
            require(hashlib.file_digest(f, "sha256").hexdigest() == expected, name)

    def table(name):
        with (root/name).open(encoding="utf-8-sig", newline="") as stream:
            return list(csv.DictReader(stream))

    pairs = table("pairs.csv")
    n = sum(int(x["n"]) for x in pairs)
    require(len(set(x["symbol"] for x in pairs)) == len(pairs) == 797, "symbols")
    for x in pairs:
        same(int(x["n"])+int(x["outside_common"]), x["candidates"])
    with np.load(root/"aggregate.npz") as f:
        sizes, sums = f["counts"].sum(1), f["sums"].sum(1)
        same(sizes.sum(), sum(int(x["classified"]) for x in pairs))
        for k, row in enumerate(table("market.csv")):
            same(row["n"], n)
            same(row["gross"], f["total"][0, k]/n)
            same(row["gross_delay10"], f["total"][1, k]/n)
            for c in (12, 22, 35, 44, 50, 80):
                same(row[f"net{c}"], float(row["gross"])-c)
        for j, row in enumerate(table("map.csv")):
            k = int(row["group"])
            same(row["matched"], sizes[k])
            same(row["gross"], sums[k, j % 9]/sizes[k])
        for row in table("excursions.csv"):
            same(sum(int(row[x]) for x in ["target_first", "stop_first", "ambiguous", "neither"]),
                 row["matched"])
    trades = defaultdict(list)
    with (root/"fills.csv").open() as stream:
        rows = csv.reader(stream)
        next(rows)
        for row in rows:
            trades[row[0]].append(row)
    with np.load(root/"daily.npz") as f:
        pnl = dict(zip(f["variants"], f["pnl"], strict=True))
    results = table("portfolios.csv")
    require(len(results) == len(pnl) == 924, "portfolios")
    for x in results:
        key = x["variant"]
        same(len(trades[key]), x["trades"])
        same(audit(trades[key], int(x["bp"])), x["net"])
        same(pnl[key].sum(), x["net"])
    tests = table("contrasts.csv")
    require(len(tests) == 1848, "contrasts")
    for x, corrected in zip(tests, adjust([float(t["p"]) for t in tests])):
        same(corrected, x["holm"])
        same((pnl[x["variant"]]-pnl.get(x["vs"], 0.)).mean(), x["mean"])
    print(len(pairs), "symbols", n, "matched", len(results), "portfolios",
          sum(map(len, trades.values())), "closures", len(tests), "Holm contrasts")
    print("Arithmetic and integrity only. No deployment approval.")


if __name__ == "__main__":
    verify(Path(__file__).resolve().parent)
