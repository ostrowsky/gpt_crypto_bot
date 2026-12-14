"""Recompute economic diagnostics from frozen walk-forward outputs and audit continuous ledgers."""
import csv
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import kurtosis, norm, skew
from exp01_rediscovery import DATA, OUT, COSTS, STEP, DAY, LIMIT, HORIZONS, digest
from exp01_h02 import replay

RANK = DATA/"h04-results"
CONT = DATA/"continuation"
METHODS = ["random", "volume", "momentum", "ridge", "rmse", "query", "lambda"]
NEXT = ["growth", "residual", "fall", "reverse", "random"]
START = int(np.datetime64("2019-11-01").astype(int))
DAYS = LIMIT-START


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(name, fields, rows):
    with (OUT/name).open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f)
        w.writerow(fields.split())
        w.writerows(rows)


def purge(last, cutoff):
    return last+192 < cutoff


def ledger(trades, cost, final):
    value, fees, free = 100., 0., 0
    for sid, begin, end, op, close, qty, fee, cash in trades:
        amount = op*qty
        if not (free <= begin < end and 5 <= amount <= 30.000001 and amount+fee/2 <= value):
            raise ValueError("timing or capital")
        if abs(fee-amount*cost/1e4) > 1e-8:
            raise ValueError("cost")
        fees += fee
        free = end
        value += qty*(close-op)-fee
        if abs(value-cash) > 1e-7:
            raise ValueError("balance")
    if not np.isfinite(value+final) or abs(value-final) > 1e-7:
        raise ValueError("terminal equity")
    return fees


def holm(p):
    idx = np.argsort(p)
    adj = np.empty(len(p))
    adj[idx] = np.minimum(1, np.maximum.accumulate(np.array(p)[idx]*np.arange(len(p), 0, -1)))
    return adj


def maxdd(equity):
    top = np.maximum.accumulate(equity)
    return np.max((top-equity)/top)


def walk():
    folds = read(DATA/"walk-forward.json")["folds"]
    agg = np.zeros((12, 4, 9, 2))
    per_fold = []
    hashes = {}
    offset = START*96
    for fold in folds:
        k = fold["fold"]
        path = RANK/str(k)
        meta = read(path/"done.json")
        test = path/"test.npz"
        if meta["fold"] != fold or meta["sha256"] != digest(test):
            raise ValueError(test)
        for field, cutoff in [("train_max", "tune_from"), ("validation_max", "test_from")]:
            if not purge(meta[field], int(np.datetime64(fold[cutoff][:10]).astype(int))*96):
                raise ValueError("purge")
        second = CONT/f"{k}.npz"
        hashes[str(k)] = [meta["sha256"], digest(second)]
        with np.load(test) as f, np.load(second) as g:
            if int(f["start"]) != offset or int(g["start"]) != offset:
                raise ValueError("calendar")
            a = f["gain"]
            r = g["returns"]
            if len(a) != len(r):
                raise ValueError("different windows")
            offset += len(a)
            for j, name in enumerate(METHODS+NEXT):
                if j == 11:
                    name = "random_residual_pool"
                for col, size in enumerate([1, 3, 5, 10] if j < 7 else [1]):
                    arr = a[:, j, col] if j < 7 else r[:, j-7]
                    n = np.isfinite(arr).sum(0)
                    sums = np.nansum(arr, axis=0, dtype=float)
                    agg[j, col, :, 0] += n
                    agg[j, col, :, 1] += sums
                    for h, count, total in zip(HORIZONS, n, sums):
                        per_fold.append([k, fold["full_calendar_fold"], name, size, h, count,
                                         len(arr)-count, total/count if count else None])
    if offset != LIMIT*96:
        raise ValueError("tail")
    rows = []
    for j, name in enumerate(METHODS+NEXT):
        if j == 11:
            name = "random_residual_pool"
        for col, size in enumerate([1, 3, 5, 10] if j < 7 else [1]):
            for h, (n, total) in zip(HORIZONS, agg[j, col]):
                gross = total/n
                rows.append([name, size, h, int(n), DAYS*96-int(n), gross, *(gross-c for c in COSTS)])
    write("ranking.csv", "method K minutes n unknown gross net12 net22 net35 net44 net50 net80", rows)
    write("folds.csv", "fold full method K minutes n unknown gross", per_fold)
    with (RANK/"basket.csv").open() as f:
        ref = list(csv.DictReader(f))
    for row, old in zip(rows[:252], ref, strict=True):
        if row[3] != int(old["observed"]) or abs(row[5]-float(old["gross_bps"])) > .01:
            raise ValueError((row, old))
    (OUT/"fold-hashes.json").write_text(json.dumps(hashes))
    print("folds", len(folds), "rows", len(rows), flush=True)


def btc():
    source = read(DATA/"btc-replay.json")
    bars = np.load(DATA/"btc-h02.npy", mmap_mode="r")
    t = bars[:, 0].astype(np.int64)//STEP-START*288
    ok = (t >= 0) & (t < DAYS*288)
    a = np.full((DAYS*288, 4), np.nan)
    a[t[ok]] = bars[ok, 1:5]
    for key, old in source.items():
        delay, cost, label = key.split("/")
        barrier = label if not label.isdigit() else None
        # A stopped and flat account has constant subsequent equity.
        end = (int(old["trades"][-1][1])//DAY-START+2)*288
        r = replay(a[:end], START*DAY, 15 if barrier else int(label),
                   int(cost), int(delay), barrier)
        if not r["stopped"] or r["unknown"] or r["trades"] != old["trades"]:
            raise ValueError(key)
        r["curve"] += [r["equity"]]*(DAYS-len(r["curve"]))
        np.testing.assert_allclose(r["curve"], old["curve"], atol=1e-9, rtol=0)
        r["trades"] = [[-1, t//STEP, e//STEP, *rest] for t, e, *rest in r["trades"]]
        yield "BTC/"+key, int(cost), int(delay), r


def series():
    yield from btc()
    for method in METHODS:
        obj = read(RANK/(method+"-portfolio.json"))["main"]
        for key, row in obj.items():
            yield f"H04/{method}/{key}", int(key.split("/")[0]), 0, row
    for method in NEXT:
        obj = read(CONT/(method+".json"))["results"]
        if method != "random":
            obj.update({"path"+k: v for k, v in read(CONT/(method+"-path.json")).items()})
        for key, row in obj.items():
            yield f"next/{method}/{key}", int(key.split("/")[-1]), 0, row


def portfolio():
    curve, rows, transactions, refs, ratios = {}, [], [], [], []
    dates = np.datetime64("2019-11-01")+np.arange(DAYS)
    quarter = dates.astype("datetime64[M]").astype(int)//3
    quarters = np.unique(quarter)[1:-1]
    for key, cost, delay, obj in series():
        v = np.r_[100., obj["curve"]]
        trades = obj["trades"]
        if obj["unknown"] or len(v) != DAYS+1 or not np.isfinite(v).all():
            raise ValueError(key)
        fee = ledger(trades, cost, v[-1])
        if abs(v[-1]-100-obj.get("net", v[-1]-100)) > 1e-7:
            raise ValueError("reported net")
        transactions.extend([[key, *t] for t in trades])
        ret = np.diff(v)/v[:-1]
        daily = np.diff(v)
        curve[key] = daily
        profits = np.diff([100]+[x[-1] for x in trades])
        negative = -profits[profits < 0].sum()
        pf = profits[profits > 0].sum()/negative if negative else None
        sd = ret.std()
        sr = ret.mean()/sd if sd else 0.
        down = np.sqrt(np.mean(np.minimum(ret, 0)**2))
        ratios.append((sr, skew(ret) if sd else 0, kurtosis(ret, fisher=False) if sd else 3))
        positive = sum(daily[quarter == q].sum() > 0 for q in quarters)
        refs.append(f"BTC/{delay}/{cost}/STOP")
        rows.append([key, cost, len(trades), obj.get("missing", 0), int(obj["stopped"]), fee,
                     v[-1]-100, daily.mean(), maxdd(v), pf, sr*np.sqrt(365) if sd else None,
                     ret.mean()/down*np.sqrt(365) if down else None, positive, len(quarters),
                     max([0., *profits]), np.count_nonzero(daily)])
    if len(rows) != 924 or len(curve) != 924:
        raise ValueError(len(rows))
    n = len(rows)
    hurdle = np.std(np.array(ratios)[:, 0])*(
        .422784*norm.ppf(1-1/n)+.577216*norm.ppf(1-1/(n*np.e)))
    for row, (sr, sk, ku) in zip(rows, ratios):
        var = 1-sk*sr+(ku-1)*sr**2/4
        row.append(norm.cdf((sr-hurdle)*np.sqrt((DAYS-1)/var)) if var > 0 and row[-1] else None)
    write("portfolios.csv", "variant bp trades missing stopped fees net daily dd pf sharpe sortino "
          "profitable_q full_q best_trade active_days dsr_proxy", rows)
    write("fills.csv", "variant sid open_tick end_tick entry exit quantity costs balance", transactions)
    changes = np.stack(list(curve.values()))
    np.savez_compressed(OUT/"daily.npz", variants=list(curve), pnl=changes)
    x = np.stack([changes, changes-np.stack([curve[r] for r in refs])], 1).reshape(2*n, DAYS)
    means = x.mean(1)
    active = np.flatnonzero(np.any(x != 0, axis=0))
    rng = np.random.default_rng(27011)
    counts = np.empty((10000, len(active)), dtype=np.int16)
    for i in range(0, 10000, 100):
        start = rng.integers(DAYS, size=(100, (DAYS+13)//14, 1))
        ids = ((start+np.arange(14)) % DAYS).reshape(100, -1)[:, :DAYS]
        counts[i:i+100] = [np.bincount(z, minlength=DAYS)[active] for z in ids]
    out = []
    for idx in np.array_split(np.arange(2*n), 32):
        sub = x[idx][:, active]
        loc = np.any(sub != 0, 0)
        b = counts[:, loc] @ sub[:, loc].T/DAYS
        lo, hi = np.quantile(b, [.025, .975], axis=0)
        p = (1+(b >= 2*means[idx]-1e-14).sum(0))/10001
        for j, lower, upper, prob in zip(idx, lo, hi, p):
            out.append([rows[j//2][0], refs[j//2] if j % 2 else "CASH", means[j], lower, upper, prob])
    adj = holm([r[-1] for r in out])
    write("contrasts.csv", "variant vs mean low95 high95 p holm", [r+[v] for r, v in zip(out, adj)])
    print("portfolios", n, "trades", len(transactions), "minimum Holm", min(adj), flush=True)


if __name__ == "__main__":
    walk()
    portfolio()
