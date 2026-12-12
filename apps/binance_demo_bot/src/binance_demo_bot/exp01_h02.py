"""Offline common-support and fixed-capital EXP-01 horizon experiment."""
import hashlib
import io
import json
from pathlib import Path
import sqlite3
import zipfile

import numpy as np

HORIZONS = np.array([5, 15, 30, 60, 120, 240, 480, 1440, 2880])
STEP = 300000
DAY = 86400000


def matched(ts, opening, close):
    entries = np.flatnonzero(ts % 900000 == STEP)
    entries = entries[(entries >= 4) & (entries + 576 < len(ts))]
    entries = entries[ts[entries+576] - ts[entries-4] == 580*STEP]
    starts = entries[:, None, None] + np.arange(2)[None, :, None]
    ends = starts + HORIZONS // 5 - 1
    return entries, (close[ends] / opening[starts] - 1) * 10000


def replay(data, start, minutes, cost, delay=0, barrier=None):
    cash = peak = 100.
    stopped = unknown = False
    trades = []
    curve = []
    position = None
    entries = 0
    for i, row in enumerate(data):
        now = start + i*STEP
        if not stopped and position is None and now % 10800000 == (1+delay)*STEP:
            if np.isfinite(row[0]) and row[0] > 0:
                qty = np.floor(30 / row[0] * 100000) / 100000
                if qty * row[0] >= 5:
                    debit = qty * row[0]
                    fee = debit * cost / 20000
                    cash -= debit + fee
                    position = (i, row[0], qty, debit, fee)
                    entries += 1
        equity = cash
        if position is not None:
            begin, price, qty, debit, fee = position
            if not np.isfinite(row).all():
                unknown = True
                break
            exit_price = None
            if barrier:
                stop, target = price*.995, price*1.005
                if row[0] <= stop or row[0] >= target:
                    exit_price = row[0]
                elif row[2] <= stop and (barrier == "STOP" or row[1] < target):
                    exit_price = stop
                elif row[1] >= target:
                    exit_price = target
            if exit_price is None and i-begin+1 == minutes//5:
                exit_price = row[3]
            if exit_price is not None:
                cash += qty * exit_price - fee
                trades.append([start+begin*STEP, now+STEP, price, exit_price, qty, 2*fee, cash])
                position = None
                equity = cash
            else:
                equity = cash + qty * row[3]
            peak = max(peak, equity)
            stopped |= equity <= 99 or peak-equity >= 1
        if (now+STEP) % DAY == 0:
            curve.append(float(equity))
    return dict(entries=entries, equity=float(equity), stopped=bool(stopped),
                unknown=unknown or position is not None, trades=trades, curve=curve)


def load_pair(root, index, *, with_volume=False, with_flow=False):
    chunks = []
    for source, folder in (("archive","monthly"), ("daily","daily")):
        path = root / (source+"-index") / index.name
        if not path.exists():
            continue
        for key, size, _ in json.loads(path.read_text())["objects"]:
            h = hashlib.sha256(key.encode()).hexdigest()
            base = root / (folder+"-5m") / h[:2] / h
            blob = base.with_suffix(".zip").read_bytes()
            if len(blob) != size or hashlib.sha256(blob).hexdigest() != json.loads(base.with_suffix(".json").read_text())["sha256"]:
                raise ValueError(key)
            with zipfile.ZipFile(io.BytesIO(blob)) as archive:
                lines = archive.read(archive.namelist()[0]).splitlines()
            a = np.loadtxt(io.BytesIO(b"\n".join(dict.fromkeys(lines))), delimiter=",",
                           usecols=range(11 if with_flow else 9), ndmin=2)
            unit = np.where(a[:,0] >= 1e15, 1000, 1)
            a[:,0] /= unit
            t, op, hi, lo, cl, vol, end, quote, count = a[:,:9].T
            ok = ((t % STEP == 0) & (end == (t+STEP)*unit-1) & np.isfinite(a).all(axis=1)
                  & (lo > 0) & (lo <= np.minimum(op,cl)) & (hi >= np.maximum(op,cl))
                  & (vol >= 0) & (quote >= 0) & (count >= 0))
            if with_flow:
                chunks.append(a[ok][:, [0,1,2,3,4,7,10]])
            else:
                chunks.append(a[ok][:, [0,1,2,3,4,7]] if with_volume else a[ok,:5])
    if not chunks:
        return np.empty((0,7 if with_flow else 6 if with_volume else 5))
    bars = np.concatenate(chunks)
    if np.any(np.diff(bars[:,0]) <= 0):
        raise ValueError(index.name)
    return bars


def run(root):
    db = sqlite3.connect(root/"common-h02.sqlite")
    db.execute("create table if not exists pairs(symbol text primary key,n integer,sums blob)")
    db.execute("create table if not exists days(day integer primary key,n integer,sums blob)")
    for index in sorted((root/"daily-index").glob("*.json")):
        symbol = json.loads(index.read_text())["symbol"]
        if db.execute("select 1 from pairs where symbol=?", (symbol,)).fetchone():
            continue
        bars = load_pair(root, index)
        ts = bars[:,0].astype(np.int64)
        ids, gains = matched(ts, bars[:,1], bars[:,4])
        days, starts, counts = np.unique(ts[ids]//DAY, return_index=True, return_counts=True)
        if symbol == "BTCUSDT":
            np.save(root/"btc-h02.npy", bars)
        with db:
            db.execute("insert into pairs values(?,?,?)", (symbol,len(ids),gains.sum(axis=0).tobytes()))
            if not len(days):
                continue
            totals = np.add.reduceat(gains,starts,axis=0)
            for day, n, sums in zip(days.tolist(),counts.tolist(),totals):
                prior = db.execute("select n,sums from days where day=?", (day,)).fetchone()
                if prior:
                    n += prior[0]
                    sums += np.frombuffer(prior[1]).reshape(2,9)
                db.execute("insert or replace into days values(?,?,?)", (day,n,sums.tobytes()))
    db.close()


if __name__ == "__main__":
    run(Path(__file__).resolve().parents[2]/".runtime"/"exp01-economic")
