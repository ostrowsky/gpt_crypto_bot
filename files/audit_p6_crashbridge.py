"""Offline only. See docs/specs/p6-crashbridge.md."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_p6_exitprobe as x

s = x.s
START, END = s.a.START, s.a.END
OUT = x.OUT/"crashbridge"
DAY = 24


def hours(stamp):
    return int(np.datetime64(stamp, "m").astype(int))


def universe(blocks):
    n = (END-START)//24
    turn = np.full((n, 659), np.nan)
    first = np.full(659, n)
    for sid, z in blocks:
        first[sid] = min(first[sid], int(z[0, 0]-START)//24)
        z = z[int(-z[0, 0]) % 24:]
        z = z[:len(z)//24*24]
        if len(z):
            rows = (z[::24, 0].astype(int)-START)//24
            turn[rows, sid] = (z[:, 4]*z[:, 5]).reshape(-1, 24).sum(1)
    order = []
    for day in range(n):
        hist = turn[max(day-30, 0):day]
        valid = (first <= day-60) & np.isfinite(hist[-2:]).all(0) & (np.isfinite(hist).sum(0) >= 20)
        ids = np.flatnonzero(valid)
        scores = np.nanmedian(hist[:, ids], axis=0) if len(ids) else []
        order.append(ids[np.argsort(-np.asarray(scores), kind="stable")[:100]])
    return order


def load():
    blocks = []
    total = np.zeros(END-START)
    counts = total.copy()
    for sid, sym in enumerate(s.a.NAMES):
        z = s.a.cut(np.load(s.b.ROOT/(sym+".npy"), mmap_mode="r"))
        if not len(z):
            continue
        for part in np.split(z, np.flatnonzero(np.diff(z[:, 0]) != 1)+1):
            blocks.append((sid, part))
            ix = part[:, 0].astype(int)-START
            total[ix] += np.log(part[:, 4]/part[:, 1])
            counts[ix] += 1
    return blocks, total/np.maximum(counts, 1), universe(blocks)


def prices(blocks, market, seed):
    rng = np.random.default_rng(seed)
    common = market*rng.choice([-1, 1], len(market))-np.log(np.cosh(market))
    px = np.full((len(market), 659), np.nan)
    close = np.full_like(px, np.nan)
    for sid, z in blocks:
        ix = z[:, 0].astype(int)-START
        o, c = z[:, 1], z[:, 4]
        if seed:
            d = np.log(c/o)-market[ix]
            y = common[ix]+d*rng.choice([-1, 1], len(d))-np.log(np.cosh(d))
            c = o[0]*np.exp(y.cumsum())
            o = np.r_[o[0], c[:-1]]
        px[ix, sid], close[ix, sid] = o, c
    return px, close


def detect(close, uni):
    out = []
    for day, ids in enumerate(uni):
        if len(ids) < 50:
            continue
        ix = np.arange(day*24, day*24+24)
        ret = np.log(close[ix[:, None], ids]/close[ix[:, None]-4, ids])
        n = np.isfinite(ret).sum(1)
        valid = (n >= 50) & (2*(ret <= -.10).sum(1) >= n)
        for i in ix[valid]:
            buy = int(i+2)
            if buy < len(close) and (not out or buy >= out[-1][0]+25):
                out.append((buy, ids))
    return out


def event(px, t, ids):
    def gross(start, hold):
        if start+hold >= len(px):
            return np.full(len(ids), np.nan)
        return px[start+hold, ids]/px[start, ids]

    raw = np.stack([gross(t, 24), gross(t, 72), gross(t+1, 24), gross(t+2, 24),
                    *(gross(t+24*k, 24) for k in [2, 4, 7, 10, 14])])
    valid = np.isfinite(raw).all(0)
    n = valid.sum()
    if n < 50:
        return None
    a = raw[:, valid].mean(1)
    return [t, len(ids), n, a[0]-.003-1, a[1]-1.003, a[2]-1.003, a[3]-1.003,
            a[4:].mean()-1.003, a[0]-a[4:].mean()]


def study(px, events, label):
    rows = [event(px, t, ids) for t, ids in events]
    cols = "t candidates n net h72 delay1 delay2 later excess".split()
    f = pd.DataFrame([r for r in rows if r], columns=cols)
    f["month"] = pd.to_datetime(f.t+START, unit="h").dt.strftime("%Y%m").astype(int)
    f.to_csv(OUT/f"{label}.csv", index=False)
    print(label, len(events), len(f), f.net.mean(), f.excess.mean(), flush=True)
    return f


def read(root, suffix=""):
    path = Path(root)/("CRASH_HOLD"+suffix+".json")
    return json.loads(path.read_text(encoding="utf8"))["result"]


def run(root):
    OUT.mkdir(exist_ok=True)
    events = read(root)["list"]
    blocks, market, uni = load()
    times = [hours(r["at"])-START*60 for r in events]
    for seed in range(21):
        px, close = prices(blocks, market, seed)
        if seed == 0:
            study(px, [((t+59)//60, uni[(t-30)//1440]) for t in times], "claude")
        study(px, detect(close, uni), seed)
        del px, close



def limits(f):
    a = f.groupby("month")[["net", "excess"]].sum()
    n = f.groupby("month").size().to_numpy()
    ix = np.random.default_rng(347).integers(len(n), size=(20000, len(n)))
    means = a.to_numpy()[ix].sum(1)/n[ix].sum(1)[:, None]
    return np.quantile(means, [.1, .9], axis=0)


def regime(t, buys):
    last = np.searchsorted(buys, t, side="right")-1
    lag = np.where(last >= 0, t-buys[last], np.inf)
    return np.select([lag < 1440, lag < 7*1440], ["day", "week"], default="outside"), last


def bridge(buys):
    d = pd.read_csv(x.OUT/"0.csv")
    rows = []
    for stream, weights in x.weights(d):
        w = weights.to_numpy()
        for t, ix in d.groupby("t").indices.items():
            minute = t*240
            if hours("2023-01-01") <= minute < hours("2023-03-08"):
                continue
            values = d.loc[ix, ["net", "early", "hit"]].to_numpy()
            rows.append([stream, minute, *(w[ix] @ values)])
    f = pd.DataFrame(rows, columns="stream minute net early hit".split())
    f["phase"], f["crash"] = regime(f.minute.to_numpy(), buys)
    f.to_csv(OUT/"bridge.csv", index=False)
    keys = ["net", "early", "hit"]
    inside = f[f.phase != "outside"].groupby(["stream", "phase", "crash"])[keys].mean()
    print(inside.groupby(["stream", "phase"]).agg(["count", "mean"]).to_string())
    print(f[f.phase == "outside"].groupby("stream")[keys].agg(["count", "mean"]).to_string())
    print(f.groupby(["stream", "phase"]).size())


def report(root):
    look = pd.DataFrame(read(root, "_LOOK")["list"])
    print("Claude rounded list", look[["basket", "third"]].agg(["mean", "median"]))
    print("omit best", look.drop(look.basket.idxmax())[["basket", "third"]].mean())
    buys = np.array([hours(r["at"]) for r in read(root)["list"]])
    bridge(buys)
    frames = [pd.read_csv(OUT/f"{i}.csv") for i in range(21)]
    nulls = np.array([[len(f), f.net.mean(), f.excess.mean()] for f in frames[1:]])
    print("nulls min median max", np.quantile(nulls, [0, .5, 1], axis=0))
    print("wins", (nulls[:, 2] < frames[0].excess.mean()).sum())
    print("diagnostic median wins", sum(f.excess.median() < frames[0].excess.median()
                                       for f in frames[1:]))
    for name, f in [("Claude", pd.read_csv(OUT/"claude.csv")), ("Hourly", frames[0])]:
        print(name, len(f), f.month.nunique(), f.n.sum(), f.candidates.sum())
        print(f.mean(), "bounds", limits(f))
        print("median, wins, worst, no2, no21", f.net.median(), (f.net > 0).sum(),
              f.net.min(), f.net.sort_values().iloc[:-2].mean(), f.net[f.month//100 != 2021].mean())
        print(f.groupby(f.month//100).net.agg(["count", "mean"]))
        if name == "Claude":
            print("missing", [str(np.datetime64(int(b), "m")) for b in buys
                              if (b+59)//60-START not in set(f.t)])


def sensitivity(root):
    """Post-hoc: separate missing control points from missing trade outcomes."""
    blocks, market, uni = load()
    px, close = prices(blocks, market, 0)
    times = [hours(r["at"])-START*60 for r in read(root)["list"]]
    frozen = [((t+59)//60, uni[(t-30)//1440]) for t in times]
    detected = detect(close, uni)
    print("same episode within six hours", sum(any(abs(t-j) <= 6 for j, _ in detected)
                                                for t, _ in frozen))
    for events in (frozen, detected):
        rows = []
        for t, ids in events:
            if t+24 >= len(px):
                continue
            gross = px[t+24, ids]/px[t, ids]
            valid = np.isfinite(gross)
            if event(px, t, ids) is None:
                print("unpaired", t, len(ids), valid.sum())
            if valid.sum() >= 50:
                rows.append([np.mean(gross[valid])-1.003,
                             np.nan_to_num(gross).mean()-1.003])
        print("24h only and stress zero recovery", len(rows), np.mean(rows, axis=0))


if __name__ == "__main__":
    run(sys.argv[1])
    report(sys.argv[1])
    sensitivity(sys.argv[1])
