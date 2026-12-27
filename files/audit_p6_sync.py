"""Offline only. See docs/specs/p6-sync.md."""
import sys
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_p6_pre24 as a

b = a.b
OUT = a.ROOT / "sync"
END = a.END // 4


def load(min_bars=367):
    blocks = []
    sums = np.zeros(END)
    counts = sums.copy()
    hours = {}
    for sid, name in enumerate(a.NAMES):
        z = a.cut(np.load(b.ROOT / (name+".npy"), mmap_mode="r"))
        if not len(z):
            continue
        hours[name] = len(z)
        for part in np.split(z, np.flatnonzero(np.diff(z[:, 0]) != 1)+1):
            part = part[int(-part[0, 0]) % 4:]
            if len(part) < 4:
                continue
            t, o, h, l, c, _ = part[:len(part)//4*4].T
            bars = np.column_stack((t[::4]/4, o[::4], h.reshape(-1, 4).max(1),
                                    l.reshape(-1, 4).min(1), c[3::4]))
            ix = bars[:, 0].astype(int)
            sums[ix] += np.log(bars[:, 4]/bars[:, 1])
            counts[ix] += 1
            if len(bars) >= min_bars:
                blocks.append((sid, bars))
    print(len(hours), sum(hours.values()), len(set(s for s, _ in blocks)),
          pd.Timestamp(int(np.flatnonzero(counts)[0])*4, unit="h"))
    return blocks, sums/np.maximum(counts, 1)


def shuffle(bars, market, signs, seed, sid):
    if not seed:
        return bars
    t, o, h, l, c = bars.T
    ix = t.astype(int)
    m = market[ix]
    r = np.log(c/o)
    d = r-m
    rng = np.random.default_rng([seed, sid, int(t[0])])
    y = m*signs[ix]+d*rng.choice([-1, 1], len(t))-np.log(np.cosh(m))-np.log(np.cosh(d))
    close = o[0]*np.exp(y.cumsum())
    op = np.r_[o[0], close[:-1]]
    up, down = h/np.maximum(c, o), np.minimum(c, o)/l
    flip = (r < 0) != (y < 0)
    return np.column_stack((t, op, np.maximum(op, close)*np.where(flip, down, up),
                            np.minimum(op, close)/np.where(flip, up, down), close))


def onset(c, i):
    j = i-42+c[i-42:i].argmin()
    return next((k-i for k in range(j+1, i) if c[k] > c[k-6:k].max()), 0)


def ordinary(p, i):
    sid, start, o, c, sd, atr = p
    v = b.live.track(start+i, o[i], sd[i-1], atr[i-1])
    for j in range(i+1, len(c)):
        prior = c[j-9:j-3].min() if v["phase"] == "structure" else 0
        if b.live.exit_due(v, start+j, c[j-1], atr[j-1], prior, True):
            return o[j]/o[i]*b.FEE-1
    return np.nan


def clock(group):
    n = min(len(p[2])-i for p, i, *_ in group)
    for k in range(n-1):
        if 2*sum(p[3][i+k] > p[2][i] for p, i, *_ in group) < len(group):
            return k+1
    return None


def simulate(blocks, market, seed):
    signs = np.random.default_rng(seed).choice([-1, 1], END)
    groups = defaultdict(list)
    pool = []
    for sid, raw in blocks:
        bars = shuffle(raw, market, signs, seed, sid)
        t, o, h, l, c = bars.T
        start = int(t[0])
        sd, trades = b.tracks(bars, True)
        if not np.isfinite(sd[:-1]).any():
            continue
        atr = b.live.features(t, h, l, c)[1]
        p = sid, start, o, c, sd, atr
        pool.append(p)
        if not trades:
            continue
        w = np.flatnonzero(np.isfinite(sd))[0]
        legs, bound = b.swings(c[w:], sd[w:])
        labels = {}
        for lo, top, third in legs:
            bottom, peak = c[w+lo], c[w+top]
            for i in range(w+lo+1, min(len(c), w+third+2)):
                if bottom <= o[i] <= bottom*(peak/bottom)**(1/3):
                    labels[i] = w+top+1, bottom+.8*(peak-bottom)
        past = []
        for entry, sale in sorted(trades.items()):
            i = entry//4
            past = [k for k in past if i-k < 42]+[i]
            groups[start+i].append((p, i, sale//4, past[0]-i, onset(c, i),
                                    i <= w+1+bound, labels.get(i)))
    rows = []
    events = sorted(t for t in groups if len(groups[t]) >= 10)
    print(seed, len(events), sum(len(groups[t]) for t in events), flush=True)
    for t in events:
        group = groups[t]
        ids = {p[0] for p, *_ in group}
        assert len(ids) == len(group)
        delay = clock(group)
        peers = [(p, t-p[1]) for p in pool if p[0] not in ids and
                 0 < t-p[1] < len(p[2]) and np.isfinite(p[4][t-p[1]-1])]
        returns = [ordinary(p, i) for p, i in peers]
        base = np.nanmean(returns) if np.isfinite(returns).any() else np.nan
        bench = [p[2][i+delay]/p[2][i]*b.FEE-1 for p, i in peers
                 if delay and i+delay < len(p[2])]
        for p, i, x, lead, price, known, label in group:
            sid, start, o, c, *_ = p
            for mode, j, ref in [('solo', x, base), ('group', i+delay if delay else len(o),
                                                    np.mean(bench) if bench else np.nan)]:
                net = o[j]/o[i]*b.FEE-1 if j < len(o) else np.nan
                hit = bool(label and abs(j-label[0]) <= 6 and net > 0 and o[j] >= label[1])
                rows.append((t, sid, lead, price, mode, start+j, net, ref,
                             int(bool(label)) if known else np.nan,
                             int(hit) if known and np.isfinite(net) else np.nan))
    tmp = OUT/f"{seed}.tmp"
    pd.DataFrame(rows, columns="t sid lead price mode sale net ref early hit".split()).to_csv(
        tmp, index=False)
    tmp.replace(OUT/f"{seed}.csv")


def run(first, step):
    OUT.mkdir(parents=True, exist_ok=True)
    blocks, market = load()
    for seed in range(first, 21, step):
        simulate(blocks, market, seed)



def portfolio(picks, px):
    cash, high, dd = 1., 1., 0.
    held = {}
    taken = hits = written = 0
    for t in range(min(picks), END):
        for sid, (sale, qty, last, seen) in list(held.items()):
            value = px[t-a.START//4, sid]
            if not np.isfinite(value):
                if t-seen >= 42:
                    written += 1
                    del held[sid]
            elif t >= sale or seen < t-1:
                cash += qty*value*(1-b.COST)
                del held[sid]
            else:
                held[sid] = sale, qty, value, t
        nav = cash+sum(q*p for _, q, p, _ in held.values())
        for r in picks.get(t, ()):
            cost = min(cash, nav/20)
            if r.sid in held or len(held) >= 20 or cost <= 1e-10:
                continue
            price = px[t-a.START//4, r.sid]
            assert price > 0
            held[r.sid] = r.sale, cost/(price*(1+b.COST)), price, t
            cash -= cost
            taken += 1
            hits += int(r.hit == 1)
            nav -= cost*b.COST/(1+b.COST)
        high = max(high, nav)
        dd = min(dd, nav/high-1)
    return taken, hits, nav, dd, written, len(held)


def scores(g):
    first = g.lead.rank()
    price = g.price.rank()
    return dict(random=first*0, first=first, last=-first, price=price, joint=first+price)


def weights(score):
    cut = np.partition(score, 1)[1]
    return ((score < cut)*1. + (score == cut)*(2-(score < cut).sum())/(score == cut).sum())/2


def evaluate(seed, blocks, market):
    d = pd.read_csv(OUT/f"{seed}.csv")
    signs = np.random.default_rng(seed).choice([-1, 1], END)
    px = np.full((END-a.START//4, 659), np.nan)
    for sid, raw in blocks:
        bars = shuffle(raw, market, signs, seed, sid)
        px[bars[:, 0].astype(int)-a.START//4, sid] = bars[:, 1]
    rows, books = [], []
    for mode, frame in d.groupby("mode"):
        portfolios = defaultdict(dict)
        days = set()
        for t, g in frame.groupby("t"):
            t = int(t)
            if mode == "group" and g.net.isna().all():
                # No complete group clock. Liquidate after observing the first gap.
                g = g.assign(sale=g.sale.min()+1)
            lottery = np.random.default_rng([77, t]).random(len(g))
            values = g[["net", "early", "hit"]].to_numpy()
            for name, rank in scores(g).items():
                score = rank.to_numpy()
                if t//6 not in days:
                    ix = np.lexsort((lottery, score))[:2]
                    portfolios[name][t] = list(g.iloc[ix].itertuples())
                net, early, hit = weights(score) @ values
                rows.append((mode, name, t, net, early, hit, net-g.ref.iloc[0],
                             net-values[:, 0].mean(), len(g)))
            days.add(t//6)
        for name, picks in portfolios.items():
            books.append((seed, mode, name, *portfolio(picks, px)))
    f = pd.DataFrame(rows, columns="mode name t net early hit excess delta size".split())
    f["month"] = pd.to_datetime(f.t*4, unit="h").dt.strftime("%Y%m").astype(int)
    f.to_csv(OUT/f"events{seed}.csv", index=False)
    return books


def stats(g, col):
    h = g.dropna(subset=[col])
    x = h[col]
    monthly = h.groupby("month")[col].agg(["sum", "count"]).to_numpy()
    boot = np.random.default_rng(71).integers(len(monthly), size=(10000, len(monthly)))
    prob = (monthly[boot, 0].sum(axis=1) > 0).mean()
    year = h.month//100
    best = x.groupby(year).sum().idxmax()
    return [x.mean(), prob, x[year != best].mean(), x.sort_values().iloc[:-5].mean()]


def validate(raw, events):
    sizes = raw.groupby(["t", "mode"]).size()
    assert (sizes >= 10).all() and sizes.unstack().notna().all().all()
    assert raw.groupby(["t", "sid"]).size().eq(2).all()
    assert not raw.duplicated(["t", "mode", "sid"]).any()
    assert not events.duplicated(["t", "mode", "name"]).any()
    assert events.groupby(["t", "mode"]).size().eq(5).all()
    assert events.groupby(["t", "mode"])["size"].sum().equals(sizes*5)


def report():
    groups = []
    for s in range(21):
        f = pd.read_csv(OUT/f"events{s}.csv")
        validate(pd.read_csv(OUT/f"{s}.csv"), f)
        groups.append(f.assign(seed=s))
    data = pd.concat(groups, ignore_index=True)
    print(data.groupby("seed").t.nunique().to_list())
    paired = data.pivot(index=["seed", "name", "t"], columns="mode", values=["net", "hit"])
    diff = paired.xs("group", axis=1, level=1)-paired.xs("solo", axis=1, level=1)
    print(diff.loc[0].groupby("name").agg(["count", "mean"]))
    for (mode, name), g in data.groupby(["mode", "name"]):
        actual = g[g.seed == 0]
        row = [len(actual), actual.net.count(), actual.hit.count(), actual.net.mean(),
               actual.net.median(), actual.early.mean(), actual.hit.mean()]
        for col in ["excess", "delta"]:
            if name == "random" and col == "delta":
                row.extend([0]*5)
                continue
            result = stats(actual, col)
            row.extend(result+[sum(g[g.seed > 0].groupby("seed")[col].mean() < result[0])])
        means = g.groupby("seed")[["net", "early", "hit"]].mean()
        print(mode, name, *np.round(row, 5), (means.iloc[1:] < means.iloc[0]).sum().tolist())
    books = pd.read_csv(OUT/"books.csv")
    for key, g in books.groupby(["mode", "name"]):
        print(key, np.round(g.iloc[0, 3:].to_numpy(float), 5), sum(g.nav < g.nav.iloc[0]))


def finish():
    blocks, market = load()
    rows = []
    for seed in range(21):
        rows.extend(evaluate(seed, blocks, market))
    pd.DataFrame(rows, columns="seed mode name entries hits nav dd written open".split()).to_csv(
        OUT/"books.csv", index=False)
    report()



def sensitivity():
    """Replay alternative tie lotteries only on the original sample."""
    blocks, _ = load()
    px = np.full((END-a.START//4, 659), np.nan)
    for sid, bars in blocks:
        px[bars[:, 0].astype(int)-a.START//4, sid] = bars[:, 1]
    d = pd.read_csv(OUT/"0.csv")
    pool = {}
    for t, g in d[d["mode"] == "solo"].groupby("t"):
        pool.setdefault(t//6, (t, list(g.itertuples()), g.lead.to_numpy()))
    rows = []
    for seed in range(100):
        rng = np.random.default_rng([808, seed])
        first, random = {}, {}
        for t, batch, rank in pool.values():
            lottery = rng.random(len(batch))
            first[t] = [batch[i] for i in np.lexsort((lottery, rank))[:2]]
            random[t] = [batch[i] for i in lottery.argsort()[:2]]
        rows.append([portfolio(first, px)[2], portfolio(random, px)[2]])
    x = np.array(rows)
    print(np.quantile(x, [.1, .5, .9], axis=0), (x[:, 0] > x[:, 1]).sum(),
          (x[:, 0] > 1).sum())


if __name__ == "__main__":
    run(0, 1)
    finish()
