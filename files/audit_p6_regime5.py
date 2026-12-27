"""Research only. See docs/specs/p6-regime5.md."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_p6_regimeroute as r

s = r.s
OUT = r.OUT/"five"
HARD = ["majors", "breadth", "risk", "rotation"]
TEST = HARD+["prob", "all"]


def correlation(a):
    a = a-a.mean(0)
    norm = np.linalg.norm(a, axis=0)
    valid = norm > 1e-12
    n = int(valid.sum())
    if n < 2:
        return np.nan
    total = (a[:, valid]/norm[valid]).sum(1)
    return (total @ total-n)/(n*(n-1))


def bits(c, turnover, btc, eth):
    # Exactly 181 completed closes, ending at the previous bar.
    assert len(c) == 181
    valid = np.isfinite(c).all(0)
    flags = np.full(8, np.nan)
    if valid[btc] and valid[eth]:
        p = np.log(c[:, [btc, eth]]).mean(1)
        flags[:2] = [p[-1] > p[0], p[-1]-p[-43] > p[-43]-p[-85]]
    if valid.sum() < 20:
        return flags
    v = c[:, valid]
    flags[2:4] = [(v[-1] > v[-180:].mean(0)).mean() > .5,
                  (v[-1] > v[-43]).mean() > .5]
    ret = np.diff(np.log(v), axis=0)
    rho = correlation(ret[-42:])
    if np.isfinite(rho):
        flags[4:6] = [np.median(ret[-42:].std(0)) > np.median(ret.std(0)), rho > .5]
    if valid[btc]:
        valid[[btc, eth]] = False
        flow = turnover[-84:, valid]
        flags[6:] = [(c[-1, valid]/c[-43, valid] > c[-1, btc]/c[-43, btc]).mean() > .5,
                     (flow[42:].sum(0) > flow[:42].sum(0)).mean() > .5]
    return flags


def prepare():
    blocks, market = s.load(min_bars=1)
    origin = s.a.START//4
    shape = (s.END-origin, len(s.a.NAMES))
    btc, = np.flatnonzero(s.a.NAMES == "BTCUSDT")
    eth, = np.flatnonzero(s.a.NAMES == "ETHUSDT")
    turnover = np.full(shape, np.nan)
    for sid, name in enumerate(s.a.NAMES):
        z = s.a.cut(np.load(s.b.ROOT/(name+".npy"), mmap_mode="r"))
        for part in np.split(z, np.flatnonzero(np.diff(z[:, 0]) != 1)+1):
            if len(part) < 4:
                continue
            part = part[int(-part[0, 0]) % 4:]
            part = part[:len(part)//4*4]
            ix = part[::4, 0].astype(int)//4-origin
            turnover[ix, sid] = (part[:, 4]*part[:, 5]).reshape(-1, 4).sum(1)
    parent = pd.read_csv(r.OUT/"paired.csv")
    OUT.mkdir(exist_ok=True)
    for seed in range(21):
        signs = np.random.default_rng(seed).choice([-1, 1], s.END)
        close = np.full(shape, np.nan)
        sums = np.zeros(s.END)
        counts = np.zeros(s.END)
        for sid, raw in blocks:
            bars = s.shuffle(raw, market, signs, seed, sid)
            ix = bars[:, 0].astype(int)
            close[ix-origin, sid] = bars[:, 4]
            sums[ix] += np.log(bars[:, 4]/bars[:, 1])
            counts[ix] += 1
        move = sums/np.maximum(counts, 1)
        rows = []
        for t in parent.loc[(parent.seed == seed) & (parent.metric == "net"), "t"]:
            j = t-origin
            f = bits(close[j-181:j], turnover[j-84:j], btc, eth)
            target = -1
            if t+42 <= s.END and (counts[t:t+42] >= 20).all():
                target = 2*int(move[t:t+6].sum() > 0)+int(move[t+6:t+42].sum() > 0)
            rows.append([t, target, *f])
        np.save(OUT/f"{seed}.npy", rows)
        print(seed, len(rows), flush=True)



def forecast(t, ts, y, flags, now):
    ok = (ts+42 < t) & (y >= 0) & np.isfinite(flags).all(1)
    idx = np.flatnonzero(ok)[::-1]
    _, pos = np.unique(ts[idx]//42, return_index=True)
    idx = idx[np.sort(pos)]
    if len(idx) < 20 or not np.isfinite(now).all():
        return None, None
    dist = (flags[idx] != now).sum(1)
    near = idx[np.argsort(dist, kind="stable")[:20]]

    def prob(j):
        return (np.bincount(y[j], minlength=4)+1)/(len(j)+4)
    return prob(near), prob(idx)


def choose(i, ts, y, f, sale, net):
    t = ts[i]
    past = (sale < t) & np.isfinite(net).all(1)
    default = np.eye(len(r.MODELS))[r.MODELS.index("joint")]
    pool = net[past].mean(0) if past.sum() >= 20 else default
    results = {}
    for j, key in enumerate(HARD):
        block = f[:, 2*j:2*j+2]
        sample = past & (block == block[i]).all(1)
        results[key] = net[sample].mean(0) if sample.sum() >= 20 else pool
    p, prior = forecast(t, ts, y, f, f[i])
    scores = [np.nan, np.nan, np.nan]
    results["prob"] = pool
    if p is not None:
        values = []
        for k in range(4):
            mask = past & (ts+42 < t) & (y == k)
            values.append((net[mask].sum(0)+20*pool)/(mask.sum()+20))
        results["prob"] = p @ np.array(values)
        scores[0] = p.max()
        if y[i] >= 0:
            scores[1:] = [np.sum((a-np.eye(4)[y[i]])**2) for a in (p, prior)]
    results["all"] = np.mean(list(results.values()), axis=0)
    picks = {key: int(v.argmax()) for key, v in results.items()}
    picks["pooled"] = int(pool.argmax())
    picks["probGate"] = picks["prob"]
    picks["Cgate"] = r.MODELS.index("C") if f[i, 0] == 1 else -1
    if scores[0] < .375:
        picks["all"] = picks["probGate"] = -1
    return picks, scores


def evaluate(seed, g):
    z = np.load(OUT/f"{seed}.npy")
    ts, y, flags = z[:, 0].astype(int), z[:, 1].astype(int), z[:, 2:]
    d = pd.read_csv(r.x.OUT/f"{seed}.csv")
    sale = d.groupby("t").sale.max()
    np.testing.assert_equal(ts, sale.index.to_numpy())
    base = g[g.metric == "net"]
    np.testing.assert_equal(ts, base.t.to_numpy())
    net = base[r.MODELS].to_numpy()
    choices, audit = [], []
    for i in range(len(ts)):
        picks, scores = choose(i, ts, y, flags, sale.to_numpy(), net)
        assert r.MODELS[picks["pooled"]] == base.default.iloc[i]
        choices.append(picks)
        audit.append(scores)
    index = pd.DataFrame(choices, index=ts)
    f = g.copy()
    a = f[r.MODELS].to_numpy()
    for key in index:
        selected = index.loc[f.t, key].to_numpy()
        v = a[np.arange(len(a)), selected]
        f[key] = np.where((selected < 0) & np.isfinite(v), 0., v)
        f[key+"_id"] = selected
    f[["confidence", "brier", "prior"]] = pd.DataFrame(audit, index=ts).loc[f.t].to_numpy()
    return f


def report(data):
    real = data[data.seed == 0]
    keys = r.MODELS+["pooled", "router"]+TEST+["probGate", "Cgate"]
    print(real.groupby("metric")[keys].mean().T.round(6))
    print(real.groupby("metric")[keys].sum().T.round(5))
    n = real[real.metric == "net"]
    b = n.dropna(subset=["brier"])
    print("Brier", len(b), b.brier.mean(), b.prior.mean())
    tests, months = [], []
    for metric in r.METRICS:
        g = data[(data.metric == metric) & data.pooled.notna()]
        a = g[g.seed == 0]
        print(metric, len(a))
        for key in ["all", "Cgate", "probGate"]:
            keep = a[key+"_id"] >= 0
            print(key, keep.sum(), a[key][keep].mean(), a.pooled[keep].mean(),
                  a.C[~keep].sum())
        if metric == "early":
            continue
        for key in TEST:
            diff = a[key]-a.pooled
            years = a.month//100
            months.append(diff.groupby(a.month).sum())
            null = (g[key]-g.pooled).groupby(g.seed).mean().loc[1:]
            assert len(null) == 20
            tests.append([metric, key, diff.mean(), diff[years != diff.groupby(years).sum().idxmax()].mean(),
                          diff.sort_values().iloc[:-5].mean(), (null < diff.mean()-1e-12).sum()])
    checks = pd.DataFrame(tests, columns="metric rule lift noYear no5 wins".split())
    checks["p"] = r.x.cr.q.adjusted(pd.concat(months, axis=1).fillna(0).to_numpy())
    print(checks.round(6).to_string(index=False))
    checks.to_csv(OUT/"checks.csv", index=False)
    real.groupby([real.month//100, "metric"])[keys].agg(["mean", "count"]).to_csv(OUT/"annual.csv")
    print("Refused", (n.all_id < 0).sum(), len(n))
    # Descriptive comparisons selected after viewing the primary table.
    g = data[(data.metric == "net") & data.rotation.notna()]
    a = g[g.seed == 0]
    print("rotation median, wins", a.rotation.median(), (a.rotation > 0).sum())
    for key in ["first", "C", "router", "P6A"]:
        diff = a.rotation-a[key]
        year = a.month//100
        means = (g.rotation-g[key]).groupby(g.seed).mean()
        print(key, diff.mean(), diff[year != diff.groupby(year).sum().idxmax()].mean(),
              diff.sort_values().iloc[:-5].mean(), (means.iloc[1:] < means.iloc[0]).sum())
    print("Previous BTC-only observation", real[real.regime.isin(["up", "pullback"])]
          .groupby("metric").C.agg(["sum", "count", "mean"]))


def run():
    parent = pd.read_csv(r.OUT/"paired.csv")
    data = pd.concat([evaluate(i, parent[parent.seed == i]) for i in range(21)], ignore_index=True)
    data.to_csv(OUT/"choices.csv", index=False)
    report(data)


if __name__ == "__main__":
    prepare()
    run()
