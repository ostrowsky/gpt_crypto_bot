"""Offline BTC regime test. See docs/specs/p6-regimeroute.md."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_p6_exitprobe as x

s = x.s
OUT = x.OUT/"regimeroute"
MODELS = ["P6A", "first", "price", "joint", "C"]
METRICS = ["net", "early", "hit"]


def state(close, t):
    if t < 181 or not np.isfinite(close[t-181:t]).all():
        return "missing"
    long = close[t-1] > close[t-181]
    short = close[t-1] > close[t-43]
    return ("up" if short else "pullback") if long else ("recovery" if short else "down")


def select(t, current, states, sales, net):
    past = (sales < t) & np.isfinite(net).all(axis=1)
    local = past & (states == current)
    pooled = int(net[past].mean(0).argmax()) if past.sum() >= 20 else MODELS.index("joint")
    use = current != "missing" and local.sum() >= 20
    return pooled, int(net[local].mean(0).argmax()) if use else pooled, use


def replay(seed, btc, blocks, market):
    close = np.full(s.END, np.nan)
    signs = np.random.default_rng(seed).choice([-1, 1], s.END)
    for sid, raw in blocks:
        if sid == btc:
            bars = s.shuffle(raw, market, signs, seed, sid)
            close[bars[:, 0].astype(int)] = bars[:, 4]
    d = pd.read_csv(x.OUT/f"{seed}.csv")
    ranks = d.groupby("t")[["lead", "price"]].rank()
    joint = ranks.lead+ranks.price
    corr = d.groupby("t").corrScore.rank(ascending=False)
    scores = np.column_stack([joint*0, ranks.lead, ranks.price, joint, joint+corr])
    outcomes = d[METRICS].to_numpy()
    sold = d.sale.to_numpy()
    ts, states, sales, vals = [], [], [], []
    for t, idx in d.groupby("t").indices.items():
        ts.append(t)
        states.append(state(close, t))
        sales.append(sold[idx].max())
        vals.append(np.array([s.weights(v) for v in scores[idx].T]) @ outcomes[idx])
    values = np.array(vals)
    regimes = np.array(states)
    exits = np.array(sales)
    assert np.all(exits > ts)
    rows = []
    for i, t in enumerate(ts):
        pooled, chosen, local = select(t, states[i], regimes, exits, values[:, :, 0])
        for j, metric in enumerate(METRICS):
            v = values[i, :, j]
            rows.append([seed, t, states[i], metric, local, MODELS[pooled], MODELS[chosen],
                         *v, v[pooled], v[chosen]])
    cols = "seed t regime metric local default chosen".split()+MODELS+["pooled", "router"]
    f = pd.DataFrame(rows, columns=cols)
    f["month"] = pd.to_datetime(f.t*4, unit="h").dt.strftime("%Y%m").astype(int)
    old = pd.read_csv(x.cr.q.OUT/f"{seed}.csv")
    for name, ref in [("joint", "joint"), ("C", "C"), ("P6A", "random")]:
        np.testing.assert_allclose(f[name].to_numpy(), old[old.rule == ref][METRICS].to_numpy().ravel(),
                                   atol=1e-10)
    return f


def report(data):
    real = data[data.seed == 0]
    cols = MODELS+["pooled", "router"]
    print(real.groupby("metric")[cols].mean().round(6).to_string())
    print(real.groupby("metric")[cols].sum().round(5).to_string())
    net = real[real.metric == "net"]
    print(net.groupby("regime").agg(events=("t", "size"), trained=("local", "sum"),
                                   n=("router", "count"), pooled=("pooled", "mean"),
                                   router=("router", "mean")))
    print(pd.crosstab(net.regime, net.chosen))
    print("switched", (net.chosen != net.default).sum(), len(net))
    real.groupby(["metric", "regime"])[cols].agg(["mean", "count"]).to_csv(OUT/"regimes.csv")
    months = []
    for key in METRICS:
        g = data[data.metric == key].dropna(subset=["router"])
        diff = g.router-g.pooled
        null = diff.groupby(g.seed).mean().loc[1:]
        assert len(null) == 20
        a = g[g.seed == 0]
        lift = a.router-a.pooled
        y = a.month//100
        print(key, len(a), lift.mean(), "noYear", lift[y != lift.groupby(y).sum().idxmax()].mean(),
              "no5", lift.sort_values().iloc[:-5].mean(), "wins", (null < lift.mean()-1e-12).sum())
        if key != "early":
            months.append(lift.groupby(a.month).sum())
    print("p net hit", x.cr.q.adjusted(pd.concat(months, axis=1).fillna(0).to_numpy()))


def run():
    OUT.mkdir(exist_ok=True)
    blocks, market = s.load(min_bars=1)
    btc, = np.flatnonzero(s.a.NAMES == "BTCUSDT")
    data = pd.concat([replay(i, btc, blocks, market) for i in range(21)], ignore_index=True)
    data.to_csv(OUT/"paired.csv", index=False)
    report(data)


if __name__ == "__main__":
    run()
