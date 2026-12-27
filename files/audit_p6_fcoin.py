"""Offline only. See docs/specs/p6-fcoin.md."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_p6_faudit as audit

f, s = audit.f, audit.s
x = f.p.r.x
OUT = f.OUT/"coin"
FLOW = ["spot", "perp", "flow"]
TEST = ["C", *FLOW, "combined"]
METRICS = ["net", "early", "hit", "large30", "large60", "full30", "full60"]


def load_feed(files, name):
    parts = []
    for file in files:
        if name in file:
            a = file[name]
            parts.append(a[a[:, 0] < x.cr.STEP*s.END])
    if not parts:
        return np.empty((0, 4))
    a = np.unique(np.vstack(parts), axis=0)
    _, idx, n = np.unique(a[:, 0], return_index=True, return_counts=True)
    return a[idx[n == 1]]


def shares(feed, raw, sim, entries, spot):
    result = np.full(len(entries), np.nan)
    if not len(feed):
        return result
    ix = np.asarray(entries)[:, None]-np.arange(6, 0, -1)
    stamp = raw[ix, 0]*x.cr.STEP
    a = feed[np.minimum(np.searchsorted(feed[:, 0], stamp), len(feed)-1)]
    time, price, q, buy = a.transpose(2, 0, 1)
    valid = (time == stamp) & (q > 0) & (price > 0) & (buy >= 0) & (buy <= q)
    valid &= np.isfinite(a).all(2)
    if spot:
        valid &= np.isclose(price, raw[ix, 4], rtol=1e-5, atol=1e-12)
    flip = (raw[ix, 4] < raw[ix, 1]) != (sim[ix, 4] < sim[ix, 1])
    good = valid.all(1)
    result[good] = np.where(flip, q-buy, buy)[good].sum(1)/q[good].sum(1)
    return result


def peaks(bars):
    t, o, h, low, c = bars.T
    sd = s.b.live.features(t, h, low, c)[0]
    w = np.flatnonzero(np.isfinite(sd))[0]
    lookup = {}
    for a, k, third in s.b.swings(c[w:], sd[w:])[0]:
        bottom, top = c[w+a], c[w+k]
        for i in range(w+a+1, min(len(c), w+third+2)):
            if bottom <= o[i] <= bottom*(top/bottom)**(1/3):
                lookup[i] = top/o[i]-1
    return lookup


def prepare(seed, blocks, market, feeds):
    d = pd.read_csv(x.OUT/f"{seed}.csv")
    groups = {sid: g.index.to_numpy() for sid, g in d.groupby("sid")}
    signs = np.random.default_rng(seed).choice([-1, 1], s.END)
    stamps = d.t.to_numpy()
    early = d.early.to_numpy()
    gain = np.where(early == 0, 0., np.nan)
    seen = np.zeros(len(d), int)
    flow = np.full((len(d), 2), np.nan)
    for sid, raw in blocks:
        if sid not in groups:
            continue
        ix = groups[sid]
        start = int(raw[0, 0])
        ix = ix[(stamps[ix] >= start) & (stamps[ix] <= raw[-1, 0])]
        if not len(ix):
            continue
        seen[ix] += 1
        bars = s.shuffle(raw, market, signs, seed, sid)
        entries = stamps[ix]-start
        for k, feed in enumerate(feeds[sid]):
            flow[ix, k] = shares(feed, raw, bars, entries, k == 0)
        yes = ix[early[ix] == 1]
        if len(yes):
            lookup = peaks(bars)
            for j in yes:
                gain[j] = lookup[stamps[j]-start]
    assert (seen == 1).all() and np.array_equal(np.isnan(gain), np.isnan(early))
    np.savez(OUT/f"{seed}.npz", ids=d[["t", "sid"]].to_numpy(), gain=gain, flow=flow)
    print(seed, len(d), np.isfinite(flow).sum(0), flush=True)


def build(first=0, step=1):
    OUT.mkdir(exist_ok=True)
    blocks, market = s.load()
    with np.load(x.cr.FLOW/"previous.npz") as a, np.load(x.cr.FLOW/"current.npz") as b:
        feeds = {i: [load_feed((a, b), k+"_"+s.a.NAMES[i]) for k in ("S", "U")]
                 for i in set(sid for sid, _ in blocks)}
    for seed in range(first, 21, step):
        prepare(seed, blocks, market, feeds)



def rank(a):
    """Higher is preferred, tied midranks."""
    _, inv, cnt = np.unique(a, return_inverse=True, return_counts=True)
    return (cnt.cumsum()-(cnt-1)*.5)[inv]


def slot(score, k):
    cut = np.partition(score, -k)[-k]
    equal = score == cut
    return equal/equal.sum()


def selectors(lead, price, correction, flow, model):
    scores = {"uniform": np.zeros(len(lead)), "first": rank(-lead),
              "price": rank(-price), "correction": rank(correction)}
    scores["joint"] = scores["first"]+scores["price"]
    scores["C"] = scores["joint"]+scores["correction"]
    scores["F"] = scores["uniform" if model == "P6A" else model]
    for key, v in zip(FLOW, (flow[:, 0], flow[:, 1], flow.mean(1))):
        if np.isfinite(v).all():
            scores[key] = rank(v)
    scores["combined"] = (sum(rank(scores[k]) for k in ("F", "C", "spot", "perp"))
                          if "flow" in scores else scores["F"])
    weights = {k: s.weights(-v) for k, v in scores.items()}
    for k in ["F", "C"]:
        weights[k+"1"] = slot(scores[k], 1)
        weights[k+"2"] = slot(scores[k], 2)
        if len(lead) > 2:
            weights[k+"rest"] = (1-2*weights[k])/(len(lead)-2)
    return scores, weights


def append_chain(path, records):
    """Exclusive creation or strict replay. Extend a verified prefix only."""
    previous = "0"*64
    with path.open("a+b") as fh:
        fh.seek(0)
        for record in records:
            payload = json.dumps([previous, record], separators=(",", ":"), allow_nan=False).encode()
            previous = hashlib.sha256(payload).hexdigest()
            line = previous.encode()+b" "+payload+b"\n"
            existing = fh.readline()
            if existing:
                if existing != line:
                    raise ValueError("shadow history mismatch")
            else:
                fh.write(line)
                fh.flush()
        if fh.readline():
            raise ValueError("shadow history shortened")
    return previous


def verify(path, expected):
    previous = "0"*64
    count = 0
    with path.open("rb") as fh:
        for line in fh:
            digest, payload = line.rstrip(b"\n").split(b" ", 1)
            link, _ = json.loads(payload)
            if link != previous or hashlib.sha256(payload).hexdigest() != digest.decode():
                raise ValueError("shadow integrity mismatch")
            previous = digest.decode()
            count += 1
    if previous != expected:
        raise ValueError("unexpected shadow head")
    return count


def correlate(scores, net):
    v = rank(net)
    v -= v.mean()
    a = np.array([rank(z) for z in scores.values()])
    a -= a.mean(1, keepdims=True)
    scale = np.linalg.norm(a, axis=1)*np.linalg.norm(v)
    return dict(zip(scores, np.divide(a @ v, scale, out=np.zeros(len(a)), where=scale > 0)))


def evaluate(seed, decisions):
    d = pd.read_csv(x.OUT/f"{seed}.csv")
    with np.load(OUT/f"{seed}.npz") as data:
        np.testing.assert_equal(data["ids"], d[["t", "sid"]].to_numpy())
        gain, flow = data["gain"], data["flow"]
    for n in (30, 60):
        large = np.where(np.isfinite(gain), gain >= n/100, np.nan)
        d[f"large{n}"] = large
        d[f"full{n}"] = large*d.hit
    a = decisions[(decisions.seed == seed) & (decisions.metric == "net")].set_index("t")
    assert set(a.index) == set(d.t)
    features = d[["lead", "price", "corrScore"]].to_numpy()
    symbols = d.sid.to_numpy()
    groups = d.groupby("t").indices
    selected, journal = [], []
    for t, ix in groups.items():
        model = f.MODELS[int(a.at[t, "rotation_id"])]
        for subset in [False, True]:
            j = ix[np.isfinite(flow[ix]).all(1)] if subset else ix
            if len(j) < 2:
                continue
            scores, weights = selectors(*features[j].T, flow[j], model)
            selected.append((t, j, subset, model, scores, weights))
            if not subset:
                journal.append([seed, int(t), model, symbols[j].tolist(), "flow" in scores,
                                *[weights[k].tolist() for k in ["F", "C", "combined"]]])
    digest = append_chain(OUT/f"shadow{seed}.jsonl", journal)
    assert verify(OUT/f"shadow{seed}.jsonl", digest) == len(journal)
    # No outcomes are stored in the decision stream.
    y = d[METRICS].to_numpy()
    rows = []
    for t, j, subset, model, scores, weights in selected:
        vals = y[j]
        rho = correlate(scores, vals[:, 0]) if np.isfinite(vals[:, 0]).all() else {}
        results = np.array(list(weights.values())) @ vals
        for key, v in zip(weights, results):
            rows.append([t, subset, model, len(j), "flow" in scores, key, rho.get(key), *v])
    frame = pd.DataFrame(rows, columns=["t", "subset", "model", "n", "covered", "rule", "rho"]+METRICS)
    frame["seed"] = seed
    frame["month"] = pd.to_datetime(frame.t*4, unit="h").dt.strftime("%Y%m").astype(int)
    for rule, column in [("F", "rotation"), ("C", "C"), ("uniform", "P6A")]:
        g = frame[(~frame.subset) & (frame.rule == rule)].set_index("t")
        for k in METRICS[:3]:
            ref = decisions[(decisions.seed == seed) & (decisions.metric == k)].set_index("t")
            np.testing.assert_allclose(g[k], ref.loc[g.index, column], atol=1e-10)
    frame.to_csv(OUT/f"grade{seed}.csv", index=False)
    print(seed, len(journal), digest[:10], flush=True)


def replay(first=0, step=1):
    d = pd.read_csv(f.OUT/"events.csv")
    for seed in range(first, 21, step):
        evaluate(seed, d)



def report():
    data = pd.concat([pd.read_csv(OUT/f"grade{k}.csv") for k in range(21)], ignore_index=True)
    real = data[data.seed == 0]
    cols = METRICS+["rho"]
    summary = real.groupby(["subset", "rule"])[cols].agg(["count", "sum", "mean"])
    summary.to_csv(OUT/"summary.csv")
    for subset in (False, True):
        g = real[real.subset == subset]
        print("both feeds only" if subset else "original", g[g.rule == "F"].n.agg(["size", "sum"]))
        print(g.groupby("rule")[cols].mean().round(5).to_string())
        print(g.groupby("rule")[["net", "hit"]].count().T.to_string())
    a = real[~real.subset]
    print("covered", a[a.rule == "F"].covered.sum())
    print(a[a.rule.isin(["C", "correction", "joint"])].groupby(["rule", a.model == "C"])
          .rho.agg(["count", "mean"]))
    print(a[a.rule.isin(["F", "C", "uniform", "combined"])].groupby("rule")[METRICS].sum())
    print(a[(a.covered) & a.rule.isin(["F", "combined"])].groupby("rule")[METRICS].mean())
    a.groupby([a.month//100, "rule"])[cols].mean().to_csv(OUT/"annual.csv")
    checks, months = [], []
    for subset in (False, True):
        g = data[data.subset == subset]
        for metric in cols:
            table = g.pivot(index=["seed", "month", "t"], columns="rule", values=metric)
            for key in table:
                for baseline in (["F", "uniform"] if key != "F" else ["uniform"]):
                    diff = (table[key]-table[baseline]).dropna()
                    if 0 not in diff.index.get_level_values("seed"):
                        continue
                    y = diff.loc[0]
                    year = y.index.get_level_values("month")//100
                    other = diff.groupby(level="seed").mean().loc[1:]
                    primary = not subset and key in TEST and metric in ["net", "hit"] and baseline == "F"
                    if primary:
                        months.append(y.groupby(level="month").sum())
                    checks.append([subset, metric, key, baseline, len(y), y.mean(),
                                   y[year != y.groupby(year).sum().idxmax()].mean(),
                                   y.sort_values().iloc[:-5].mean(), len(other),
                                   (other < y.mean()-1e-12).sum(), primary])
    names = "subset metric rule baseline n diff noYear no5 nulls wins primary"
    t = pd.DataFrame(checks, columns=names.split())
    t["p"] = np.nan
    if months:
        t.loc[t.primary, "p"] = x.cr.q.adjusted(pd.concat(months, axis=1).fillna(0).to_numpy())
    t.to_csv(OUT/"checks.csv", index=False)
    print(t[t.primary].round(6).to_string(index=False))
    print(t[(~t.subset) & (t.baseline == "uniform") & t.rule.isin(["C", "F"])]
          .round(6).to_string(index=False))





def diagnostics():
    """Paired month resampling on the unchanged groups, descriptive only."""
    frames = []
    for seed in range(21):
        a = pd.read_csv(OUT/f"grade{seed}.csv")
        a = a[~a.subset]
        ranks = a.pivot(index="t", columns="rule", values="rho")
        model = a[a.rule == "F"].set_index("t").model
        frames.append([ranks.C.mean(), (ranks.C-ranks.joint).mean(),
                       ranks.C[model == "C"].mean(), ranks.C[model != "C"].mean()])
        if seed:
            continue
        print("C rank sources on original")
        print(a[a.rule.isin(["C", "joint", "correction", "first", "price"])]
              .groupby(["rule", a.model == "C"]).rho.agg(["mean", "count"]).to_string())
        market = pd.read_csv(audit.OUT/"market.csv").set_index("t").market
        nets = a.pivot(index="t", columns="rule", values="net")
        print("vs same-bar market", nets.sub(market, axis=0).mean().round(6))
        month = a[a.rule == "F"].set_index("t").month
        for name, v in [("C-joint rho", ranks.C-ranks.joint), ("F1-F2", nets.F1-nets.F2),
                        ("C1-C2", nets.C1-nets.C2)]:
            audit.bootstrap(pd.DataFrame({"month": month, name: v}), name)
    vals = np.array(frames)
    print("rank comparison", vals[0], np.nanmedian(vals[1:], axis=0),
          (vals[1:] < vals[0]).sum(0), np.isfinite(vals[1:]).sum(0))





def neutral(v):
    """Midrank on comparable names, missing observations receive no vote."""
    good = np.isfinite(v)
    out = np.zeros(len(v))
    if good.any():
        out[good] = (rank(v[good])-.5)/good.sum()-.5
    return out


def partial():
    """Exploratory only. Do not overwrite the frozen decision ledger."""
    choices = pd.read_csv(f.OUT/"events.csv")
    rows = []
    for seed in range(21):
        d = pd.read_csv(x.OUT/f"{seed}.csv")
        with np.load(OUT/f"{seed}.npz") as data:
            np.testing.assert_equal(data["ids"], d[["t", "sid"]].to_numpy())
            flow = data["flow"]
        ids = choices[(choices.seed == seed) & (choices.metric == "net")].set_index("t").rotation_id
        ranks = d.groupby("t")[["lead", "price"]].rank()
        joint = ranks.lead+ranks.price
        mat = np.column_stack([joint*0, -ranks.lead, -ranks.price, -joint,
                               -joint-d.groupby("t").corrScore.rank(ascending=False)])
        y = d[["net", "early", "hit"]].to_numpy()
        for t, ix in d.groupby("t").indices.items():
            sf = neutral(mat[ix, int(ids.at[t])])
            sc = neutral(mat[ix, 4])
            a, b = neutral(flow[ix, 0]), neutral(flow[ix, 1])
            for name, v in [("F", sf), ("FC", sf+sc), ("FCspot", sf+sc+a),
                            ("FCboth", sf+sc+a+b)]:
                rows.append([seed, t, name, *(s.weights(-v) @ y[ix])])
    g = pd.DataFrame(rows, columns="seed t name net early hit".split())
    g.to_csv(OUT/"partial.csv", index=False)
    print(g[g.seed == 0].groupby("name")[["net", "early", "hit"]].mean())
    tests, months = [], []
    for subset, frame in [(False, g), (True, pd.concat(
            [pd.read_csv(OUT/f"grade{k}.csv") for k in range(21)], ignore_index=True))]:
        if subset:
            frame = frame[frame.subset].rename(columns={"rule": "name"})
        for metric in ["net", "hit"]:
            tab = frame.pivot(index=["seed", "t"], columns="name", values=metric)
            for key in (["spot", "perp", "flow", "combined"] if subset else ["FC", "FCspot", "FCboth"]):
                dif = (tab[key]-tab.F).dropna()
                real = dif.loc[0]
                date = pd.to_datetime(real.index*4, unit="h")
                months.append(real.groupby(date.strftime("%Y%m")).sum())
                means = dif.groupby(level=0).mean().iloc[1:]
                tests.append([subset, metric, key, real.mean(),
                              real[date.year != real.groupby(date.year).sum().idxmax()].mean(),
                              real.sort_values().iloc[:-5].mean(), (means < real.mean()-1e-12).sum()])
    table = pd.DataFrame(tests, columns="subset metric rule diff noYear no5 wins".split())
    table["p"] = x.cr.q.adjusted(pd.concat(months, axis=1).fillna(0).to_numpy())
    print(table.round(6).to_string(index=False))
    table.to_csv(OUT/"additional.csv", index=False)


if __name__ == "__main__":
    build()
    replay()
    report()
    diagnostics()
    partial()
