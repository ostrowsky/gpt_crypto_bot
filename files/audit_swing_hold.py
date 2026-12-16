"""Offline five-factor holding study. See docs/specs/swing-hold.md."""
from itertools import combinations
import json
from pathlib import Path
import sys
import warnings

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_swing_factorial as f
from audit_swing_factorial import a, r

OUT = a.ROOT / ".runtime/swing_hold_20261216"
ARMS = ["".join(v) for k in range(6) for v in combinations("DAMCP", k)]


def save(key, obj):
    (OUT / (key+".json")).write_text(json.dumps(obj, allow_nan=False), encoding="utf8")


def context(p):
    c, ma, sd = p["c"], p["ma"], p["sd"]
    btc = p["syms"].index("BTCUSDT")
    breadth = (c > ma).sum(1)/np.maximum(1, np.isfinite(ma).sum(1))
    p["regime"] = (breadth >= .5) & (c[:, btc] > r.lag(c[:, btc], 42))
    high = np.full_like(c, np.nan)
    high[41:] = a.windows(c, 42, axis=0).max(axis=-1)
    dd = np.log(high/c)
    y = np.full_like(c, np.nan)
    future = a.windows(c[1:], 30, axis=0).max(axis=-1)
    y[:-30] = np.where(np.isfinite(future+high[:-30]+sd[:-30]), future > high[:-30], np.nan)

    end = np.flatnonzero(p["daily"])
    history = np.where(c[end] > ma[end], dd[end], np.nan)
    padded = np.pad(history, ((89, 0), (0, 0)), constant_values=np.nan)
    sample = a.windows(padded, 90, axis=0)
    daily = np.full_like(history, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for j in range(0, len(history), 100):
            group = sample[j:j+100]
            # Exact linear percentile on finite observations.
            count = np.isfinite(group).sum(axis=-1)
            ordered = np.sort(group, axis=-1)
            idx = np.maximum(0, (count-1)*.8)
            lo = np.take_along_axis(ordered, np.floor(idx).astype(int)[..., None], -1)[..., 0]
            hi = np.take_along_axis(ordered, np.ceil(idx).astype(int)[..., None], -1)[..., 0]
            daily[j:j+100] = np.where(count >= 10, lo+(hi-lo)*(idx % 1), np.nan)
    lookup = np.searchsorted(end, np.arange(len(c)))-1
    hist = np.where(lookup[:, None] >= 0, daily[lookup], np.nan)
    p["width"] = np.clip(np.where(np.isfinite(hist), hist, 1.5*sd), sd, 2.5*sd)
    vol = p["volume"]
    cols = [dd/sd, np.log(c/ma)/sd, p["ret"]/sd, p["rise"]/sd, p["r2"],
            np.log(c/r.lag(c, 42))/sd, np.log(c/r.lag(c, 3))/sd,
            p["atr"]/c, sd, np.log1p(vol/np.maximum(1e-10, f.prior(vol, 42, np.mean))),
            np.broadcast_to(breadth[:, None], c.shape), np.broadcast_to(p["ret"][:, btc:btc+1], c.shape)]
    return np.stack(cols, axis=-1).astype(np.float32), y


def fit(x, y):
    from catboost import CatBoostClassifier

    ok = np.isfinite(y)
    evidence = dict(n=int(ok.sum()), positives=int(np.nansum(y)))
    if evidence["n"] < 1000 or evidence["positives"] < 100:
        return None, evidence
    model = CatBoostClassifier(iterations=80, depth=4, learning_rate=.06, random_seed=73,
                               thread_count=3, verbose=False, allow_writing_files=False)
    model.fit(x[ok], y[ok])
    return model, evidence


def predict(model, x):
    return model.predict_proba(x, thread_count=3)[:, 1]


def train(p, pool, end):
    rows = f.features(p, pool)
    entries = np.array([t[1] for t in pool])
    admit = np.ones(len(pool), bool)
    x, y = context(p)
    p["prob"] = np.zeros_like(y)
    info = {}
    for year in range(2018, 2025):
        start = int(np.searchsorted(p["t"], a.ms(f"{year}-01-01")))
        stop = len(y) if year == 2024 else int(np.searchsorted(p["t"], a.ms(f"{year+1}-01-01")))
        assert start <= end
        day = p["daily"][:start-30]
        continuation, m = fit(x[:start-30][day], y[:start-30][day])
        if continuation:
            valid = np.isfinite(p["sd"][start:stop])
            p["prob"][start:stop][valid] = predict(continuation, x[start:stop][valid])
        n = int(np.searchsorted(entries, start-180))
        cash, c = None, dict(n=0, positives=0)
        if n >= 1000:
            labels = f.targets(p, pool[:n], a.labels(p, 0, start))[:, 0]
            cash, c = fit(rows[:n], labels)
            mask = (entries >= start) & (entries < stop)
            if cash and mask.any():
                admit[mask] = predict(cash, rows[mask]) >= .15
        info[year] = dict(continuation=m, cash=c)
        print(year, info[year], flush=True)
    assert cash and continuation
    save("fits", info)
    return cash, admit, y


def exit_plan(p, ticket, end, rule):
    s, e, original, *_ = ticket
    price = peak = p["o"][e, s]
    sd = p["sd"][e-1, s]
    hard = floor = price-4*p["atr"][e-1, s]
    take = price*max(1.04, np.exp(2*sd))
    lock = price*max(1.08, np.exp(4*sd))
    partial = None
    for i in range(e, end-1):
        close = p["c"][i, s]
        if not np.isfinite(close) or not np.isfinite(p["o"][i+1, s]):
            break
        peak = max(peak, close)
        if "A" in rule:
            floor = max(floor, peak*np.exp(-p["width"][i, s]))
        else:
            floor = max(floor, peak-4*p["atr"][i, s])
            if peak >= lock:
                floor = max(floor, price+.85*(peak-price))
        if close < hard or (close < floor and ("D" not in rule or p["daily"][i])
                            and ("M" not in rule or p["prob"][i, s] < .45)):
            return i+1, partial
        if partial is None and close >= take:
            partial = i+1
    return None, partial


def account(p, orders, spans, cost, take, *, sizing=None):
    cash = peak = 10000.
    dd = 0.
    tickets, debits, curve = [], [], []
    partials = missed = busy = 0
    exposure = 0.
    for left, right, cohort in spans:
        active, free = {}, {}
        for i in range(left, right+1):
            px = p["o"][i] if i < right else p["c"][i-1]
            for s, (qty, x, q) in list(active.items()):
                if i == right or x == i:
                    cash += qty*px[s]*(1-cost)
                    del active[s]
                elif q == i:
                    cash += .25*qty*px[s]*(1-cost)
                    active[s] = (.75*qty, x, None)
                    partials += 1
            equity = cash+sum(qty*px[s]*(1-cost) for s, (qty, _, _) in active.items())
            slot = equity/10
            start_equity = equity
            for s, x, q in orders.get(i, ()) if i < right else ():
                if s not in cohort:
                    continue
                if s in active or i < free.get(s, 0):
                    busy += 1
                    continue
                if len(active) >= 10 or cash <= 1e-9:
                    missed += 1
                    continue
                budget = slot if sizing is None else start_equity*sizing(i, s, active)
                paid = min(budget, cash)
                qty = paid/(px[s]*(1+cost))
                cash -= paid
                equity += qty*px[s]*(1-cost)-paid
                x = x if x is not None and x < right else None
                q = q if take and q is not None and q < right else None
                active[s] = qty, x, q
                tickets.append((s, i, x, q))
                debits.append(paid)
                free[s] = i+6
            assert len(active) <= 10 and cash >= 0 and np.isfinite(equity)
            peak = max(peak, equity)
            dd = max(dd, 1-equity/peak)
            curve.append(equity)
            exposure += 1-cash/equity
        assert not active
    return dict(tickets=tickets, debits=debits, final=cash, net=cash/10000-1, curve=curve,
                drawdown=dd, partials=partials, exposure=exposure/len(curve), busy=busy, missed=missed)


def score(p, tickets, truth):
    known, lookup, legs = truth
    resolved = 0
    early, timed, full = {}, set(), {}
    for s, e, x, q in tickets:
        if x is None or not known[e, s]:
            continue
        resolved += 1
        idx = lookup.get((s, e))
        if idx is None:
            continue
        leg = legs[idx]
        b, k, _ = leg
        low, high = p["c"][b, s], p["c"][k, s]
        buy, sell = p["o"][e, s], p["o"][x, s]
        ok, near, good = a.hit(leg, low, high, e, x, buy, sell)
        if ok:
            early.setdefault(idx, x-k-1)
        if near:
            timed.add(idx)
        if good:
            avg = sell if q is None else .75*sell+.25*p["o"][q, s]
            if avg >= low+.8*(high-low) and avg*(1-a.COST) > buy*(1+a.COST):
                units = 1. if q is None or abs(q-k-1) <= 6 else .75
                full.setdefault(idx, units)
    return dict(signals=len(tickets), known=resolved, unknown=len(tickets)-resolved,
                early=len(early), timed=len(timed), full=len(full), peak_units=sum(full.values()),
                too_soon=sum(t < -6 for t in early.values()), too_late=sum(t > 6 for t in early.values()),
                precision=a.ratio(len(full), resolved))


def model_stats(p, y, cohort, lo, hi):
    mask = np.zeros_like(y, bool)
    mask[lo:hi-30, sorted(cohort)] = True
    mask &= p["daily"][:, None] & np.isfinite(y)
    out = {}
    for key, valid in (("all", mask), ("defer", mask & (p["prob"] >= .45))):
        out[key] = dict(n=int(valid.sum()), positive=int(y[valid].sum()))
    return out


def frozen_pool(p, flags, lo, hi):
    frozen = f.read("frozen")
    chosen = {k: tuple(v) for k, v in frozen["chosen"].items()}
    raw = r.simulate(p, flags, list(chosen.values()), lo, hi)
    return r.merge(p, {k: raw[v] for k, v in chosen.items()}, frozen["priority"])


def ledger(p, tickets, debits):
    return [dict(symbol=p["syms"][s], entry=a.iso(p["t"][e]), buy=p["o"][e, s],
                 paid=paid, partial=a.iso(p["t"][q]) if q else None,
                 partial_price=p["o"][q, s] if q else None, exit=a.iso(p["t"][x]) if x else None,
                 sell=p["o"][x, s] if x else None)
            for (s, e, x, q), paid in zip(tickets, debits)]


def run(p, pool, spans, admit, name, truth):
    result, chart = {}, {}
    hi = spans[-1][1]
    old = f.read(name)["combined"]
    for rule in [v for v in ARMS if "C" not in v and "P" not in v]:
        print(name, rule or "base", flush=True)
        orders, filtered = {}, {}
        for j, ticket in enumerate(pool):
            s, e, original, *_ = ticket
            x, q = exit_plan(p, ticket, hi, rule)
            if not rule:
                assert x == original
            orders.setdefault(e, []).append((s, x, q))
            if admit[j]:
                filtered.setdefault(e, []).append((s, x, q))
        for suffix in ("", "C", "P", "CP"):
            arm = (rule+suffix) or "base"
            args = p, filtered if "C" in suffix else orders, spans
            row = account(*args, a.COST, "P" in suffix)
            stress = account(*args, 2*a.COST, "P" in suffix)
            row["stress"] = stress["net"]
            curve = row.pop("curve")
            tickets, paid = row.pop("tickets"), row.pop("debits")
            row["score"] = score(p, tickets, truth)
            if arm == "base":
                for key in ("signals", "known", "early", "timed", "full"):
                    assert row["score"][key] == old["account"]["funded"][key]
                assert abs(row["net"]-old["account"]["net"]) < 1e-9
                assert abs(row["stress"]-old["stress"]["net"]) < 1e-9
            if name == "continuous":
                chart[arm] = np.round(curve[:-1:6]+[curve[-1]], 2).tolist()
                trades = ledger(p, tickets, paid)
                row["trx"] = [t for t in trades if t["symbol"] == "TRXUSDT"
                              and t["entry"] >= "2026-12-06"]
                save("ledger_"+arm, trades)
            result[arm] = row
    if chart:
        save("chart", chart)
    return result


def main():
    OUT.mkdir(exist_ok=True)
    inputs = f.read("inputs")
    assert a.digest(Path(r.__file__)) == inputs["runner"]
    assert a.digest(Path(a.__file__)) == inputs["engine"]
    p = a.load(with_activity=True, tail=r.OUT/"binance_tail", end=f.CUTOFF)
    assert p["sources"] == inputs["sources"]
    cohort = {p["syms"].index(k) for k in inputs["cohort"]}
    t = p["t"]
    p["daily"] = (t+a.STEP) % (6*a.STEP) == 0
    i, j = np.searchsorted(t, [a.ms("2024-01-01"), a.ms("2026-01-01")]).tolist()
    assert len(cohort) == 81 and np.isfinite(p["c"][i:, sorted(cohort)]).all()
    save("inputs", dict(inputs=inputs, runner=a.digest(Path(__file__)),
                        factorial=a.digest(Path(f.__file__)), cutoff=f.CUTOFF))
    flags = r.detectors(p)
    data = {}
    for name, lo, hi in (("discovery", 0, i), ("validation", i, j), ("test", j, len(t)),
                         ("continuous", i, len(t))):
        pool = frozen_pool(p, flags, lo, hi)
        if not lo:
            model, admit, y = train(p, pool, hi)
        else:
            admit = predict(model, f.features(p, pool)) >= .15
        admit &= np.array([p["regime"][v[1]-1] for v in pool])
        spans = f.blocks(p, lo, hi, cohort)
        truth = a.labels(p, lo, hi)
        eligible, count = f.universe(p, spans)
        info = dict(trends=len(truth[2]), eligible_trends=count, btc=f.read(name)["combined"]["account"]["btc"],
                    cash=f.candidate_stats(p, pool, truth, eligible, admit),
                    continuation=model_stats(p, y, cohort, lo, hi) if lo else None)
        data[name] = run(p, pool, spans, admit, name, truth)
        save(name, dict(info=info, arms=data[name]))
    verdict = {}
    for key in data["continuous"]:
        verdict[key] = dict(status=f.verdict(data, key) if key != "base" else "control",
                            mixed_net=(1+data["discovery"][key]["net"]) *
                                      (1+data["continuous"][key]["net"])-1)
    save("verdict", verdict)


if __name__ == "__main__":
    main()
