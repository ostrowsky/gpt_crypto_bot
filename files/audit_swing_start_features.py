"""Fixed-ticket, closed-candle separator audit. See docs/specs/swing-start-features.md."""
import json
from pathlib import Path
import sys

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import audit_swing_cycle as a

OUT = a.ROOT / ".runtime/swing_starts_20261216"
FAMILIES = {
    "activity": ["volume_4h", "volume_24h", "signed_volume"],
    "risk": ["compression", "daily_sd", "range_sd", "upper_wick"],
    "structure": ["low_change", "above_low", "below_high", "above_ma", "low_age_hours"],
    "path": ["ret_4h", "ret_24h", "ret_7d", "r2", "efficiency", "up_fraction"],
    "market": ["vs_btc", "btc_return", "breadth", "breadth_change"],
}


def features(p, events):
    """Rows end at the signal close. Neither the next open nor the exit is used."""
    s, e = np.array([(s, e) for s, e, _ in events]).T
    i = e - 1
    bars = i[:, None] + np.arange(-42, 1)
    c, h, low, v = [p[key][bars, s[:, None]] for key in ("c", "high_bar", "low_bar", "volume")]
    sd = p["sd"][i, s]
    btc = p["c"][:, p["syms"].index("BTCUSDT")]
    btc_ret = np.log(btc[i]/btc[i-6])
    ma = p["ma"]
    available = np.isfinite(ma).sum(axis=1)
    breadth = (p["c"] > ma).sum(axis=1) / np.where(available >= 10, available, np.nan)
    change = np.diff(np.log(c), axis=1)
    spread = (h-low)/c
    now = c[:, -1]
    day = np.log(now/c[:, -7])
    with np.errstate(invalid="ignore", divide="ignore"):
        values = dict(
            volume_4h=v[:, -1]/v[:, :-1].mean(axis=1),
            volume_24h=v[:, -6:].mean(axis=1)/v[:, -42:-6].mean(axis=1),
            signed_volume=(v[:, -12:]*np.sign(change[:, -12:])).sum(axis=1)/v[:, -12:].sum(axis=1),
            compression=spread[:, -7:-1].mean(axis=1)/spread[:, :-7].mean(axis=1),
            daily_sd=sd, range_sd=spread[:, -1]/sd,
            upper_wick=(h[:, -1]-np.maximum(now, p["o"][i, s]))/(h[:, -1]-low[:, -1]),
            low_change=np.log(low[:, -6:].min(axis=1)/low[:, -12:-6].min(axis=1))/sd,
            above_low=np.log(now/c[:, -30:].min(axis=1))/sd,
            below_high=np.log(c[:, -42:].max(axis=1)/now)/sd,
            above_ma=np.log(now/ma[i, s])/sd,
            low_age_hours=4*np.argmin(c[:, -30:][:, ::-1], axis=1).astype(float),
            ret_4h=change[:, -1]/sd, ret_24h=day/sd, ret_7d=np.log(now/c[:, 0])/sd,
            r2=p["r2"][i, s],
            efficiency=np.log(now/c[:, -13])/np.abs(change[:, -12:]).sum(axis=1),
            up_fraction=(change[:, -12:] > 0).mean(axis=1),
            vs_btc=(day-btc_ret)/sd, btc_return=btc_ret,
            breadth=breadth[i], breadth_change=breadth[i]-breadth[i-6])
    gaps = ~np.isfinite(p["c"][bars, p["syms"].index("BTCUSDT")][:, -7:]).all(axis=1)
    for name in ("btc_return", "vs_btc"):
        values[name][gaps] = np.nan
    return {k: np.where(np.isfinite(x), x, np.nan) for k, x in values.items()}


def outcomes(buy, sd, path, early):
    if len(path) != 24 or not np.isfinite(path).all():
        return None
    bounce = not early and path[:6].max() >= buy*np.exp(.25*sd) and path[17] <= buy
    continuation = path[23]*(1-a.COST)/(1+a.COST) >= buy*np.exp(sd)
    return bool(bounce), bool(continuation)


def classify(p, events, truth, right):
    known, lookup, legs = truth
    labels = np.zeros((len(events), 4), bool)
    for idx, (s, e, _) in enumerate(events):
        if not known[e, s] or e+24 > right:
            continue
        buy = p["o"][e, s]
        early = False
        if (s, e) in lookup:
            leg = legs[lookup[s, e]]
            bottom, top = p["c"][leg[0], s], p["c"][leg[1], s]
            early = a.hit(leg, bottom, top, e, e, buy, buy)[0]
        result = outcomes(buy, p["sd"][e-1, s], p["c"][e:e+24, s], early)
        if result is not None:
            labels[idx] = True, early, *result
    return labels.T


def tail(x, y):
    lo, hi = np.quantile(x, [.25, .75])
    return (-1, float(lo)) if y[x <= lo].mean() > y[x >= hi].mean() else (1, float(hi))


def apply_tail(x, rule):
    sign, cut = rule
    return sign*x >= sign*cut


def fit(x, y):
    """Fixed L2 ridge, 12 Newton steps, training median and scale only."""
    median = np.nanmedian(x, axis=0)
    scale = np.maximum(np.nanstd(x, axis=0), 1e-8)

    def design(rows):
        z = np.nan_to_num((rows-median)/scale).clip(-4, 4)
        return np.column_stack([np.ones(len(z)), z])

    z = design(x)
    weight = np.zeros(z.shape[1])
    penalty = 25*np.eye(len(weight))
    penalty[0, 0] = 0
    for _ in range(12):
        prob = 1/(1+np.exp(-(z @ weight).clip(-30, 30)))
        h = (z.T*(prob*(1-prob))) @ z + penalty
        weight -= np.linalg.solve(h, z.T @ (prob-y) + penalty @ weight)
    return lambda rows: design(rows) @ weight


def learn(values, labels):
    known, early, rebound, _ = labels
    rules, rates = {}, {}
    for name, x in values.items():
        ok = known & np.isfinite(x)
        rules[name] = tail(x[ok], early[ok])
        rates[name] = float(early[ok & apply_tail(x, rules[name])].mean())
    winners = [max(keys, key=rates.get) for keys in FAMILIES.values()]
    vote = sorted(winners, key=rates.get, reverse=True)[:3]
    x = np.column_stack(list(values.values()))
    predictors, cuts = {}, {}
    for name, use in (("all_score", known), ("pair_score", early | rebound)):
        predictors[name] = fit(x[use], early[use].astype(float))
        cuts[name] = float(np.quantile(predictors[name](x[known]), .8))
    return dict(rules=rules, vote=vote, cuts=cuts), predictors


def screen(values, frozen, predictors):
    tails = {k: apply_tail(values[k], rule) for k, rule in frozen["rules"].items()}
    x = np.column_stack(list(values.values()))
    masks = {"base": np.ones(len(x), bool),
             "vote": np.sum([tails[k] for k in frozen["vote"]], axis=0) >= 2}
    for name, fn in predictors.items():
        masks[name] = fn(x) >= frozen["cuts"][name]
    return tails, masks


def independent(v, slope):
    return ((v["btc_return"] <= 0) & (v["vs_btc"] > 0) & (v["ret_24h"] > 0)
            & (v["low_change"] > 0) & (v["r2"] >= .65) & (slope > 0)
            & (v["signed_volume"] > 0) & (v["compression"] < 1))


def peer_delta(y, selected, day):
    """Difference vs unselected peers on identical dates, weighted by selected count."""
    _, idx = np.unique(day, return_inverse=True)
    n = np.bincount(idx, weights=~selected)
    successes = np.bincount(idx, weights=y & ~selected)
    same = selected & (n[idx] > 0)
    if not same.any():
        return None
    return float((y[same]-successes[idx[same]]/n[idx[same]]).mean())


def interval(y, selected, month):
    _, idx = np.unique(month, return_inverse=True)
    n = len(np.unique(idx))
    if n < 2 or not selected.any():
        return None
    draws = np.random.default_rng(1612).integers(n, size=(2000, n))

    def totals(mask):
        return np.bincount(idx, weights=mask)[draws].sum(axis=1)

    size = totals(selected)
    good = size > 0
    if good.sum() < 1900:
        return None
    diff = totals(y & selected)[good]/size[good] - totals(y)[good]/totals(np.ones(len(y)))[good]
    return np.percentile(diff, [2.5, 97.5]).tolist()


def counts(y, mask):
    n = int(mask.sum())
    row = {"n": n}
    for key, outcome in zip(("early", "rebound", "forward"), y[1:]):
        row[key] = int(outcome[mask].sum())
        row[key+"_rate"] = a.ratio(row[key], n)
    return row


def measure(y, eligible, selected, dates):
    match = eligible & selected
    ref = counts(y, eligible)
    r = counts(y, match)
    r["baseline"] = ref
    day, month = dates
    for k, v in zip(("early", "rebound", "forward"), y[1:]):
        r[k+"_lift"] = a.ratio(r[k], r["n"]*ref[k+"_rate"]) if ref["n"] else None
        r[k+"_ci"] = interval(v[eligible], selected[eligible], month[eligible])
        r[k+"_vs_peers"] = peer_delta(v[eligible], selected[eligible], day[eligible])
    return r


def evaluate(p, left, right, cohort, expected, model):
    flags = a.signals(p, ["either_lock"])
    events = a.simulate(p, flags, ["lock"], left, right)[0]
    events.sort(key=lambda x: (x[1], x[0]))
    truth = a.labels(p, left, right)
    values = features(p, events)
    y = classify(p, events, truth, right)
    if model is None:
        model = learn(values, y)
        save("frozen.json", model[0])
    frozen, predictors = model
    tails, masks = screen(values, frozen, predictors)
    local = independent(values, np.array([p["rise"][e-1, s] for s, e, _ in events]))
    extra = {"btc_only": tails["btc_return"], "independent": local,
             "btc_or_local": tails["btc_return"] | local, "score_or_local": masks["all_score"] | local}
    t = p["t"][[e for _, e, _ in events]]
    dates = t//(6*a.STEP), np.array([a.iso(i)[:7] for i in t])
    individual = {k: measure(y, y[0] & np.isfinite(values[k]), mask, dates)
                  for k, mask in tails.items()}
    rows = {}
    for key, keep in {**masks, **extra}.items():
        selected = [ticket for ticket, ok in zip(events, keep) if ok]
        r = measure(y, y[0], keep, dates)
        r["cycle"] = a.score(p, selected, truth, (right-left)/6)
        if cohort:
            for name, fee in (("account", a.COST), ("stress", 2*a.COST)):
                acct = a.account(p, selected, left, right, cohort, fee)
                accepted = acct.pop("accepted")
                if name == "account":
                    acct["full_cycles"] = a.score(p, accepted, truth, (right-left)/6)["full"]
                r[name] = acct
        else:
            r["historical"] = a.historical(p, selected, right)
        if key == "base":
            assert all(expected[k] == v for k, v in r["cycle"].items())
            if cohort:
                assert r["account"] == expected["portfolio"]
        rows[key] = r
        print(key, r["n"], r["early"], r["rebound"], r["forward"], r["cycle"]["full"],
              round(r.get("account", r.get("historical"))["net"], 4), flush=True)
    trx = []
    for j, (s, e, _) in enumerate(events):
        if p["syms"][s] == "TRXUSDT" and t[j] >= a.ms("2026-12-01"):
            trx.append(dict(entry=a.iso(t[j]), price=p["o"][e, s], resolved=bool(y[0, j]),
                            screens={k: bool(m[j]) for k, m in {**masks, **extra}.items()},
                            values={k: float(v[j]) if np.isfinite(v[j]) else None for k, v in values.items()}))
    exploratory = {k: rows.pop(k) for k in extra}
    return dict(features=individual, screens=rows, exploratory=exploratory, trx=trx), model


def separator(r):
    ref = r["baseline"]
    return (r["n"] >= 100 and r["early_rate"] > ref["early_rate"]
            and r["rebound_rate"] < ref["rebound_rate"])


def shortlist(r, base):
    return (separator(r) and r["cycle"]["precision"] > base["cycle"]["precision"]
            and r["account"]["full_cycles"] >= base["account"]["full_cycles"]
            and all(r[k]["net"] > max(0, r[k]["btc"]) for k in ("account", "stress")))


def save(name, data):
    OUT.mkdir(exist_ok=True)
    (OUT / name).write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf8")


def main():
    p = a.load(with_activity=True)
    previous = json.loads((a.OUT / "inputs.json").read_bytes())
    assert p["sources"] == previous["sources"]
    reference = json.loads((a.OUT / "exploratory.json").read_bytes())
    i, j = np.searchsorted(p["t"], [a.ms("2024-01-01"), a.ms("2026-01-01")]).tolist()
    cohort = [p["syms"].index(sym) for sym in previous["cohort"]]
    model = None
    later = []
    for name, lo, hi in (("discovery", 0, i), ("validation", i, j), ("test", j, len(p["t"]))):
        print(name, flush=True)
        report, model = evaluate(p, lo, hi, cohort if lo else [], reference[name]["either_lock"], model)
        save(name+".json", report)
        if lo:
            later.append(report)
    stable = {group: [k for k in later[0][group] if all(separator(w[group][k]) for w in later)]
              for group in ("features", "screens")}
    passed = [k for k in stable["screens"]
              if all(shortlist(w["screens"][k], w["screens"]["base"]) for w in later)]
    result = dict(diagnostic=True, separators=stable, shortlist=passed,
                  script=a.digest(Path(__file__)), engine=a.digest(Path(a.__file__)),
                  inputs=a.digest(a.OUT/"inputs.json"), control=a.digest(a.OUT/"exploratory.json"))
    print(result)
    save("verdict.json", result)


if __name__ == "__main__":
    main()
