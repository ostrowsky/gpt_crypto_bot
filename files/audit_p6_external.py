"""Causal external signal diagnostics, see docs/specs/p6-external.md."""
import csv
import hashlib
import io
import itertools
import json
from pathlib import Path
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import fetch_p6_external as source
from fetch_p6_external import DAY, MIN, OUT, ROOT, STEP, a, prev, st, t
from audit_p6_tiers import c, e, v

VOTES = "SOFLW"
KEYS = ["".join(k) for n in range(1, 6) for k in itertools.combinations(VOTES, n)]
NA = -1
FIELDS = {"S": ("t", "c", "qv", "tq"), "O": ("t", "oi", "top_pos", "ls_all"),
          "F": ("t", "rate")}


def save(name, obj):
    (OUT/(name+".json")).write_text(json.dumps(obj, allow_nan=False, default=np.generic.item), encoding="utf8")


def export(name, rows):
    with (OUT/(name+".csv")).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def market_rows(kind, raw):
    for row in csv.reader(raw.decode("utf-8-sig").splitlines()):
        if not row or not row[0][0].isdigit():
            continue
        if kind == "S":
            stamp = int(row[0])
            yield stamp//1000 if stamp >= 10**15 else stamp, float(row[4]), float(row[7]), float(row[10])
        elif kind == "O":
            stamp = int(np.datetime64(row[0], "ms").astype(np.int64))
            yield stamp, float(row[2] or "nan"), float(row[5] or "nan"), float(row[6] or "nan")
        else:
            yield int(row[0]), float(row[2])


def parse_file(path):
    kind = path.parent.name
    sym = path.stem.rsplit("_", 1)[0]
    raw = path.read_bytes()
    if kind == "R":
        rows = [(int(r["fundingTime"]), float(r["fundingRate"])) for r in json.loads(raw)]
        kind = "F"
    else:
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            content = z.read(z.namelist()[0])
        if kind == "O":
            # Only T-4h and T-10m can enter a signal at a four-hour boundary.
            content = b"\n".join(line for line in content.splitlines()
                                 if line[14:16] in (b"00", b"50"))
        rows = list(market_rows(kind, content))
    return (kind, sym), (str(path), hashlib.sha256(raw).hexdigest()), np.array(rows, float)


def archives():
    return {file for k in "SOFR" for file in (OUT/"sources"/k).iterdir() if file.suffix in (".zip", ".json")}


def supplement(files, log, paths):
    with ThreadPoolExecutor(max_workers=16) as workers:
        for pair, record, data in workers.map(parse_file, sorted(paths)):
            log.append(record)
            if len(data):
                files.setdefault(pair, []).append(data)


def read_market(kind, sym, files, log, times, local):
    data = []
    suffix = hashlib.sha256(times.tobytes()).hexdigest()[:12]
    snapshot = OUT/"trimmed"/(kind+"_"+sym+"_"+suffix+".npy")
    if not local and snapshot.exists():
        log.append((str(snapshot), a.digest(snapshot)))
        data.append(np.load(snapshot, allow_pickle=False))
    for path in ([] if data else source.cache_files(kind, sym)):
        if path.exists():
            log.append((str(path), a.digest(path)))
            with np.load(path, allow_pickle=False) as z:
                stamp = z["t"]
                if not len(stamp):
                    continue
                assert (np.diff(stamp) >= 0).all()
                if kind == "F":
                    idx = np.arange(len(stamp))
                else:
                    lag = STEP*np.arange(1, 5) if kind == "S" else np.array([STEP, 10*MIN])
                    idx = np.unique(np.searchsorted(stamp, times[:, None]-lag))
                    idx = idx[idx < len(stamp)]
                data.append(np.column_stack([stamp[idx], *[z[k][idx] for k in FIELDS[kind][1:]]]))
    data.extend(files)
    if not data:
        return np.empty((0, len(FIELDS[kind])))
    values = np.concatenate(data)
    # Later supplements take precedence over prior caches at the same timestamp.
    _, rows = np.unique(values[::-1, 0], return_index=True)
    result = values[::-1][rows]
    if local:
        np.save(snapshot, result)
    return result


def lookup(data, times):
    out = np.full((*times.shape, data.shape[1]-1), np.nan)
    if len(data):
        idx = np.searchsorted(data[:, 0], times).clip(0, len(data)-1)
        ok = data[idx, 0] == times
        out[ok] = data[idx[ok], 1:]
    return out


def spot_votes(data, times, closes):
    bars = lookup(data, times[:, None]-STEP*np.arange(4, 0, -1))
    price, q, buy = bars.transpose(2, 0, 1)
    valid = (np.isfinite(bars).all((1, 2)) & ((q > 0) & (buy >= 0) & (buy <= q)).all(1)
             & np.isclose(price, closes, rtol=1e-5, atol=1e-12).all(1))
    strong = ((buy*2 > q).sum(1) >= 3) & (2*buy.sum(1) > q.sum(1))
    return np.where(valid, strong, NA)


def derivative_votes(data, times, rising):
    first = lookup(data, times-STEP)
    last = lookup(data, times-10*MIN)
    valid = np.isfinite(first) & np.isfinite(last) & (first > 0) & (last > 0)
    oi = np.where(valid[:, 0], rising & (last[:, 0] > first[:, 0]), NA)
    leading = (last[:, 1] > first[:, 1]) & (last[:, 1]*first[:, 2] > last[:, 2]*first[:, 1])
    large = np.where(valid[:, 1:].all(1), leading, NA)
    covering = np.where(valid[:, 0], rising & (last[:, 0] < first[:, 0]), NA)
    return oi, large, covering


def funding_votes(data, times):
    if not len(data):
        return np.full(len(times), NA)
    ix = np.searchsorted(data[:, 0], times, side="left")-1
    rate = data[ix, 1]
    valid = (ix >= 0) & (times-data[ix, 0] <= DAY//2) & np.isfinite(rate)
    return np.where(valid, rate <= .0001, NA)


def journal(name, log):
    path = ROOT/"leader_history"/(name+".jsonl")
    log.append((str(path), a.digest(path)))
    records = {}
    with path.open(encoding="utf8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                records[row["k"]] = row["v"]
    return records


def leaders(profits, accounts, cutoff):
    candidates = []
    for user, series in profits.items():
        if not series or series[0][0] >= cutoff:
            continue
        past = [p for p in series if cutoff-45*DAY <= p[0] < cutoff]
        if past and past[-1][1] > 0:
            candidates.append((-past[-1][1], user))
    return [u for _, u in sorted(candidates)[:200] if u in accounts and accounts[u]["complete"]
            and accounts[u]["first"] is not None and accounts[u]["first"] < cutoff]


def wallet_flow(fills, times, prices, multiplier=1, span=DAY):
    # startPosition is observed at each fill. No next fill after an entry is read.
    stamps, position, px = np.asarray(fills, float).T
    assert (np.diff(stamps) >= 0).all()
    stop = np.searchsorted(stamps, times)-1
    start = np.searchsorted(stamps, times-span)-1
    lo = np.maximum(start, 0)
    delta = np.maximum(position[stop], 0)-np.maximum(position[lo], 0)
    observed = (stop > lo) & (np.abs(px[stop]/multiplier/prices-1) <= .10)
    return observed, observed & (delta > 0), observed & (delta < 0)

def observations(d, plans):
    pairs = np.column_stack([d["sid"], d["times"][:, 0]*STEP])
    ii = np.flatnonzero(plans["D"] >= 0)
    extra = np.column_stack([d["sid"][ii], d["times"][ii, plans["D"][ii]]*STEP])
    return np.unique(np.vstack([pairs, extra]), axis=0)


def histories(d, points):
    bars = st.w.OUT/"bars.npz"
    assert a.digest(bars) == st.read("inputs")["bars"]
    close = np.full((len(points), 4), np.nan)
    opening = np.empty(len(points))
    with np.load(bars, allow_pickle=False) as archive:
        for sid, symbol in enumerate(d["symbols"]):
            idx = np.flatnonzero(points[:, 0] == sid)
            if len(idx):
                frames = archive[symbol]
                times = points[idx, 1]
                j = np.searchsorted(frames[:, 0], times)
                assert (frames[j, 0] == times).all() and (frames[j-4, 0] == times-4*STEP).all()
                close[idx] = frames[j[:, None]-np.arange(4, 0, -1), 4]
                opening[idx] = frames[j-1, 1]
    return close, opening


def wallet_input(points, names, close, span=DAY):
    log = []
    profits, accounts = journal("profits", log), journal("fills", log)
    clock = points[:, 1]
    months = clock.astype("datetime64[ms]").astype("datetime64[M]")
    by_name = {str(sym): sid for sid, sym in enumerate(names)}
    counts = np.zeros((len(points), 3), int)
    history = {}
    for month in np.unique(months):
        cut = int(month.astype("datetime64[ms]").astype(int))
        if cut < 1672531200000:
            continue
        cohort = leaders(profits, accounts, cut)
        history[str(month)] = len(cohort)
        ids = np.flatnonzero(months == month)
        by_coin = {sid: ids[points[ids, 0] == sid] for sid in np.unique(points[ids, 0])}
        for user in cohort:
            seen = set()
            for coin, fills in accounts[user]["fills"].items():
                mult = 1000 if coin.startswith("k") else 1
                symbol = (coin[1:] if mult == 1000 else coin)+"USDT"
                sid = by_name.get(symbol)
                if sid not in by_coin or sid in seen or len(fills) < 2:
                    continue
                idx = by_coin[sid]
                if fills[0][0] >= clock[idx].max() or fills[-1][0] < clock[idx].min()-span:
                    continue
                seen.add(sid)
                observed = wallet_flow(fills, clock[idx], close[idx, -1], mult, span)
                counts[idx] += np.column_stack(observed)
    save("cohort" if span == DAY else "cohort_week", dict(profit_series=len(profits), accounts=len(accounts),
                        complete=sum(q["complete"] for q in accounts.values()), months=history, hashes=log))
    return counts


def prepare_week():
    with np.load(OUT/"points.npz", allow_pickle=False) as z:
        counts = wallet_input(z["points"], z["names"], z["close"], 7*DAY)
    print("week", (counts[:, 0] >= 2).sum(), (counts[:, 1] >= 2).sum(), flush=True)
    np.save(OUT/"week.npy", counts)


def prepare():
    OUT.mkdir(exist_ok=True, parents=True)
    d, plans = source.base()
    points = observations(d, plans)
    close, opening = histories(d, points)
    counts = wallet_input(points, d["symbols"], close)
    print("wallet rows", len(points), np.sum(counts[:, 0] >= 1), np.sum(counts[:, 0] >= 2),
          np.sum(counts[:, 1] >= 2), flush=True)
    np.savez(OUT/"points.npz", points=points, names=d["symbols"], close=close, opening=opening, counts=counts)


def market_data(local, loaded=None):
    (OUT/"trimmed").mkdir(exist_ok=True)
    with np.load(OUT/"points.npz", allow_pickle=False) as z:
        points, names, close, opening, counts = (z[k] for k in ("points", "names", "close", "opening", "counts"))
    files, log = loaded if loaded is not None else ({}, [])
    if not local:
        supplement(files, log, archives()-{Path(k) for k, digest in log})
    mapping = source.symbols()
    flags = np.full((len(points), 6), NA, np.int8)
    flags[:, 4] = np.where(counts[:, 0] >= 2, (counts[:, 1] >= 2) & (counts[:, 1] > counts[:, 2]), NA)
    for sid, sym in enumerate(names):
        idx = np.flatnonzero(points[:, 0] == sid)
        if not len(idx):
            continue
        times = points[idx, 1]
        for kind, ticker in (("S", str(sym)), ("O", mapping.get(sym)), ("F", mapping.get(sym))):
            if ticker is None:
                continue
            data = read_market(kind, ticker, files.get((kind, ticker), []), log, times, local)
            if kind == "S":
                flags[idx, 0] = spot_votes(data, times, close[idx])
            elif kind == "O":
                flags[idx, 1], flags[idx, 3], flags[idx, 5] = derivative_votes(data, times, close[idx, -1] > opening[idx])
            else:
                flags[idx, 2] = funding_votes(data, times)
        if sid % 100 == 0:
            print(sid, (flags >= 0).sum(0), flush=True)
    label = "local" if local else "external"
    np.savez(OUT/(label+".npz"), points=points, flags=flags, names=names, counts=counts)
    save(label+"_manifest", dict(files=log, inputs=st.read("inputs"), votes=a.digest(OUT/(label+".npz")),
                                 points=a.digest(OUT/"points.npz")))
    print(label, (flags >= 0).sum(0), flush=True)


def masks(flags, key):
    if key == "partial":
        available = (flags[:, :5] >= 0).sum(1)
        yes = (flags[:, :5] == 1).sum(1)
        valid = available >= 2
    else:
        cols = [(VOTES+"C").index(k) for k in key]
        votes = flags[:, cols]
        valid = (votes >= 0).all(1)
        yes = (votes == 1).sum(1)
        available = len(cols)
    return valid, valid & (yes*2 > available), valid & (yes == available), valid & (yes == 0)


def features(points, d, idx, col):
    labels = points[:, 0]*1000000+points[:, 1]//STEP
    requested = d["sid"][idx]*1000000+d["times"][idx, col]
    ix = np.searchsorted(labels, requested)
    assert np.array_equal(labels[ix], requested)
    return ix


def summarize(obs, mask, reference=None):
    early = mask & obs["early"]
    known = mask & obs["known"]
    net = obs["net"]
    sold = mask & obs["sold"]
    bad = sold & known & ~early
    week = mask & obs["week"]
    keys = obs["keys"]
    growth = obs["growth"]
    sets = dict(unique=set(keys[early]), unique30=set(keys[early & (growth >= 1.30)]),
                unique60=set(keys[early & (growth >= 1.60)]), cycles=set(keys[early & sold & obs["hit"]]))
    q = dict(signals=mask.sum(), pairs=len(np.unique(obs["sid"][mask])), known=known.sum(),
             unknown=(mask & ~known).sum(), early=early.sum(), precision=v.ratio(early.sum(), known.sum()),
             sold=sold.sum(), pending=(mask & ~sold).sum(), mean=v.mean(net[sold]),
             early_sold=(early & sold).sum(), early_mean=v.mean(net[early & sold]),
             bad_sold=bad.sum(), non_early_mean=v.mean(net[bad]), n7=week.sum(), mean7=v.mean(obs["r7"][week]))
    for k, values in sets.items():
        q[k] = len(values)
        q["keep_"+k] = len(values & reference[k]) if reference is not None else len(values)
    return q, sets


def control(obs, valid, high):
    chosen = high.astype(float)
    expected = v.inclusion(obs["bucket"], valid, high)
    assert np.isclose(expected.sum(), chosen.sum())
    result = {}
    for label, known, outcome in (("precision", obs["known"], obs["early"]), ("mean", obs["sold"], obs["net"])):
        prob = expected*known
        n = prob.sum()
        result[label+"_num"] = (prob*outcome).sum()
        result[label+"_den"] = n
        result[label] = v.ratio(result[label+"_num"], n)
        lo, hi = None, None
        if n > 0 and (high & known).sum() and np.unique(obs["month"][high & known]).size >= 2:
            actual = v.draws(chosen*known, obs["month"], outcome, obs["weights"])
            ctrl = v.draws(prob, obs["month"], outcome, obs["weights"])
            lo, hi = v.interval(actual-ctrl)
        result[label+"_low"] = lo
        result[label+"_high"] = hi
    return result


def same_bar(obs, valid, high):
    buckets = obs["bar_bucket"]
    peers = np.bincount(buckets[valid & ~high], minlength=buckets.max()+1)
    matched = control(dict(obs, bucket=buckets), valid, high)
    return dict(alternatives=(high & (peers[buckets] > 0)).sum(),
                **{"bar_"+k: v0 for k, v0 in matched.items()})


def paired(obs, selected):
    result = {}
    for label, valid, y in (("precision", obs["known"], obs["early"]), ("mean", obs["sold"], obs["net"])):
        before = v.draws(valid.astype(float), obs["month"], y, obs["weights"])
        after = v.draws((valid & selected).astype(float), obs["month"], y, obs["weights"])
        result["veto_"+label+"_low"], result["veto_"+label+"_high"] = v.interval(after-before)
    return result


def verdict(base, covered, priority, veto, ctrl):
    retention = all(base[k] and veto["keep_"+k] >= .95*base[k] for k in prev.SETS)
    priority_ok = (ctrl["precision_low"] is not None and ctrl["mean_low"] is not None
                   and ctrl["precision_low"] > 0 and ctrl["mean_low"] > 0
                   and priority["non_early_mean"] is not None
                   and priority["non_early_mean"] >= covered["non_early_mean"])
    changed = base["sold"]-veto["sold"]
    veto_ok = (retention and veto["precision"] > base["precision"] and veto["mean"] > base["mean"]
               and veto["non_early_mean"] >= base["non_early_mean"])
    return dict(priority="UNKNOWN" if priority["sold"] < 100 else ("PASS" if priority_ok else "FAIL"),
                veto="UNKNOWN" if not changed else ("PASS" if veto_ok else "FAIL"),
                retention=retention, withheld_sales=changed)


def observe(d, idx, col, hi, month, weights):
    x = d["desc"][idx, col]
    known = (x[:, t.RESET] >= 0) & (x[:, t.RESET] <= hi)
    early = known & (x[:, t.PEAK] > 0)
    sold = (x[:, t.SALE] < hi) & np.isfinite(x[:, t.NET])
    return dict(known=known, early=early, sold=sold, net=np.where(sold, x[:, t.NET], 0.),
                week=(d["times"][idx, col]+42 < hi) & np.isfinite(x[:, t.WEEK]), r7=x[:, t.WEEK],
                hit=x[:, t.HIT] == 1, growth=x[:, t.TOP]/x[:, t.PRICE], sid=d["sid"][idx],
                keys=d["sid"][idx]*1000000+x[:, t.PEAK], month=month[idx], weights=weights,
                bucket=(month[idx]*3+d["source"][idx])*5+col,
                bar_bucket=np.unique((d["times"][idx, col]*3+d["source"][idx])*5+col, return_inverse=True)[1])


def period(d, plans, points, flags, name, lo, hi, rows, controls):
    prev_report = json.loads((prev.OUT/(name+".json")).read_bytes())
    stamp = d["times"][:, 0]
    window = (stamp >= lo) & (stamp < hi)
    month = (stamp*STEP).astype("datetime64[ms]").astype("datetime64[M]").astype(int)
    month -= month[window].min()
    n = month[window].max()+1
    weights = np.random.default_rng(e.SEED).multinomial(n, np.ones(n)/n, size=5000).astype(float)
    for rule, plan in plans.items():
        for group, mask in c.groups(d["source"] == 2).items():
            idx = st.cohort(d, plan, mask & window, hi)
            col = plan[idx]
            f = flags[features(points, d, idx, col)]
            obs = observe(d, idx, col, hi, month, weights)
            base, reference = summarize(obs, np.ones(len(idx), bool))
            for metric in ("signals", "known", "early", "sold", "mean", *prev.SETS):
                assert np.isclose(base[metric], prev_report[group][rule][metric]), (group, rule, metric)
            tags = dict(period=name, policy=rule, source=group)
            rows.append(dict(**tags, votes="base", cohort="all", **base))
            for key in KEYS+["partial", "C"]:
                valid, high, every, reject = masks(f, key)
                cohorts = dict(covered=valid, priority=high, standard=valid & ~high, unavailable=~valid,
                               unanimous=every, veto=~reject)
                scores = {}
                for kind, subset in cohorts.items():
                    q, _ = summarize(obs, subset, reference)
                    scores[kind] = q
                    rows.append(dict(**tags, votes=key, cohort=kind, **q))
                for metric in ("signals", "known", "early", "sold"):
                    assert sum(scores[k][metric] for k in ("priority", "standard", "unavailable")) == base[metric]
                ctrl = control(obs, valid, high)
                gate = verdict(base, scores["covered"], scores["priority"], scores["veto"], ctrl)
                controls.append(dict(**tags, votes=key, **ctrl, **gate, **paired(obs, ~reject),
                                     **same_bar(obs, valid, high)))
    print(name, len(rows), flush=True)


def details(d, plans, points, flags, counts):
    ledger = []
    pairs = []
    for rule, plan in plans.items():
        idx = np.flatnonzero(plan >= 0)
        col = plan[idx]
        pos = features(points, d, idx, col)
        f = flags[pos]
        stamps = d["times"][idx, col]*STEP
        assets = d["sid"][idx]
        for sid, sym in enumerate(d["symbols"]):
            local = assets == sid
            record = dict(symbol=sym, policy=rule, candidates=local.sum())
            for key in (*VOTES, "SOFL", "SOFLW", "partial"):
                valid, high, _, _ = masks(f[local], key)
                record[key+"_known"] = valid.sum()
                record[key+"_high"] = high.sum()
            pairs.append(record)
        for i, row in enumerate(idx):
            x = d["desc"][row, col[i]]
            ledger.append(dict(id=row, policy=rule, source="B" if d["source"][row] == 2 else "P6",
                               symbol=d["symbols"][assets[i]], open_utc=a.iso(int(stamps[i])),
                               delay=int(t.LAGS[col[i]]*4), **dict(zip(VOTES+"C", f[i])),
                               observed=counts[pos[i], 0], increases=counts[pos[i], 1], reductions=counts[pos[i], 2],
                               early=int(x[t.PEAK] > 0) if x[t.RESET] >= 0 else "",
                               net=x[t.NET] if np.isfinite(x[t.NET]) else ""))
    export("signals", ledger)
    export("pairs", pairs)


def sensitivity(d, plans, points, flags):
    week = np.load(OUT/"week.npy", allow_pickle=False)
    assert json.loads((OUT/"cohort_week.json").read_bytes()) == json.loads((OUT/"cohort.json").read_bytes())
    records = []
    stamp = d["times"][:, 0]
    for period_name, (lo, hi) in t.periods().items():
        window = (stamp >= lo) & (stamp < hi)
        month = (stamp*STEP).astype("datetime64[ms]").astype("datetime64[M]").astype(int)
        month -= month[window].min()
        n = int(month[window].max()+1)
        weights = np.random.default_rng(e.SEED).multinomial(n, np.ones(n)/n, size=5000).astype(float)
        for rule, plan in plans.items():
            for group, eligible in c.groups(d["source"] == 2).items():
                idx = st.cohort(d, plan, eligible & window, hi)
                col = plan[idx]
                pos = features(points, d, idx, col)
                obs = observe(d, idx, col, hi, month, weights)
                reference = summarize(obs, np.ones(len(idx), bool))[1]
                f = flags[pos].copy()
                for days in (1, 7):
                    if days == 7:
                        seen, inc, dec = week[pos].T
                        f[:, 4] = np.where(seen >= 2, (inc >= 2) & (inc > dec), NA)
                    complete, joint, _, _ = masks(f, VOTES)
                    alone, wallets, _, _ = masks(f, "W")
                    four = masks(f, "SOFL")[1] & complete
                    for key, valid, high in (("W", alone, wallets), ("SOFLW", complete, joint),
                                             ("SOFL_same", complete, four)):
                        ctrl = control(obs, valid, high)
                        rec = summarize(obs, high, reference)[0]
                        records.append(dict(period=period_name, policy=rule, source=group, days=days,
                                            votes=key, eligible=valid.sum(), **rec,
                                            **{"ctrl_"+k: value for k, value in ctrl.items()}))
    export("sensitivity", records)


def replay(label="external"):
    d, plans = source.base()
    meta = json.loads((OUT/(label+"_manifest.json")).read_bytes())
    assert a.digest(OUT/(label+".npz")) == meta["votes"]
    assert st.read("inputs") == meta["inputs"]
    with np.load(OUT/(label+".npz"), allow_pickle=False) as z:
        assert np.array_equal(z["names"], d["symbols"]) and len(z["names"]) == 659
        points, flags, counts = z["points"], z["flags"], z["counts"]
    rows, controls = [], []
    for name, (lo, hi) in t.periods().items():
        period(d, plans, points, flags, name, lo, hi, rows, controls)
    assert len(controls) == 990 and len(rows) == 5970
    results = {}
    for policy in plans:
        for mode in ("priority", "veto"):
            outcome = {}
            for key in KEYS+["partial", "C"]:
                states = [q[mode] for q in controls if q["policy"] == policy and q["source"] == "union"
                          and q["period"] in st.LATE and q["votes"] == key]
                assert len(states) == 2
                outcome[key] = "UNKNOWN" if "UNKNOWN" in states else ("PASS" if set(states) == {"PASS"} else "FAIL")
            results[policy+"_"+mode] = outcome
            print(policy, mode, [k for k in outcome if outcome[k] == "PASS"], flush=True)
    save(label+"_gates", results)
    export(label+"_matrix", rows)
    export(label+"_controls", controls)
    if label == "external":
        sensitivity(d, plans, points, flags)
        details(d, plans, points, flags, counts)


if __name__ == "__main__":
    prepare()
    prepare_week()
    market_data(True)
    market_data(False)
    replay()
