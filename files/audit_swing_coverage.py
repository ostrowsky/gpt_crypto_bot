"""Frozen offline study. See docs/specs/swing-coverage.md."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import sys

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_swing_dual as d
from audit_swing_dual import a, f, r

OUT = a.ROOT / ".runtime/swing_coverage_20261217"
ROOT = a.ROOT.parent / "claude_crypto_bot/trader/runtime"
SKIP = set(("USDC BUSD TUSD USDP PAX FDUSD DAI UST USTC USDS USDSB SUSD EUR GBP AUD AEUR EURI USD1 XUSD "
            "BFUSD USDE RLUSD U PAXG XAUT WBTC WBETH BTCST PYUSD TRY BRL ZAR UAH PLN RON ARS JPY MXN COP CZK").split())
ARMS = [i+j for i in "RXU" for j in "PLH"]


def save(key, value):
    (OUT/(key+".json")).write_text(json.dumps(value, allow_nan=False), encoding="utf8")


def aggregate(z):
    t = z["t"]
    rows = np.flatnonzero(t % a.STEP == 0)
    rows = rows[rows+15 < len(t)]
    sub = rows[:, None]+np.arange(16)
    sub = sub[(np.diff(t[sub], axis=1) == a.STEP//16).all(axis=1)]
    return np.column_stack((t[sub[:, 0]], z["o"][sub[:, 0]], z["h"][sub].max(1),
                            z["l"][sub].min(1), z["c"][sub[:, -1]]))


def prepare():
    OUT.mkdir(exist_ok=True)
    design = d.c.read("inputs")["sources"]
    paths = defaultdict(list)
    for q in ("history_bh", "history"):
        for path in sorted((ROOT/q).glob("*USDT_15m.npz")):
            sym = path.name[:-8]
            leveraged = sym.endswith(("UPUSDT", "DOWNUSDT", "BULLUSDT", "BEARUSDT"))
            if sym in design or sym[:-4] in SKIP or (leveraged and sym not in ("JUPUSDT", "SYRUPUSDT")):
                continue
            paths[sym].append(path)
    assert paths and len(design) == 105

    def read(sym):
        if sym in design:
            path = a.CACHE/sym/"4h.npz"
            tail = d.c.OUT/"binance_tail"/(sym+".json")
            assert a.digest(path) == design[sym]["archive"] and a.digest(tail) == design[sym]["tail"]
            with np.load(path, allow_pickle=False) as z:
                bars = np.column_stack([z[k] for k in "tohlc"])
                bars = bars[bars[:, 0]+a.STEP <= int(z["requested_end_ms"])]
            extra = np.array([v[:5] for v in json.loads(tail.read_bytes())
                              if int(v[6]) < a.ms(d.c.END)], float).reshape(-1, 5)
            bars = np.vstack((bars, extra[extra[:, 0] > bars[-1, 0]]))
            src = design[sym]
        else:
            groups, src = [], {}
            for path in paths[sym]:
                with np.load(path, allow_pickle=False) as z:
                    groups.append(aggregate(z))
                src[path.parent.name] = a.digest(path)
            bars = np.vstack(groups)
        _, ix, count = np.unique(bars[:, 0], return_index=True, return_counts=True)
        bars = bars[ix[count == 1]]
        ok = (np.isfinite(bars).all(1) & (bars[:, 3] > 0) & (bars[:, 2] >= np.maximum(bars[:, 1], bars[:, 4]))
              & (bars[:, 3] <= np.minimum(bars[:, 1], bars[:, 4])))
        return bars[ok], src

    names = sorted(set(paths) | set(design))
    sources, arrays = {}, {}
    with ThreadPoolExecutor(max_workers=5) as pool:
        for i, (sym, (bars, src)) in enumerate(zip(names, pool.map(read, names))):
            if not len(bars):
                continue
            arrays[sym] = bars
            sources[sym] = dict(files=src, design=sym in design, bars=len(bars),
                                start=a.iso(bars[0, 0]), end=a.iso(bars[-1, 0]+a.STEP))
            if i % 100 == 0:
                print(i, ascii(sym), flush=True)
    np.savez(OUT/"bars.npz", **arrays)
    save("manifest", dict(sources=sources, digest=a.digest(OUT/"bars.npz")))
    print(len(arrays), sum(map(len, arrays.values())), flush=True)


def flags(p):
    cols = {k: p[k][:, None] for k in ("c", "low_bar", "sd")}
    core = d.signals(cols)[1][:, 0]
    c, low, sd = p["c"], p["low_bar"], p["sd"]
    high = f.prior(c, 12, np.max)
    bottom = np.minimum(f.prior(c, 11, np.min), c)
    prior = r.lag(f.prior(c, 42, np.max), 11)
    gain = np.log(c/bottom)
    turn = (np.log(prior/bottom) >= 2.5*sd) & (gain >= .4*sd) & (gain <= 1.25*sd)
    base = (c > high) & (np.log(high/f.prior(c, 12, np.min)) <= 1.5*sd)
    extra = ((turn | base) & (low > r.lag(low, 1)) & (c > f.prior(c, 3, np.max))
             & (gain <= 1.5*sd))
    extra[1:] = extra[1:] & ~extra[:-1]
    return core, extra


def exits(p, e, end):
    c, atr = p["c"], p["atr"]
    peak = buy = p["o"][e]
    sd = p["sd"][e-1]
    arm = buy*max(1.08, np.exp(4*sd))
    protect = buy*max(1.05, np.exp(2.5*sd))
    floor = buy-4*atr[e-1]
    first = None
    for j in range(e, end-1):
        peak = max(peak, c[j])
        floor = max(floor, peak-4*atr[j])
        if peak >= arm:
            floor = max(floor, buy+.85*(peak-buy))
        if first is None and peak >= protect and c[j] < buy+.92*(peak-buy):
            first = j+1
        if c[j] < floor:
            return j+1, first or j+1
    return None, first


def fills(pair, rule, end):
    patient, lock = pair
    x = lock if rule == "L" else patient
    y = lock if rule == "H" else x
    return tuple(i if i is not None and i < end else None for i in (y, x))


def grade(p, e, y, x, leg, known):
    if x is None or e > known:
        return -1
    if leg is None:
        return 0
    b, k, _ = leg
    price = (p["o"][y]+p["o"][x])*.5
    early, timed, full = a.hit(leg, p["c"][b], p["c"][k], e, x, p["o"][e], price)
    if not early:
        return 0
    return 1 if not timed or abs(y-k-1) > 6 else 2+int(full)


def window(p, sym, start, end, entries, pool, paths, acc):
    start = max(start, p["warm"])
    if end <= start+1:
        return
    legs, known = a.swings(p["c"][start:end], p["sd"][start:end])
    lookup = {}
    for low, peak, third in legs:
        leg = low+start, peak+start, third+start
        for j in range(leg[0]+1, leg[2]+1):
            lookup[j] = leg
    acc["trends"] += len(legs)
    acc["pairs"].add(sym)
    # Exact expected number of distinct successes from independent draws
    # with replacement. Multiple draws within the same leg count only once.
    controls = {}
    for key in ARMS:
        source, rule = key
        free = start+1
        counts = defaultdict(int)
        for e, core, extra in entries:
            if e < free or e >= end or (source == "R" and not core) or (source == "X" and not extra):
                continue
            y, x = fills(paths[e], rule, end)
            leg = lookup.get(e)
            g = grade(p, e, y, x, leg, known+start)
            t = p["t"]
            cutoff = int(t[end-1])+1
            acc[key].append((int(t[e]), int(not core), sym, int(t[y]) if y else cutoff,
                             int(t[x]) if x else cutoff, cutoff, g, int(t[leg[1]]) if g > 0 else 0))
            counts[p["month"][e]] += 1
            free = max(e+6, x+1 if x else end)
        misses = defaultdict(lambda: 1.)
        for mo, n in counts.items():
            if (mo, rule) not in controls:
                total = resolved = 0
                wins = defaultdict(int)
                for i in pool[mo]:
                    if not start < i < end:
                        continue
                    y, x = fills(paths[i], rule, end)
                    g = grade(p, i, y, x, lookup.get(i), known+start)
                    total += 1
                    resolved += g >= 0
                    if g == 3:
                        wins[lookup[i][1]] += 1
                controls[mo, rule] = total, resolved, wins
            total, resolved, wins = controls[mo, rule]
            assert total > 0
            acc["null"][key][0] += n*resolved/total
            for peak, hits in wins.items():
                misses[peak] *= (1-hits/total)**n
        acc["null"][key][1] += sum(1-v for v in misses.values())


def analyze(sym, bars, runs):
    times = (bars[:, 0]/a.STEP).astype('int64')
    for segment in np.split(bars, np.flatnonzero(np.diff(times) != 1)+1):
        if len(segment) < 366:
            continue
        t, o, high, low, c = segment.T
        t = t.astype('int64')
        p = a.indicators(t, c, high, low)
        if not np.isfinite(p["sd"]).any():
            continue
        p.update(o=o, c=c, low_bar=low, t=t//a.STEP, warm=int(np.argmax(np.isfinite(p["sd"]))),
                 month=t.astype("datetime64[ms]").astype("datetime64[M]").astype(int))
        core, extra = flags(p)
        entries = [(int(i+1), bool(core[i]), bool(extra[i])) for i in np.flatnonzero((core | extra)[:-1])]
        months = {p["month"][e] for e, *_ in entries}
        pool, paths = defaultdict(list), {}
        if entries:
            up = (c[1:-1] > c[:-2]) & (low[1:-1] > low[:-2]) & np.isfinite(p["sd"][1:-1])
            for e in np.flatnonzero(up)+2:
                if p["month"][e] in months:
                    pool[p["month"][e]].append(int(e))
                    paths[int(e)] = exits(p, int(e), len(c))
        for lo, hi, acc in runs:
            start, end = np.searchsorted(p["t"], [lo, hi])
            window(p, sym, int(start), int(end), entries, pool, paths, acc)


def windows(bars):
    first = int(min(v[0, 0] for v in bars.values()))//a.STEP
    end = int(max(v[-1, 0] for v in bars.values()))//a.STEP+1
    i, j = (a.ms(day)//a.STEP for day in ("2024-01-01", "2026-01-01"))
    return dict(full=(first, end), discovery=(first, i), validation=(i, j),
                test=(j, end), continuous=(i, end))


def study():
    manifest = json.loads((OUT/"manifest.json").read_bytes())
    assert a.digest(OUT/"bars.npz") == manifest["digest"]
    with np.load(OUT/"bars.npz", allow_pickle=False) as data:
        for group in ("external", "design"):
            bars = {s: data[s] for s, v in manifest["sources"].items() if v["design"] == (group == "design")}
            runs = {}
            for name, (lo, hi) in windows(bars).items():
                acc = {k: [] for k in ARMS}
                acc.update(pairs=set(), trends=0, null={k: [0., 0.] for k in ARMS})
                runs[name] = lo, hi, acc
            for i, (sym, data4) in enumerate(bars.items()):
                if i % 100 == 0:
                    print(group, i, flush=True)
                analyze(sym, data4, runs.values())
            for name, (lo, hi, acc) in runs.items():
                acc["pairs"] = len(acc["pairs"])
                save(group+"_"+name, acc)
                print(group, name, acc["trends"], len(acc["RP"]), len(acc["UP"]), flush=True)


def account(orders, prices, lo, hi, cost, writeoff=False):
    # y and x are first and final fills. A cutoff is the first unavailable bar.
    cash = peak = 10000.
    dd = 0.
    active, accepted = {}, []
    interrupted = pos = 0
    orders = sorted(orders)
    for t in range(lo, hi+1):
        for sym, (qty, y, x, cutoff) in list(active.items()):
            if t == x:
                if x == cutoff:
                    interrupted += int(t < hi)
                    price = 0. if writeoff and t < hi else prices[sym][1][t-1]
                else:
                    price = prices[sym][0][t]
                cash += qty*price*(1-cost)
                del active[sym]
            elif t == y:
                cash += .5*qty*prices[sym][0][t]*(1-cost)
                active[sym] = qty*.5, y, x, cutoff
        initial = cash+sum(v[0]*prices[s][0][t]*(1-cost) for s, v in active.items())
        equity = initial
        while pos < len(orders) and orders[pos][0] == t:
            ticket = orders[pos]
            pos += 1
            _, _, sym, y, x, cutoff, _, _ = ticket
            if len(active) >= 10 or cash <= 1e-9 or sym in active:
                continue
            paid = min(.1*initial, cash)
            qty = paid/(prices[sym][0][t]*(1+cost))
            cash -= paid
            equity -= paid*(1-(1-cost)/(1+cost))
            active[sym] = qty, y, x, cutoff
            accepted.append(ticket)
        assert cash >= 0 and len(active) <= 10 and np.isfinite(equity)
        peak = max(peak, equity)
        dd = max(dd, 1-equity/peak)
    assert not active and pos == len(orders)
    return dict(net=cash/10000-1, dd=dd, interrupted=interrupted), accepted


def score(orders):
    ids = [{(v[2], v[7]) for v in orders if v[6] >= grade} for grade in (1, 2, 3)]
    known = sum(v[6] >= 0 for v in orders)
    return dict(entries=len(orders), known=known, early=len(ids[0]), timed=len(ids[1]),
                full=len(ids[2]), precision=a.ratio(len(ids[2]), known))


def verdict(data, key):
    if key == "RP":
        return "reference"
    for name in ("validation", "test"):
        rows = data["external"][name]["arms"]
        s, base = rows[key], rows["RP"]
        if s["known"] < 100 or s["random"] is None:
            return "unknown"
        if s["full"] <= base["full"] or s["precision"] <= max(s["random"], base["precision"]):
            return "reject"
    return "shadow_only"


def explain(bars, evidence, lo, hi):
    """Nested rejection counts on completed legs, never used to choose entries."""
    keys = ("R", "U")
    caught = {key: {(v[2], v[7]) for v in evidence[key+"P"] if v[6] > 0} for key in keys}
    counts = defaultdict(int)
    for sym, raw in bars.items():
        for part in np.split(raw, np.flatnonzero(np.diff(raw[:, 0]) != a.STEP)+1):
            if len(part) < 366 or part[-1, 0] < lo*a.STEP:
                continue
            t, _, h, l, c = part.T
            sd = a.indicators(t, c, h, l)["sd"]
            valid = np.flatnonzero(np.isfinite(sd) & (t >= lo*a.STEP) & (t < hi*a.STEP))
            if not len(valid):
                continue
            start, end = int(valid[0]), int(valid[-1])+1
            for b, top, third in a.swings(c[start:end], sd[start:end])[0]:
                b, top, third = b+start, top+start, third+start
                k = sym, int(t[top])//a.STEP
                if k in caught["R"]:
                    counts["retained" if k in caught["U"] else "lost"] += 1
                    continue
                counts["new" if k in caught["U"] else "missed"] += 1
                e = np.arange(b+1, third+1)
                px = part[e, 1]
                e = e[(px >= c[b]) & (px <= c[b]*(c[top]/c[b])**(1/3))]
                if not len(e):
                    counts["price"] += 1
                    continue
                prev = e[sd[e-2] <= .03]-2
                if not len(prev):
                    counts["volatility"] += 1
                elif not any(np.log(c[j-53:j-11].max()/c[j-11:j+1].min()) >= 3*sd[j] for j in prev):
                    counts["drop"] += 1
                else:
                    counts["other"] += 1
    assert sum(counts[k] for k in ("retained", "lost", "new", "missed")) == evidence["trends"]
    assert counts["retained"]+counts["lost"] == len(caught["R"])
    assert counts["retained"]+counts["new"] == len(caught["U"])
    return dict(counts)


def summarize():
    manifest = json.loads((OUT/"manifest.json").read_bytes())
    assert a.digest(OUT/"bars.npz") == manifest["digest"]
    data = {}
    with np.load(OUT/"bars.npz", allow_pickle=False) as cache:
        btc = cache["BTCUSDT"]
        for group in ("external", "design"):
            bars = {s: cache[s] for s, v in manifest["sources"].items() if v["design"] == (group == "design")}
            prices = {}
            for sym, z in bars.items():
                times = (z[:, 0]/a.STEP).astype(int)
                marks = np.full((2, times[-1]+1), np.nan)
                marks[:, times] = z[:, [1, 4]].T
                prices[sym] = marks[0], marks[1]
            data[group] = {}
            for name, (lo, hi) in windows(bars).items():
                z = json.loads((OUT/(group+"_"+name+".json")).read_bytes())
                b = btc[(btc[:, 0] >= lo*a.STEP) & (btc[:, 0] < hi*a.STEP)]
                benchmark = b[-1, 4]/b[0, 1]*(1-a.COST)/(1+a.COST)-1
                arms = {}
                for k in ARMS:
                    s = score(z[k])
                    resolved, wins = z["null"][k]
                    s.update(random=a.ratio(wins, resolved), expected=wins, expected_known=resolved)
                    port, fills_ = account(z[k], prices, lo, hi, a.COST)
                    port.update(score(fills_))
                    port["stress"] = account(z[k], prices, lo, hi, 2*a.COST)[0]["net"]
                    port["gap_loss"] = account(z[k], prices, lo, hi, 2*a.COST, True)[0]["net"]
                    arms[k] = dict(s, portfolio=port)
                data[group][name] = dict(start=a.iso(lo*a.STEP), end=a.iso(hi*a.STEP), btc=benchmark,
                                         trends=z["trends"], pairs=z["pairs"], arms=arms)
                if name == "continuous":
                    data[group][name]["reasons"] = explain(bars, z, lo, hi)
                print(group, name, [(k, v["full"]) for k, v in arms.items()], flush=True)
            del prices, bars
    data["verdict"] = {key: verdict(data, key) for key in ARMS}
    save("results", data)
    print(data["verdict"])


if __name__ == "__main__":
    prepare()
    study()
    summarize()
