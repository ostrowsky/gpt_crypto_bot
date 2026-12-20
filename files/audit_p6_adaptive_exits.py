"""Offline factorial exit replay. See docs/specs/p6-adaptive-exits.md."""
import csv
import json
import sys
from pathlib import Path
import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_p6_attribution import OUT as PRIOR, FACTOR, avg, index, ref, t, trail, x

OUT = PRIOR.parent/"p6_adaptive_exits"
RULES = ["".join(k for j, k in enumerate("ABCDE") if bits & (1 << j)) for bits in range(32)]


def defer(p, entry, stop):
    c, low = p["c"], p["l"]
    for due in range(stop, min(stop+6, len(c))):
        if (due-entry < 6 or c[due-1]*FACTOR <= p["o"][entry]
                or low[due-3:due].min() <= low[due-6:due-3].min()):
            return due
    return min(stop+6, len(c))


def choices(p, i, normal, wide, market):
    c = p["c"]
    buy, atr, sd = p["o"][i], p["atr"][i-1], p["sd"][i-1]
    n = len(c)
    a = b = relative = fade = n
    surge = False
    for j in range(i, min(n-1, max(normal, wide)+6)):
        age = j-i+1
        if 2 <= age <= 6 and c[j-1] < buy and c[j] <= buy-atr and c[j] < buy:
            a = min(a, j+1)
        if age >= 3 and c[j] >= buy+2*atr and c[j] > c[j-1] > c[j-2]:
            b = min(b, j+1)
        if age >= 7:
            if np.log(p["o"][j]/p["o"][j-6])-(market[j]-market[j-6]) <= -sd:
                relative = min(relative, j+1)
            surge |= np.log(c[j]/c[j-6]) >= 2*sd
            if surge and c[j] < c[j-1] and c[j]*FACTOR > buy:
                fade = min(fade, j+1)
    adaptive = wide if b <= normal and wide > normal else normal
    stops = {(w, d): defer(p, i, s) if d else s
             for w, s in ((False, normal), (True, adaptive)) for d in (False, True)}
    return np.array([min(stops["B" in key, "D" in key], a if "A" in key else n,
                         relative if "C" in key else n, fade if "E" in key else n)
                     for key in RULES])


def cohort(d):
    meta = json.loads((ref.OUT/"transfer_inputs.json").read_bytes())
    path = ref.OUT/"D.npz"
    assert x.a.digest(path) == meta["hashes"]["D"]
    with np.load(path) as z:
        ids = np.flatnonzero(ref.choose(z, "QVK")[1])
        col = z["plan"][ids]
    raw = np.flatnonzero(d["source"] != 2)
    assert len(raw) == 24684 and len(ids) == 618 and (col >= 0).all()
    rows = np.r_[raw, ids]
    j = np.r_[np.zeros_like(raw), col]
    return dict(start=d["times"][rows, j], watch=d["times"][rows, 0], sid=d["sid"][rows],
                control=np.arange(len(rows)) >= len(raw), desc=d["desc"][rows, j], ids=rows, col=j)


def replay(d, z, market, gaps):
    start = z["start"]
    shape = (len(start), len(RULES))
    sale = np.full(shape, np.inf)
    net = np.full(shape, np.nan)
    hit = np.zeros(shape, bool)
    seen = np.zeros(len(start), int)
    original = {(s, i): due for i, _, s, _, due, *_ in t.e.p6.read("P6_full")}
    jobs = {s: np.flatnonzero(z["sid"] == k) for k, s in enumerate(d["symbols"])}
    symbols = set()
    for sym, p, warm in t.e.life.segments():
        symbols.add(sym)
        first, n = int(p["t"][0]), len(p["c"])
        batch = jobs[sym]
        batch = batch[(start[batch] > first+warm) & (start[batch] < first+n)]
        if not len(batch):
            continue
        origins = t.e.crest.origins(p["c"], p["sd"], warm)
        lookup, known = t.m.labels(p, warm, n)
        wide = dict(p, atr=p["atr"]*1.5)
        for row in batch:
            seen[row] += 1
            i = start[row]-first
            if z["control"][row]:
                stop = t.simple(p, origins, i)
                assert stop+first == z["desc"][row, t.SALE]
                other = t.simple(wide, origins, i)
            else:
                stop, other = trail(p, i, 4), trail(p, i, 6)
                assert stop+first == original.pop((sym, start[row]))
            times = choices(p, i, stop, other, market[first:first+n])
            assert (times > i).all() and times[0] == stop
            truth = t.cap.label(p, i, lookup, known, first)
            buy = p["o"][i]
            assert buy == z["desc"][row, t.PRICE]
            for due in set(times):
                if due >= n:
                    continue
                assert gaps[first+due] == gaps[first+i]
                where = times == due
                price = p["o"][due]
                sale[row, where] = first+due
                net[row, where] = price/buy*FACTOR-1
                hit[row, where] = t.cap.grade(truth, first+due, first+n, buy, price)[0] == 3
    assert not original and (seen == 1).all() and len(symbols) == 659
    return sale, net, hit


def passed(row, base):
    return (base["cycles"] > 0 and row["cycles"]*10 >= base["cycles"]*11
            and row["capture"] >= .47 and row["bad"] >= -.03 and row["net"] > 0
            and row["excess"] > 0 and row["delta"] >= 0)


def summarize(z, market, sale, net, hit):
    start, desc = z["start"], z["desc"]
    excess = net-np.expm1(market[np.where(np.isfinite(sale), sale, 0).astype(int)]-market[start, None])
    old = {(r["rule"], r["period"]): r for r in json.loads((PRIOR/"results.json").read_bytes())}
    rows = []
    for stream in ("P6", "QVK"):
        for period, (lo, hi) in t.periods().items():
            use = (z["control"] == (stream == "QVK")) & (z["watch"] >= lo) & (start < hi)
            known = use & (desc[:, t.RESET] >= 0) & (desc[:, t.RESET] <= hi)
            early = known & (desc[:, t.PEAK] > 0)
            keys = z["sid"]*1000000+desc[:, t.PEAK]
            sold = use[:, None] & (sale < hi)
            mo = ref.months(start)
            mo -= mo[use].min()
            weights = ref.resample(mo[use])
            for j, rule in enumerate(RULES):
                ok = sold[:, j]
                both = ok & sold[:, 0]
                good = ok & early
                bad = ok & known & ~early
                delta = excess[both, j]-excess[both, 0]
                ci = t.v.interval(t.v.draws(np.ones(len(delta)), mo[both], delta, weights))
                row = dict(stream=stream, period=period, rule=rule or "base", n=use.sum(),
                           known=known.sum(), early=early.sum(), sold=ok.sum(), pending=(use & ~ok).sum(),
                           cycles=len(set(keys[good & hit[:, j]])), captured=good.sum(),
                           capture=avg(net[good, j]/(desc[good, t.TOP]/desc[good, t.PRICE]-1)),
                           bad=avg(net[bad, j]), other=bad.sum(), net=avg(net[ok, j]),
                           excess=avg(excess[ok, j]), paired=both.sum(), delta=avg(delta),
                           lower=ci[0], upper=ci[1], changed=(both & (sale[:, j] != sale[:, 0])).sum())
                if not rule:
                    base = row
                    prior = old["atr4" if stream == "P6" else "QVK", period]
                    for k in ("n", "known", "early", "sold", "cycles", "capture", "bad", "net", "excess"):
                        assert np.isclose(row[k], prior[k]), (stream, period, k)
                row["passed"] = passed(row, base)
                rows.append(row)
    return rows


def main():
    OUT.mkdir(exist_ok=True)
    d = t.sample()
    z = cohort(d)
    bars = t.w.OUT/"bars.npz"
    assert x.a.digest(bars) == t.read("inputs")["bars"]
    with np.load(bars) as data:
        market, gaps = index(data)
    print("index ready", flush=True)
    results = replay(d, z, market, gaps)
    np.savez(OUT/"tracks.npz", **z, sale=results[0], net=results[1], hit=results[2])
    rows = summarize(z, market, *results)
    with (OUT/"matrix.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), "rows", sum(r["passed"] for r in rows))


if __name__ == "__main__":
    main()
