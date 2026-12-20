"""Frozen entry and exit attribution, no portfolio."""
import json
import sys
from pathlib import Path
import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_p6_market as market
from audit_p6_market import ref, t, x
from fetch_p6_market import LOCAL

OUT = x.a.ROOT/".runtime/p6_attribution"
FACTOR = (1-x.a.COST)/(1+x.a.COST)


def index(bars):
    total = np.zeros(150000)
    n = np.zeros_like(total)
    for sym in bars.files:
        b = bars[sym]
        clock = b[:, 0].astype(int)//x.STEP
        keep = np.diff(clock) == 1
        ix = clock[:-1][keep]
        total[ix] += (b[1:, 1]/b[:-1, 1]-1)[keep]
        n[ix] += 1
    return np.r_[0., np.cumsum(np.log1p(total/np.maximum(n, 1)))], np.r_[0, np.cumsum(n == 0)]


def trail(p, i, width):
    q = dict(p, atr=p["atr"]*(width/4))
    end = len(q["c"])
    stop = t.w.exits(q, i, end)[0]
    return end if stop is None else t.e.p6.refined(q, i, stop, end, .80)


def exits(d):
    original = {(s, i): due for i, _, s, _, due, *_ in t.e.p6.read("P6_full")}
    result = np.full((2, len(d["sid"]), 3), np.nan)
    jobs = {s: np.flatnonzero((d["sid"] == k) & (d["source"] != 2)) for k, s in enumerate(d["symbols"])}
    for sym, p, warm in t.e.life.segments():
        start = int(p["t"][0])
        end = start+len(p["c"])
        ids = jobs[sym]
        stamps = d["times"][ids, 0]
        ids = ids[(stamps > start+warm) & (stamps < end)]
        if not len(ids):
            continue
        lookup, known = t.m.labels(p, warm, len(p["c"]))
        for j in ids:
            stamp = d["times"][j, 0]
            i = stamp-start
            truth = t.cap.label(p, i, lookup, known, start)
            for k, width in enumerate((4, 6)):
                due = trail(p, i, width)+start
                if k == 0:
                    assert due == original.pop((sym, stamp))
                if due < end:
                    price = p["o"][due-start]
                    buy = p["o"][i]
                    hit = t.cap.grade(truth, due, end, buy, price)[0] == 3
                    result[k, j] = due, price/buy*FACTOR-1, hit
    assert not original
    return result


def avg(arr):
    return float(np.mean(arr)) if len(arr) else None


def main():
    OUT.mkdir(exist_ok=True)
    d = t.sample()
    meta = json.loads((ref.OUT/"transfer_inputs.json").read_bytes())
    bars = t.w.OUT/"bars.npz"
    assert x.a.digest(bars) == meta["inputs"]["bars"]
    with np.load(bars) as z:
        idx, gaps = index(z)
    print("index ready", flush=True)
    b = d["source"] == 2
    watch = d["times"][:, 0]
    grid = np.arange(watch.min(), watch.max()+1)
    broad = market.series(grid)["BE"][watch-grid[0]]
    own = np.full(len(b), np.nan)
    for j, sym in enumerate(d["symbols"]):
        filename = LOCAL/(sym+".npz")
        if filename.exists():
            with np.load(filename) as z:
                clock = np.arange(z["t"][0], z["t"][-1]+market.HOUR, market.HOUR)
                values = np.full(len(clock), np.nan)
                values[np.searchsorted(clock, z["t"])] = z["imb1_mean"]
                mask = d["sid"] == j
                own[mask] = market.book(watch[mask]*x.STEP, clock, values)
    trails = exits(d)
    rows = []
    for policy in ("raw", "D"):
        file = ref.OUT/(policy+".npz")
        assert x.a.digest(file) == meta["hashes"][policy]
        with np.load(file) as z:
            plan = z["plan"]
            def tag(k):
                return ref.choose(z, k)[1]
            rules = (dict(P6=~b, B=b, HRQV=~b & tag("HRQV"), NVK=b & tag("NVK"),
                          books=b & (broad == 1), local=b & np.isfinite(own), bid=b & (own > 0),
                          atr4=~b, atr6=~b) if policy == "raw" else
                     dict(D=plan >= 0, QVK=tag("QVK"), RV=b & tag("RV")))
        start = d["times"][np.arange(len(b)), plan]
        desc = d["desc"][np.arange(len(b)), plan]
        for name, mask in rules.items():
            for period, (lo, hi) in t.periods().items():
                use = mask & (plan >= 0) & (watch >= lo) & (start < hi)
                sale, net, hit = (trails[int(name == "atr6")].T if name.startswith("atr")
                                  else desc[:, [t.SALE, t.NET, t.HIT]].T)
                known = use & (desc[:, t.RESET] >= 0) & (desc[:, t.RESET] <= hi)
                early = known & (desc[:, t.PEAK] > 0)
                sold = use & np.isfinite(net) & (sale < hi)
                a = start[sold]
                end = sale[sold].astype(int)
                assert (gaps[end] == gaps[a]).all()
                excess = net[sold]-np.expm1(idx[end]-idx[a])
                good = early & sold
                capture = net[good]/(desc[good, t.TOP]/desc[good, t.PRICE]-1)
                cycles = len(set((d["sid"]*1000000+desc[:, t.PEAK])[good & (hit == 1)]))
                row = dict(rule=name, period=period, n=use.sum(), pairs=len(set(d["sid"][use])),
                           known=known.sum(), early=early.sum(), sold=sold.sum(), net=avg(net[sold]),
                           excess=avg(excess), cycles=cycles, capture=avg(capture), captured=good.sum(),
                           bad=avg(net[sold & known & ~early]), other=(sold & known & ~early).sum())
                if name.startswith("atr"):
                    paired = np.all(trails[:, sold, 0] < hi, axis=0)
                    row.update(paired=paired.sum(), paired_excess=avg(excess[paired]))
                rows.append(row)
    (OUT/"results.json").write_text(json.dumps(rows, default=np.generic.item, allow_nan=False, indent=2))
    print("complete", len(rows))


if __name__ == "__main__":
    main()
