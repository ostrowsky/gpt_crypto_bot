"""Diagnostic only. See docs/specs/p6-hour-bridge.md."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import json
import numpy as np
import pandas as pd
import config as cfg
import indicators as ind
import strategy
from monitor import _top_gainer_live_score
import p6_trends as live
from audit_swing_cycle import COST, swings
from p6_hour_archive import ROOT, a

RULES = ("base", "A", "B", "C", "D", "E", "ABCDE", "P6", "P6A")
CUT = np.array(["2024-01-01", "2026-01-01"], dtype="datetime64[h]").astype(int)
FEE = (1-COST)/(1+COST)


def tracks(b, refresh):
    t, o, h, l, c = b.T
    sd, atr, core, extra = live.features(t, h, l, c)
    watches, trades = {}, {}
    watch = pending = None
    free = 0
    for i in np.flatnonzero(np.isfinite(sd[:-1]))+1:
        now = int(t[i])
        args = now, c[i-1], atr[i-1]
        if watch and live.exit_due(watch, *args, 0, False):
            free = max(now+1, watch["t"]+6)
            watch = None
        for k, v in list(watches.items()):
            if live.exit_due(v, *args, c[i-9:i-3].min(), True):
                trades[k] = 4*i
                del watches[k]
        if pending is not None and i == pending+3:
            above = c[pending:i] > o[pending]
            if above[-1] and above.sum() >= 2 and l[i-1] > l[pending]:
                watches[4*i] = live.track(now, o[i], sd[i-1], atr[i-1])
                trades[4*i] = 4*len(t)
            elif refresh and watch:
                watch = None
                free = int(t[pending])+6
            pending = None
        if (core[i-1] or extra[i-1]) and not watch and now >= free:
            watch = live.track(now, o[i], sd[i-1], atr[i-1])
            pending = i
    return sd, trades


def rolling(x, n, op):
    return getattr(pd.Series(x).rolling(n), op)().to_numpy()


def hourly(z):
    t, o, h, l, c, v = z.T
    ema = ind._ema(c, cfg.EMA_FAST)
    slope = ind._ema_slope(ema, cfg.SLOPE_LOOKBACK)
    rsi = ind._rsi(c, cfg.RSI_PERIOD)
    adx = ind._adx(h, l, c, cfg.ADX_PERIOD)
    atr = ind._atr(h, l, c, cfg.ATR_PERIOD)
    vol = v / np.maximum(rolling(v, cfg.VOL_LOOKBACK, "mean"), 1e-15)
    weak = ind._volume_exhaustion(c, v, cfg.VOL_EXHAUST_BARS, cfg.VOL_EXHAUST_PRICE_MIN)
    strong = (slope > 0) & (c > ema)
    f = dict(close=c, low=l, ema_fast=ema, slope=slope, adx=adx, rsi=rsi, vol_x=vol)
    high = rolling(h, 24, "max")
    span = (high/rolling(l, 24, "min")-1)*100
    score = np.full(len(c), -np.inf)
    for j in np.flatnonzero(strong & (adx >= 20) & (vol >= cfg.RETEST_VOL_MIN) &
                            (rsi < cfg.RETEST_RSI_MAX) & (c > np.roll(c, 1))):
        if j < 200 or not strategy.check_retest_conditions(f, j)[0]:
            continue
        score[j] = _top_gainer_live_score(
            mode="retest", intraday_change_pct=(c[j]/o[j-int(t[j]%24)]-1)*100,
            daily_range=span[j], vol_x=vol[j], adx=adx[j], rsi=rsi[j], ranker_info=None)
    dip = rolling((np.roll(high, 1)-l >= atr).astype(float), 12, "max")
    burst = strong & (vol >= 1) & (c > np.roll(high, 1)) & (np.roll(dip, 1) == 1)
    burst &= ~np.roll(burst, 1)
    return score, burst, atr, weak, strong


def combine(z, start, f, p6, rule):
    out = p6.copy()
    if rule.startswith("P6"):
        return out
    score, burst, atr, weak, strong = f
    o, c = z[:, 1], z[:, 4]
    n = len(o)
    running = np.zeros(n, bool)
    for e, x in p6.items():
        running[e:x] = True
    free = until = 0
    for i in np.flatnonzero((score[:-1] >= (24 if "C" in rule else 34)) |
                             (burst[:-1] & ("D" in rule)))+1:
        if i < max(start, free) or i in p6:
            continue
        if score[i-1] < 34 and not (i <= until or ("D" in rule and burst[i-1])):
            continue
        peak = o[i]
        deferred = False
        x = n
        for j in range(i, n-1):
            peak = max(peak, c[j])
            soft = weak[j] and not ("B" in rule and strong[j])
            if deferred or soft or j-i >= 9 or c[j] < peak-1.8*atr[j]:
                if "E" in rule and running[j+1] and c[j] >= o[i]:
                    deferred = True
                    continue
                x = j+1
                break
        out[i] = x
        free = x+1
        until = x+24 if "C" in rule and x < n and o[x]*FEE > o[i] else 0
    return out


def segment(z):
    z = z[int(-z[0, 0])%4:]
    z = z[:len(z)//4*4]
    if len(z) < 367*4:
        return [], []
    t, o, h, l, c, v = z.T
    b = np.column_stack((t[::4]/4, o[::4], h.reshape(-1,4).max(1),
                         l.reshape(-1,4).min(1), c[3::4]))
    sd, base = tracks(b, False)
    if not np.isfinite(sd[:-1]).any():
        return [], []
    warm = np.flatnonzero(np.isfinite(sd))[0]
    alt = tracks(b, True)[1]
    legs, bound = swings(b[warm:, 4], sd[warm:])
    start = 4*(warm+1)
    known = start+4*bound
    targets, lookup = [], {}
    for low, peak, third in legs:
        a0, k, end = [start+4*q for q in (low, peak, third)]
        bottom, top = c[a0-1], c[k-1]
        targets.append(int(t[0]+a0))
        for i in range(a0, end+1):
            if bottom <= o[i] <= bottom*(top/bottom)**(1/3):
                lookup[i] = (a0, k, bottom+.8*(top-bottom))
    f = hourly(z)
    rows = []
    for rule in RULES:
        p6 = alt if "A" in rule else base
        for i, x in combine(z, start, f, p6, rule).items():
            net = o[x]/o[i]*FEE-1 if x < len(z) else None
            key, peak, floor = lookup.get(i, (-1, -1, 0))
            ok = i <= known and net is not None
            hit = ok and key >= 0 and abs(x-peak) <= 24 and net > 0 and o[x] >= floor
            rows.append([rule, int(t[i]), int(t[0]+key) if key >= 0 else -1,
                         bool(ok), bool(hit), net, int(t[0]+x) if net is not None else None])
    return targets, rows


def process(sym):
    path = ROOT/(sym+".npy")
    out = ROOT/(sym+".events")
    if not path.exists() or (out.exists() and out.stat().st_mtime_ns > path.stat().st_mtime_ns):
        return
    z = np.load(path)
    legs, rows = [], []
    for block in np.split(z, np.flatnonzero(np.diff(z[:, 0]) != 1)+1):
        targets, signals = segment(block)
        legs.extend(targets)
        rows.extend(signals)
    out.with_suffix(".tmp").write_text(json.dumps([legs, rows]))
    out.with_suffix(".tmp").replace(out)


def changes(d):
    winners = d[d.hit]
    groups = {name: set(zip(g.sym, g.leg)) for name, g in winners.groupby("rule")}
    base = groups.get("base", set())
    return {name: (len(groups.get(name, set())-base), len(base-groups.get(name, set())))
            for name in RULES}


def report(names):
    rows, legs, coverage = [], [], []
    for sym in names:
        a0, r = json.loads((ROOT/(sym+".events")).read_bytes())
        z = np.load(ROOT/(sym+".npy"), mmap_mode="r")
        missing = json.loads((ROOT/(sym+".json")).read_bytes())
        coverage.append([sym, len(z), str(np.datetime64(int(z[0, 0]), "h")),
                         str(np.datetime64(int(z[-1, 0]), "h")),
                         int((np.diff(z[:, 0]) != 1).sum()), len(missing), len(a0), len(r)])
        legs.extend(a0)
        rows.extend([[sym]+v for v in r])
    pd.DataFrame(coverage, columns="symbol bars start end gaps missing legs rows".split()).to_csv(
        ROOT/"coverage.csv", index=False)
    d = pd.DataFrame(rows, columns="sym rule entry leg known hit net exit".split())
    d.to_csv(ROOT/"signals.csv", index=False)
    pd.DataFrame.from_dict(changes(d), orient="index", columns=["added", "lost"]).to_csv(
        ROOT/"paired.csv", index_label="rule")
    results = []
    for period in (-1,0,1,2):
        count = len(legs) if period < 0 else int((np.searchsorted(CUT, legs, side="right")==period).sum())
        for name in RULES:
            s = d[d.rule==name]
            cohort = s if period < 0 else s[np.searchsorted(CUT, s.entry, side="right")==period]
            k = cohort[cohort.known]
            matched = s[s.known & (s.leg >= 0)]
            if period >= 0:
                matched = matched[np.searchsorted(CUT, matched.leg, side="right")==period]
            results.append([period,name,count,len(cohort),len(k),int((k.leg>=0).sum()),
                            int(k.hit.sum()),len(matched.drop_duplicates(["sym","leg"])),
                            len(matched[matched.hit].drop_duplicates(["sym","leg"])),
                            cohort.net.count(),cohort.net.mean()*100])
    table = pd.DataFrame(results, columns="period rule legs signals known early hits unique cycles closed mean".split())
    table.to_csv(ROOT/"summary.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    names = a.sample()["symbols"]
    assert len(set(names)) == 659
    for sym in names:
        process(sym)
    if not all((ROOT/(sym+".npy")).exists() and (ROOT/(sym+".events")).exists() for sym in names):
        raise RuntimeError("incomplete universe")
    report(names)
