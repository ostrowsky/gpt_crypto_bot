"""Production log overlays, offline only. docs/specs/p6-broad27.md."""
import sys
import json
import csv
from collections import Counter
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import audit_p6_broad27 as b

OUT = b.OUT
BASE = b.s.b.ROOT
SYMBOLS = pd.Index(b.NAMES)
START = int(np.datetime64("2026-03-01", "h").astype(int))


def kind(r, source):
    if source in ("trace", "v2"):
        if r.get("bootstrap") or not r.get("previous_state"):
            return None
        return r.get("action")
    if r["event"] == "entry":
        return "entry"
    if r["event"] == "exit" and r.get("pnl_pct", 0) < 0:
        return "loss"
    reason = r.get("reason", "")
    if r.get("reason_code") == "accuracy_gate" and reason.startswith("best accuracy 0.0 "):
        return "zero"
    if (r.get("reason_code") == "agent_leader_filter" and reason.startswith("ADX ")
            and "< 35.0" in reason and 25 <= r.get("adx", 0) < 35
            and r.get("vol_x", 0) >= 1 and r.get("rsi", 100) <= 72.5):
        return "adx"


def collect():
    OUT.mkdir(exist_ok=True)
    for source, file in (("v2", "v2_shadow_events"), ("trace", "v2_shadow_decisions"),
                         ("agent", "agent_events"), ("bot", "bot_events")):
        count = Counter()
        with (HERE/(file+".jsonl")).open("rb") as f, (OUT/(source+".csv")).open("w", newline="") as out:
            writer = csv.writer(out)
            writer.writerow("sec,sym,tf,action,mode,price,bar".split(","))
            limit = f.seek(0, 2)
            f.seek(0)
            for line in f:
                if f.tell() > limit:
                    break
                count["raw"] += 1
                if source in ("bot", "agent") and not any(w in line for w in
                        (b'"entry"', b'"exit"', b'accuracy_gate', b'ADX ')):
                    continue
                try:
                    r = json.loads(line)
                    k = kind(r, source)
                    if k is None:
                        continue
                    sec = int(datetime.fromisoformat(r["ts"].replace("Z", "+00:00")).timestamp())
                    writer.writerow([sec, r["sym"], r["tf"], k, r.get("mode"), r.get("exit_price"),
                                     r.get("bar_ts", 0)])
                    count[k] += 1
                except (KeyError, TypeError, ValueError):
                    count["invalid"] += 1
        print(source, count, flush=True)


def p6():
    rows = []
    for sid, name in enumerate(b.NAMES):
        z = np.load(BASE/(name+".npy"), mmap_mode="r")
        for part in np.split(z, np.flatnonzero(np.diff(z[:, 0]) != 1)+1):
            if len(part) < 1468:
                continue
            part = part[int(-part[0, 0]) % 4:]
            t, o, h, l, c, _ = part[:len(part)//4*4].T
            bars = np.column_stack([t[::4]/4, o[::4], h.reshape(-1, 4).max(1),
                                    l.reshape(-1, 4).min(1), c[3::4]])
            for refresh in (False, True):
                sd, trades = b.s.b.tracks(bars, refresh)
                if not trades:
                    continue
                i = np.array(list(trades))//4
                x = np.array(list(trades.values()))//4
                early, hit = b.labels(bars, sd, i, x)
                op = bars[:, 1]
                net = np.where(x < len(op), op[np.minimum(x, len(op)-1)]/op[i]*b.FEE-1, np.nan)
                for v in zip(i, x, net, early, hit):
                    rows.append((name, int(t[0])+4*v[0], refresh, *v[2:]))
    df = pd.DataFrame(rows, columns="sym hour refresh net early hit".split())
    df.to_csv(OUT/"p6.csv", index=False)
    print(df.groupby("refresh")[["net", "early", "hit"]].agg(["count", "mean", "sum"]), flush=True)



def panel():
    end = int(np.datetime64("2027-01-01", "h").astype(int))
    size = end-START
    op = np.full((size, len(b.NAMES)), np.nan)
    group = np.full(op.shape, -1, np.int32)
    for sid, name in enumerate(b.NAMES):
        z = np.load(BASE/(name+".npy"), mmap_mode="r")
        z = z[np.searchsorted(z[:, 0], START):]
        for k, part in enumerate(np.split(z, np.flatnonzero(np.diff(z[:, 0]) != 1)+1)):
            idx = part[:, 0].astype(int)-START
            group[idx, sid] = k
            op[idx, sid] = part[:, 1]
    values = {}
    for n in (24, 168):
        y = np.full_like(op, np.nan)
        y[:-n] = np.where(group[n:] == group[:-n], op[n:]/op[:-n]*b.FEE-1, np.nan)
        count = np.isfinite(y).sum(1)
        market = np.nansum(y, axis=1)/np.maximum(count, 1)
        market[count < 10] = np.nan
        values[n] = (y, market)
    print("last hour", pd.Timestamp(START+np.flatnonzero(np.isfinite(op).any(1))[-1], unit="h"))
    return op, values


def swings(names, size):
    y = np.full((size//4, len(b.NAMES), 3), np.nan, "f")
    for sid, name in enumerate(b.NAMES):
        if name not in names:
            continue
        z = np.load(BASE/(name+".npy"), mmap_mode="r")
        for part in np.split(z, np.flatnonzero(np.diff(z[:, 0]) != 1)+1):
            if len(part) < 1468 or part[-1, 0] < START:
                continue
            part = part[int(-part[0, 0]) % 4:]
            t, o, h, l, c, _ = part[:len(part)//4*4].T
            bars = np.column_stack([t[::4]/4, o[::4], h.reshape(-1, 4).max(1),
                                    l.reshape(-1, 4).min(1), c[3::4]])
            t, o, h, l, c = bars.T
            sd, atr = b.s.b.live.features(t, h, l, c)[:2]
            i = np.flatnonzero(np.isfinite(sd[:-1]) & (t[1:] >= START//4))+1
            if not len(i):
                continue
            sale = b.exits(o, c, sd, atr, int(t[0]), i)
            early, hit = b.labels(bars, sd, i, sale)
            net = np.where(sale < len(o), o[np.minimum(sale, len(o)-1)]/o[i]*b.FEE-1, np.nan)
            y[t[i].astype(int)-START//4, sid] = np.column_stack([early, hit, net])
    return y


def enrich(g, panel_data, legs):
    sid = pd.Index(b.NAMES).get_indexer(g.sym)
    t = g.hour.to_numpy(dtype=int)-START
    valid = (sid >= 0) & (t >= 0) & (t < len(legs)*4-3)
    j, k = t[valid], sid[valid]
    for n, (y, market) in panel_data.items():
        g["net"+str(n)] = np.nan
        g["edge"+str(n)] = np.nan
        g.loc[valid, "net"+str(n)] = y[j, k]
        g.loc[valid, "edge"+str(n)] = y[j, k]-market[j]
    for idx, col in enumerate(("early", "hit", "p6net")):
        g[col] = np.nan
        g.loc[valid, col] = legs[(j+3)//4, k, idx]
    return g


def raw(source):
    g = pd.read_csv(OUT/(source+".csv"), dtype={"sym": "category", "tf": "category",
                                                  "mode": "category", "action": "category"})
    g["hour"] = g.sec//3600+1
    if source in ("trace", "v2"):
        g = g.drop_duplicates(["sym", "tf", "bar"])
    g["source"] = source
    return g


def evaluated_count(times, signals, sec, step, warm=0):
    last = sec//step-1
    first = (sec-86400+step-1)//step
    return signals[max(warm, np.searchsorted(times, first)):np.searchsorted(times, last-2)].sum()


def reconstruct():
    from indicators import compute_features
    from strategy import _live_entry_signal_mode
    import config
    warm = max(60, config.EMA_SLOW+config.SLOPE_LOOKBACK+2, config.VOL_LOOKBACK+2,
               config.ADX_PERIOD*2+config.ADX_GROW_BARS+2)
    size = config.LIVE_LIMIT-1
    cache = HERE.parent/".runtime"/"signal_quality_cache"
    files = {}
    for path in cache.glob("*_15m_*.json"):
        files.setdefault(path.name.split("_")[0], []).append(path)
    g = raw("agent")
    g = g[g.action == "zero"].copy()
    g["evaluated"] = np.nan
    for (sym, tf), sub in g.groupby(["sym", "tf"], observed=True):
        if tf == "1h" and (BASE/(sym+".npy")).exists():
            z = np.load(BASE/(sym+".npy"))
            step = 3600
        elif tf == "15m" and sym in files:
            step = 900
            bars = {}
            for path in sorted(files[sym]):
                try:
                    stop = int(path.stem.split("_")[-1])
                    for row in json.loads(path.read_bytes()):
                        if row["t"]+900000 <= stop:
                            bars[row["t"]//900000] = [row[k] for k in "ohlcv"]
                except (ValueError, KeyError, TypeError):
                    continue
            if not bars:
                continue
            z = np.array([[t, *bars[t]] for t in sorted(bars)], float)
        else:
            continue
        for part in np.split(z, np.flatnonzero(np.diff(z[:, 0]) != 1)+1):
            if len(part) < size:
                continue
            t, o, h, l, c, v = part.T
            obs = sub[(sub.sec//step >= t[0]+size) & (sub.sec//step <= t[-1]+1)]
            if not len(obs):
                continue
            for stamp, batch in obs.groupby(obs.sec//step):
                end = int(stamp-t[0])
                tt, oo, hh, ll, cc, vv = part[end-size:end].T
                feat = compute_features(oo, hh, ll, cc, vv)
                signals = np.zeros(size, int)
                for i in range(max(warm, size-86400//step), size-3):
                    signals[i] = _live_entry_signal_mode(feat, i, cc, tf=tf)[0]
                g.loc[batch.index, "evaluated"] = [
                    evaluated_count(tt, signals, sec, step, warm) for sec in batch.sec]
    print(g.groupby("tf", observed=True).evaluated.agg(["size", "count"]), flush=True)
    print(g.evaluated.lt(2).sum(), flush=True)
    g.to_csv(OUT/"accuracy_live.csv", index=False)


def recovery(op, sym, hour, price):
    sid = SYMBOLS.get_loc(sym) if sym in SYMBOLS else -1
    j = hour-START
    if sid < 0 or j < 0 or not np.isfinite(price):
        return None
    for k in range(j, min(j+24, len(op)-1)):
        if not np.isfinite(op[k, sid]):
            return None
        if op[k, sid] > price:
            return k+1+START
    return None


def summary(label, g):
    out = {"rule": label, "n": len(g), "symbols": g.sym.nunique()}
    aligned = g.drop_duplicates(["sym", "slot"]) if "slot" in g else g
    for col in ("net24", "edge24", "net168", "edge168", "early", "hit", "p6net"):
        sample = aligned if col in ("early", "hit", "p6net") else g
        out[col] = 100*sample[col].mean()
        out["n"+col] = sample[col].count()
        if col.startswith("edge"):
            monthly = g[["hour", col]].copy()
            monthly["month"] = monthly.hour.values.astype("datetime64[h]").astype("datetime64[M]").astype(int)
            lo, hi, prob = b.interval(monthly, col)
            out[col+"lo"], out[col+"hi"], out[col+"prob"] = lo, hi, prob
    out["cycles"] = aligned.hit.sum()
    return out


def pairs(g):
    """Diagnostic V2 lifecycle only, one position per symbol and timeframe."""
    opened = {}
    results = []
    for r in g.sort_values("sec", kind="stable").itertuples():
        key = r.sym, r.tf
        if r.action == "buy_candidate":
            opened.setdefault(key, r.hour)
        elif r.action == "sell_candidate" and key in opened:
            results.append((*key, opened.pop(key), r.hour))
    return pd.DataFrame(results, columns=["sym", "tf", "hour", "end"]), len(opened)


def lifecycle(g, op):
    trades, opened = pairs(g)
    rows = []
    for r in trades.itertuples():
        i, j = r.hour-START, r.end-START
        if i < 0 or j <= i or j >= len(op) or r.sym not in SYMBOLS:
            continue
        valid = np.isfinite(op[i:j+1]).all(0)
        sid = SYMBOLS.get_loc(r.sym)
        if valid[sid] and valid.sum() >= 10:
            net = op[j, sid]/op[i, sid]*b.FEE-1
            ref = (op[j, valid]/op[i, valid]*b.FEE-1).mean()
            rows.append([r.tf, r.hour, j-i, net, net-ref])
    data = pd.DataFrame(rows, columns=["tf", "hour", "hours", "net", "edge"])
    data.to_csv(OUT/"lifecycle.csv", index=False)
    print("V2 lifecycle", len(trades), opened, len(data), data.hours.median(),
          (trades.end == trades.hour).sum(), data.net.mean(), data.edge.mean(), flush=True)


def report():
    op, panel_data = panel()
    events = pd.concat([raw(source) for source in ("agent", "bot", "v2")], ignore_index=True)
    lifecycle(events[events.source == "v2"], op)
    legs = swings(set(events.sym), len(op))
    details = []
    for source in ("v2", "trace"):
        g = events[events.source == "v2"].copy() if source == "v2" else raw(source)
        print(source, len(g), pd.to_datetime([g.sec.min(), g.sec.max()], unit="s"), flush=True)
        for key, part in g.groupby(["action", "tf"], observed=True):
            details.append(summary(source+"_"+key[0]+"_"+key[1], enrich(part.copy(), panel_data, legs)))
        buys = g[g.action == "buy_candidate"].copy()
        details.append(summary(source+"_buy", enrich(buys, panel_data, legs)))
        del g
    entry = events[events.action == "entry"]
    for key, g in entry.groupby(["source", "mode", "tf"], observed=True):
        details.append(summary("_".join(key), enrich(g.copy(), panel_data, legs)))
    start = events[events.source == "v2"].hour.min()
    p = pd.read_csv(OUT/"p6.csv")
    keys = ["sym", "hour"]
    prior = p[~p.refresh][keys]
    added = p[p.refresh][keys].merge(prior, how="left", indicator=True)
    added = added[added._merge == "left_only"][keys]
    lost = prior.merge(p[p.refresh][keys], how="left", indicator=True)
    print("p6 unique added/lost", len(added), (lost._merge == "left_only").sum())
    losses = events[events.action == "loss"]
    re = [(r.sym, recovery(op, r.sym, r.hour, r.price)) for r in losses.itertuples()]
    zero = events[events.action == "zero"]
    rebuilt = pd.read_csv(OUT/"accuracy_live.csv")
    variants = {"missing": rebuilt[rebuilt.evaluated < 2], "adx": events[events.action == "adx"],
                "reentry": pd.DataFrame(re, columns=keys).dropna(), "refresh": added,
                "V2": events[events.action == "buy_candidate"]}
    first = events[events.source == "v2"].groupby("sym").hour.min()
    def common(frame):
        frame = frame[(frame.hour >= start) & (frame.hour >= frame.sym.map(first).astype(float))][keys].drop_duplicates()
        return frame.assign(hour=frame.hour.astype(int))
    base = common(entry)
    base = base.merge(common(prior), how="outer").drop_duplicates()
    variants["joint"] = pd.concat([v[keys] for v in variants.values()], ignore_index=True)
    variants["zeroProxy"] = zero
    variants["bot"] = events[(events.source == "bot") & (events.action == "entry")]
    variants["agent"] = events[(events.source == "agent") & (events.action == "entry")]
    variants["base"] = base
    base["slot"] = (base.hour+3)//4
    for label, v in variants.items():
        z = common(v)
        z["slot"] = (z.hour+3)//4
        details.append(summary(label, enrich(z.copy(), panel_data, legs)))
        if label not in ("base", "bot", "agent"):
            both = pd.concat([base, z], ignore_index=True).drop_duplicates()
            if label in ("joint", "refresh"):
                both = pd.concat([common(entry), common(p[p.refresh]), z[keys]], ignore_index=True).drop_duplicates()
                both["slot"] = (both.hour+3)//4
            details.append(summary("base+"+label, enrich(both, panel_data, legs)))
    table = pd.DataFrame(details)
    table.to_csv(OUT/"live_final.csv", index=False)
    print(table[["rule", "n", "nnet24", "net24", "edge24", "net168", "edge168", "early", "hit", "cycles"]].round(3).to_string(index=False))


if __name__ == "__main__":
    collect()
    reconstruct()
    p6()
    report()
