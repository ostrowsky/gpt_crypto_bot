"""Summarise EXP-04.1. No model scoring, refit, thresholds or order actions."""
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import time

import numpy as np

import exp04_audit as a

O = a.OUT
ANN = Path("D:/Projects/claude_crypto_bot/trader/runtime/announcements/binance.jsonl")
DAY = 288
PRIMARY = 7
SOURCE = "https://www.binance.com/en/support/announcement/detail/514e0ba636e843bda47d5d740b7dadf4"


def utc(t):
    return datetime.fromtimestamp(int(t)*300, timezone.utc).strftime("%Y-%m-%dT%H:%MZ")


def save(name, rows):
    with (O/(name+".csv")).open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def notices(docs, cutoff):
    """Publication instants, never a proxy timestamp for the actual delisting."""
    result = {}
    for d in docs:
        m = re.fullmatch(r"Binance Will Delist ([A-Z0-9, &]+(?:and [A-Z0-9]+)?) on (\d{4}-\d\d-\d\d)", d["title"])
        if m and d["t_pub"] < cutoff:
            item = (d["t_pub"], m[2], d["url"])
            for symbol in re.split(r"[, &]+", m[1].replace(" and ", " ")):
                if symbol and item not in result.setdefault(symbol+"USDT", []):
                    result[symbol+"USDT"].append(item)
    return result


def reasons(entry, end, groups):
    ids, prior = a.intersections(entry, DAY, groups)
    labels, events = [], []
    for t, right, matched_ids, before in zip(entry, end, ids, prior):
        if t+DAY > right:
            labels.append("CENSORED")
            events.append([])
            continue
        events.append([groups[i][0] for i in matched_ids])
        if matched_ids:
            label = min((groups[i][2] for i in matched_ids), key=["END","LONG","UNKNOWN","SHORT"].index)
            labels.append(("PRIOR_" if before else "")+label)
        else:
            labels.append("DELAY_ONLY" if any(x <= t-1 < y for x,y,_ in groups) else "UNKNOWN")
    return labels, events


def summarize(t, ids, x, end, h):
    info = a.stats(x)
    absent = ids < 0
    censored = ~absent & (t+h > end)
    missing = np.isnan(x) & ~absent & ~censored
    a.require(info["n"]+absent.sum()+censored.sum()+missing.sum() == len(x), "partitions")
    first, lengths = a.chains(t, ids, x, h)
    info.update(grid=len(x), absent=int(absent.sum()), censored=int(censored.sum()),
                unknown=int(missing.sum()), negative=int((x<0).sum()), chain_count=len(first),
                chain_max=int(lengths.max(initial=0)),
                first_loss_mean=x[first].mean() if len(first) else None,
                first_loss_sum=-x[first].sum() if len(first) else None)
    return info, (first, lengths)


def matched(x, y):
    mask = np.isfinite(x) & np.isfinite(y)
    return dict(paired=int(mask.sum()), top=x[mask].mean() if mask.any() else None,
                rest=((10*y[mask]-x[mask])/9).mean() if mask.any() else None)


def load_raw(tag, symbols):
    paths = {}
    checks = []
    for sid, name in enumerate(symbols):
        path = O/"pairs"/f"{sid:03}.npz"
        a.require(a.ready(path, tag), str(path))
        with np.load(path) as data:
            a.require(str(data["symbol"]) == name, name)
            paths[sid] = (json.loads(str(data["gaps"])), data["starts"], data["prices"], data["closes"])
            checks.append(dict(sid=sid, symbol=name, bars=int(data["rows"]),
                               checks=int(data["checks"]), digest=str(data["raw_hash"]),
                               checkpoint=a.get(path.with_suffix(".json"))[1]))
    save("verified", checks)
    return paths, sum(d["checks"] for d in checks)


def misses(t, end, ids, x, paths, key, symbols, ledger, issues):
    missing = np.flatnonzero((ids >= 0) & np.isnan(x) & (t+DAY <= end))
    unique, flagged, prior, delay = set(), 0, 0, 0
    for sid in np.unique(ids[missing]):
        ix = missing[ids[missing] == sid]
        gaps = paths[sid][0]
        labels, events = reasons(t[ix], end[ix], gaps)
        lookup = {left:(right, typ) for left,right,typ in gaps}
        for i, code, starts in zip(ix, labels, events):
            prior += int(any(left < t[i] for left in starts))
            delay += int(code == "DELAY_ONLY")
            for left in starts:
                if lookup[left][1] in ("LONG","END"):
                    unique.add((sid, left))
            flagged += int(any(lookup[left][1] in ("LONG","END") for left in starts))
            ledger.append(dict(**key, symbol=symbols[sid], entry=utc(t[i]), reason=code,
                               gaps="|".join(utc(left) for left in starts)))
    for sid, left in sorted(unique):
        right, kind = next((b,c) for l,b,c in paths[sid][0] if l == left)
        issues.append(dict(**key, symbol=symbols[sid], start=utc(left), end_exclusive=utc(right),
                           bars=right-left, kind=kind))
    return dict(flagged=flagged, unique_interruptions=len(unique), prior=prior, delay_only=delay,
                flagged_share=flagged/len(missing) if len(missing) else None)


def publications(t, ids, x, symbols, index, key, ledger):
    hits = np.zeros(len(t), bool)
    for name, entries in index.items():
        if name not in symbols:
            continue
        for stamp, effective, url in entries:
            window = np.flatnonzero((ids == symbols.index(name)) &
                                    (t*300000 <= stamp) & ((t+DAY)*300000 > stamp))
            for i in window:
                if not np.isfinite(x[i]):
                    continue
                hits[i] = True
                ledger.append(dict(**key, symbol=name, entry=utc(t[i]), bp=x[i],
                                   published_ms=stamp, planned_date=effective, url=url))
    return dict(publication_n=int(hits.sum()), publication_negative=int((x[hits] < 0).sum()),
                publication_loss=float(-x[hits & (x < 0)].sum()))


def details(t, end, ids, x, paths, symbols, table, summary, key):
    for label, field in (("symbol", ids), ("day", t//DAY)):
        for rank, (ident, amount, count) in enumerate(a.concentration(field, x), 1):
            name = symbols[ident] if label == "symbol" else utc(ident*DAY)[:10]
            table["concentration"].append(dict(**key, kind=label, rank=rank, id=name, loss=amount,
                                               n=count, share=amount/summary["loss"]))
    for i in np.argsort(x, kind="stable")[:summary["k001"]]:
        _, ticks, op, cl = paths[ids[i]]
        k = np.searchsorted(ticks, t[i])
        a.require(ticks[k] == t[i] and np.float32((cl[k]/op[k]-1)*10000) == x[i], "tail price")
        table["extremes"].append(dict(**key, symbol=symbols[ids[i]], entry=utc(t[i]),
                                      exit=utc(t[i]+DAY), opening=op[k], closing=cl[k], bp=x[i]))
    summary.update(misses(t, end, ids, x, paths, key, symbols, table["missing"], table["interruptions"]))


def overlaps(t, event):
    return (t <= event) & (t+DAY > event)


def removal_windows(symbols, t, end, ids, y):
    rows = []
    for name, stamp in (("LUNAUSDT","2022-05-13T00:40"), ("USTUSDT","2022-05-13T00:50")):
        if name not in symbols:
            continue
        event = int(np.datetime64(stamp, "m").astype(int))//5
        for j, method in enumerate(a.METHODS):
            mask = (ids[:,j] == symbols.index(name)) & (t+DAY <= end) & overlaps(t, event)
            x = y[mask,j,PRIMARY].astype(float)
            rows.append(dict(symbol=name, effective=stamp+"Z", method=method, windows=len(x),
                             known=np.isfinite(x).sum(), missing=np.isnan(x).sum(),
                             gross_loss=-x[x<0].sum(), source=SOURCE))
    save("removals", rows)


def run():
    start = time.monotonic()
    tag = a.get(O/"verified.json")["tag"]
    config = a.get(O/"inputs.json")
    a.require(tag == config["tag"] and a.ready(O/"decisions.npz", tag), "wrong run")
    for filename, path in (("exp04_audit.py", Path(a.__file__)), ("symbols.json", a.DATA/"symbols.json"),
                           ("binance-demo-exp04.md", a.APP.parents[1]/"docs/specs/binance-demo-exp04.md")):
        a.verify(path, config["sources"][filename])
    symbols = a.get(a.DATA/"symbols.json")
    with np.load(O/"decisions.npz") as z:
        t, end, ids, y = [z[n] for n in ("entry", "end", "ids", "y")]
    paths, checked = load_raw(tag, symbols)
    removal_windows(symbols, t, end, ids, y)
    a.require(checked == int((ids>=0).sum())*len(a.H), "check count")
    docs = [json.loads(s) for s in ANN.read_text(encoding="utf8").splitlines()] if ANN.exists() else []
    index = notices(docs, a.CUTOFF*300000)
    table = {k:[] for k in ("summary", "concentration", "extremes", "missing", "interruptions",
                            "publications", "paired", "folds", "chains")}
    folds, samples = np.unique(end, return_counts=True)
    basket = []
    for i, size in enumerate(samples, 1):
        path = a.DATA/str(i)/"test.npz"
        a.verify(a.DATA/str(i)/"done.json", config["sources"][str(i)+"/done.json"])
        a.verify(path, a.get(path.parent/"done.json")["sha256"])
        with np.load(path) as z:
            basket.append(z["gain"][:,:,3,PRIMARY])
        for j, method in enumerate(a.METHODS):
            mask = end == folds[i-1]
            info, _ = summarize(t[mask],ids[mask,j],y[mask,j,PRIMARY].astype(float),end[mask],DAY)
            table["folds"].append(dict(fold=i,method=method,**info))
    ten = np.concatenate(basket).astype(float)
    for scope, n in (("all", len(t)), ("full", len(t)-samples[-1])):
        for j, method in enumerate(a.METHODS):
            key = dict(scope=scope, method=method)
            table["paired"].append(dict(**key, **matched(y[:n,j,PRIMARY].astype(float), ten[:n,j])))
            for h, minutes in enumerate(a.H):
                x = y[:n,j,h].astype(float)
                info, (first, counts) = summarize(t[:n], ids[:n,j], x, end[:n], minutes//5)
                if h == PRIMARY:
                    details(t[:n], end[:n], ids[:n,j], x, paths, symbols, table, info, key)
                    info.update(publications(t[:n], ids[:n,j], x, symbols, index, key, table["publications"]))
                    for k in np.argsort(-counts, kind="stable")[:20]:
                        i = first[k]
                        table["chains"].append(dict(**key, symbol=symbols[ids[i,j]], first=utc(t[i]),
                                                   initial_bp=x[i], windows=counts[k]))
                table["summary"].append(dict(**key, minutes=minutes, **info))
    for name, rows in table.items():
        if rows:
            rows.sort(key=lambda v: -len(v))
            save(name, rows)
    elapsed = a.clock(O/"elapsed.json", time.monotonic()-start)
    a.write(O/"tables.json", dict(tag=tag, seconds=elapsed, checks=checked, script=a.sha(Path(__file__)),
                                 source=str(ANN), announcement_sha=a.sha(ANN) if docs else None,
                                 notice_pairs=len(index), notices=sum(map(len,index.values())),
                                 tables={k:len(v) for k,v in table.items()}, confirmed_corporate_loss=None))
