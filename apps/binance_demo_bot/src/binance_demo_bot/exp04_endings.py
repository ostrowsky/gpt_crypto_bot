"""Post-review diagnostics on original choices. No backfilled trading filters."""
import csv
from collections import defaultdict
from datetime import datetime,timezone
import json
from pathlib import Path
import re

import numpy as np

import exp04_audit as a
import exp04_replay as gate
from exp04_tables import ANN
from exp04_review import OUT as REVIEW


def runs(ticks):
    ordered = np.sort(ticks)
    if not len(ordered):
        return []
    return np.diff(np.r_[0,np.flatnonzero(np.diff(ordered)!=3)+1,len(ordered)]).tolist()


def lever(names):
    pairs = (("UP","DOWN"),("DOWN","UP"),("BULL","BEAR"),("BEAR","BULL"))
    return {s for s in names for left,right in pairs
            if s.endswith(left+"USDT") and s[:-4-len(left)]+right+"USDT" in names}


def decode(title):
    pattern = (r"Binance (?:Announced the First Batch of Vote to Delist Results and )?"
               r"Will Delist ([A-Z0-9, &]+(?:and [A-Z0-9]+)?) on (\d{4}-\d\d-\d\d)")
    m = re.fullmatch(pattern,title)
    if not m:
        return [],None
    return [s+"USDT" for s in re.split("[, &]+",m[1].replace(" and "," ")) if s],m[2]


def availability(records, when):
    if not records:
        return "UNKNOWN","UNKNOWN"
    earlier = [(p,s) for p,s,_ in records if p < when]
    pub = "BEFORE" if earlier else "NOT_BEFORE"
    if any(s is not None and p <= s < when for p,s in earlier):
        return pub,"BEFORE"
    return pub,"UNKNOWN" if any(s is None or s < p for p,s in earlier) else "NOT_BEFORE"


def hybrid(reason, last):
    if not last:
        return None
    return -10000. if reason.endswith("END") else float(last)


def save(path, rows):
    with path.open("w",encoding="utf8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run():
    root = gate.OUT
    status = a.get(root/"status.json")
    a.require(status["status"]=="PASS" and len(status["folds"])==29,"replay required")
    a.require(gate.signature(a.get(root/"inputs.json"))==status["tag"],"stale tag")
    charge = gate.budget()
    names = a.get(a.DATA/"symbols.json")
    leverage = lever(names)
    a.require(len(leverage)==50 and "JUPUSDT" not in leverage and "SYRUPUSDT" not in leverage,"group")
    calendar = defaultdict(list)
    selected = []
    for record in map(json.loads,ANN.read_text(encoding="utf8").splitlines()):
        if record["catalog"]!=161 or record["t_pub"]>=a.CUTOFF*300000 or record["source"]!="binance":
            continue
        syms, date = decode(record["title"])
        selected.append(record)
        for symbol in syms:
            calendar[symbol,date].append((record["t_pub"],record.get("t_seen"),record["url"]))
    with (REVIEW/"marks.csv").open(encoding="utf8") as f:
        marks = list(csv.DictReader(f))
    a.require(a.ready(a.OUT/"decisions.npz",a.get(a.OUT/"inputs.json")["tag"]),"source")
    with np.load(a.OUT/"decisions.npz") as z:
        entry,ids,y = z["entry"],z["ids"],z["y"][:,:,7].astype(float)
    rows, events = [],[]
    for j,method in enumerate(a.METHODS):
        x = y[:,j]
        blend = x.copy()
        groups = defaultdict(list)
        for v in marks:
            if v["method"]!=method:
                continue
            t = int(v["entry_tick"])
            i = int(np.searchsorted(entry,t))
            a.require(t==entry[i] and v["symbol"]==names[ids[i,j]] and not np.isfinite(x[i]),"mark")
            value = hybrid(v["reason"],v["last_bp"])
            if value is not None:
                blend[i] = value
            if v["reason"].endswith("END"):
                groups[v["symbol"],int(v["first_gap"])].append(t-1)
        lengths, published, seen = [],0,0
        for (sym,gap), decisions in sorted(groups.items()):
            date = datetime.fromtimestamp(gap*300,timezone.utc).date().isoformat()
            docs = calendar[sym,date]
            series = runs(decisions)
            lengths.append(max(series))
            pub, delivered = availability(docs,min(decisions)*300000)
            pub_count = sum(availability(docs,t*300000)[0]=="BEFORE" for t in decisions)
            seen_count = sum(availability(docs,t*300000)[1]=="BEFORE" for t in decisions)
            published += pub_count
            seen += seen_count
            events.append(dict(method=method,symbol=sym,gap_tick=gap,date=date,lever=sym in leverage,
                               decisions=len(decisions),first_tick=min(decisions),last_tick=max(decisions),
                               runs=len(series),max_run=max(series),pub_first=pub,seen_first=delivered,
                               pub_windows=pub_count,seen_windows=seen_count,sources=json.dumps(docs)))
        sub = [v for v in events if v["method"]==method]
        chosen = np.isin(ids[:,j],[i for i,name in enumerate(names) if name in leverage])
        known = np.isfinite(x)
        n = len(groups)
        rows.append(dict(method=method,windows=sum(map(len,groups.values())),events=n,
                         repeated=sum(len(t)>1 for t in groups.values()),
                         consecutive=sum(m>=2 for m in lengths),separated=sum(v["runs"]>1 for v in sub),
                         median_longest=np.median(lengths) if n else None,maximum=max(lengths,default=0),
                         lever_events=sum(v["lever"] for v in sub),
                         pub_first=sum(v["pub_first"]=="BEFORE" for v in sub),
                         unknown=sum(v["pub_first"]=="UNKNOWN" for v in sub),
                         seen_first=sum(v["seen_first"]=="BEFORE" for v in sub),
                         published_windows=published,seen_windows=seen,
                         total_choices=(ids[:,j]>=0).sum(),lever_choices=chosen.sum(),known=known.sum(),
                         lever_known=(known & chosen).sum(),original=x[known].mean(),
                         leveraged=x[chosen&known].mean() if (chosen&known).any() else None,
                         retained=x[~chosen&known].mean(),hybrid_n=np.isfinite(blend).sum(),
                         hybrid_bp=np.nanmean(blend)))
    save(root/"events.csv",events)
    save(root/"review.csv",rows)
    a.write(root/"review.json",dict(tag=status["tag"],source=a.sha(ANN),marks=a.sha(REVIEW/"marks.csv"),
                                  script=a.sha(Path(__file__)),catalog=len(selected),lever=sorted(leverage),
                                  explicit_dates=len([k for k,v in calendar.items() if v]),seconds=charge()))
