"""EXP-04.1-R: descriptive diagnostics on frozen top choices after review."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import time
import zipfile

import numpy as np

import exp04_audit as a

OUT = a.OUT.parent/"review41"
EXCLUDE = frozenset(s+"USDT" for s in (
    "AEUR AUD BFUSD BKRW BUSD DAI EUR EURI FDUSD GBP PAX RLUSD SUSD TUSD "
    "USD1 USDC USDE USDP USDS USDSB UST USTC XUSD PAXG XAUT WBTC WBETH BETH"
).split())


def match_count(actual, expected):
    a.require(actual == expected, (actual, expected))


def mark(t, op, close, gaps, end):
    if (not gaps or t+288 > end or not t < min(gaps) < t+288
            or not np.isfinite([op, close]).all() or min(op, close) <= 0):
        return None
    return (close-op)*10000/op, -10000.


def composition(y, ids, symbols):
    out = np.isin(ids, [i for i, name in enumerate(symbols) if name in EXCLUDE])
    btt = np.isin(ids, [i for i, name in enumerate(symbols) if name == "BTTCUSDT"])
    ok = np.isfinite(y)
    kept = ok & ~out
    return dict(choices=int((ids>=0).sum()), ex_choices=int(out.sum()), observed=int(ok.sum()),
                ex_observed=int((out & ok).sum()), retained=y[kept].mean(),
                median_kept=np.median(y[kept]), median_no_btt=np.median(y[kept & ~btt]),
                zero=int((y==0).sum()), zero_kept=int((kept & (y==0)).sum()),
                zero_no_btt=int((kept & ~btt & (y==0)).sum()))


def diff(x, ten):
    return (x-ten)*10/9


def daily(x, full=False):
    b = x.reshape(-1,96)
    n = np.isfinite(b).sum(1)
    return np.nansum(b, axis=1)/np.where(n >= (96 if full else 1), n, np.nan)


def interval(days):
    n = len(days)
    rng = np.random.default_rng(27011)
    def totals(values, draws):
        cs = np.r_[0., np.cumsum(np.tile(values, 2))]
        idx = draws[:, :-1]
        return ((cs[idx+14]-cs[idx]).sum(1)
                + cs[draws[:,-1]+(n-1)%14+1]-cs[draws[:,-1]])
    samples = []
    for begin in range(0,19999,1000):
        draws = rng.integers(0,n,(min(1000,19999-begin),(n+13)//14))
        samples.extend(totals(np.nan_to_num(days),draws)/totals(np.isfinite(days),draws))
    return np.quantile(samples,[.025,.975])


def trim_delta(y):
    v = np.sort(y)
    k = len(v)//100
    return v[k:len(v)-k].mean()-v.mean()


def stamp(s):
    return int(datetime.fromisoformat(s).timestamp())//300


def last_price(sym, wanted, registry, tag):
    key = hashlib.sha256(sym.encode()).hexdigest()
    meta = registry[key]
    match_count(meta[0],sym)
    path = OUT/"prices"/(key+".npz")
    files = {}
    for group, expected in zip(("daily","archive"),meta[1:]):
        if expected:
            idx = a.ROOT/(group+"-index")/(key+".json")
            a.verify(idx,expected)
            for name, size, _ in a.get(idx)["objects"]:
                period = name.split("-5m-")[-1][:-4]
                digest = hashlib.sha256(name.encode()).hexdigest()
                folder = "monthly" if group == "archive" else "daily"
                files[period] = (a.ROOT/(folder+"-5m")/digest[:2]/(digest+".zip"), size)
    per_file = defaultdict(list)
    for t in sorted(wanted):
        date = datetime.fromtimestamp(t*300,timezone.utc).date().isoformat()
        per_file[files.get(date,files.get(date[:7]))].append(t)
    if a.ready(path, tag):
        with np.load(path) as z:
            match_count(z["ticks"].tolist(), sorted(wanted))
            return sym, dict(zip(z["ticks"], z["px"]))
    prices = {}
    for item, stamps in per_file.items():
        a.require(item is not None, (sym,stamps))
        archive, size = item
        data = archive.read_bytes()
        match_count(len(data),size)
        match_count(hashlib.sha256(data).hexdigest(),a.get(archive.with_suffix(".json"))["sha256"])
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            ticks = set(stamps)
            for line in z.read(z.namelist()[0]).splitlines():
                t = int(line.split(b",",1)[0])
                unit = 1000 if t >= 10**15 else 1
                t //= unit
                if t//300000 in ticks:
                    row = line.split(b",")
                    p = float(row[4])
                    a.require(t%300000 == 0 and int(row[6]) == (t+300000)*unit-1 and
                              0 < float(row[3]) <= p <= float(row[2]), sym)
                    match_count(prices.setdefault(t//300000,p),p)
    match_count(set(prices), wanted)
    a.checkpoint(path,tag,ticks=sorted(prices),px=[prices[t] for t in sorted(prices)])
    return sym, prices


def export(name, rows):
    with (OUT/name).open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def run():
    start = time.monotonic()
    (OUT/"prices").mkdir(parents=True,exist_ok=True)
    spec = a.APP.parents[1]/"docs/specs/binance-demo-exp04-review.md"
    files = [Path(__file__),spec,a.OUT/"missing.csv",a.OUT/"summary.csv",a.OUT/"verified.csv",
             a.OUT/"decisions.npz",a.REF/"inputs.json",a.DATA/"symbols.json"]
    source = {p.name:a.sha(p) for p in files}
    tag = hashlib.sha256(json.dumps(source).encode()).hexdigest()
    base = a.get(a.OUT/"inputs.json")
    for name in ("symbols.json","inputs.json"):
        match_count(source[name],base["sources"][name])
    a.require(a.ready(a.OUT/"decisions.npz",base["tag"]), "decisions")
    symbols = a.get(a.DATA/"symbols.json")
    match_count(len(set(symbols)&EXCLUDE),28)
    registry = a.get(a.REF/"inputs.json")["pairs"]
    with np.load(a.OUT/"decisions.npz") as z:
        t, end, ids, y = z["entry"], z["end"], z["ids"], z["y"][:,:,7].astype(float)
    def table(name):
        with (a.OUT/name).open(encoding="utf8") as f:
            return list(csv.DictReader(f))
    per_symbol = defaultdict(list)
    for row in table("missing.csv"):
        if row["scope"] == "all":
            per_symbol[row["symbol"]].append(row)
    required = defaultdict(set)
    marks = []
    for v in table("verified.csv"):
        sym = v["symbol"]
        sid = int(v["sid"])
        if sym not in per_symbol:
            continue
        path = a.OUT/"pairs"/f"{sid:03}.npz"
        a.verify(path,v["checkpoint"])
        with np.load(path) as z:
            starts, op = z["starts"], z["prices"]
            match_count(str(z["symbol"]),sym)
        for row in per_symbol[sym]:
            j = a.METHODS.index(row["method"])
            e = stamp(row["entry"])
            i = int(np.searchsorted(t,e))
            k = int(np.searchsorted(starts,e))
            match_count((t[i],ids[i,j],starts[k]),(e,sid,e))
            a.require(np.isnan(y[i,j]) and t[i]+288 <= end[i],row)
            gaps = [stamp(g) for g in row["gaps"].split("|") if g]
            if mark(e,op[k],1.,gaps,end[i]) is not None:
                required[sym].add(min(gaps)-1)
            marks.append((i,j,sym,op[k],gaps,row["reason"]))
    eligible = (ids >= 0) & ((t+288 <= end)[:,None])
    missing = eligible & ~np.isfinite(y)
    match_count(len(marks),int(missing.sum()))
    match_count(len(set((v[0],v[1]) for v in marks)),len(marks))
    print("missing",len(marks),"symbols",len(required),flush=True)
    with ThreadPoolExecutor(4) as pool:
        prices = dict(pool.map(lambda s:last_price(s,required[s],registry,tag),sorted(required)))
    rows = []
    last, stress = y.copy(),y.copy()
    for i,j,sym,op,gaps,reason in marks:
        c = prices.get(sym,{}).get(min(gaps)-1) if gaps else None
        result = mark(t[i],op,c,gaps,end[i]) if c is not None else None
        if result:
            last[i,j], stress[i,j] = result
        rows.append(dict(symbol=sym,method=a.METHODS[j],entry_tick=t[i],reason=reason,
                         opening=op if np.isfinite(op) else None,first_gap=min(gaps) if gaps else None,
                         prior_close=c if result else None,last_bp=result[0] if result else None))
    export("marks.csv",rows)
    ten = []
    for i in range(1,30):
        d = a.DATA/str(i)
        a.verify(d/"done.json",base["sources"][str(i)+"/done.json"])
        a.verify(d/"test.npz",a.get(d/"done.json")["sha256"])
        with np.load(d/"test.npz") as z:
            ten.append(z["gain"][:,:,3,7])
    ten = np.concatenate(ten).astype(float)
    result = []
    for j, name in enumerate(a.METHODS):
        x = y[:,j]
        ok = np.isfinite(x) & np.isfinite(y[:,0])
        delta = diff(x,ten[:,j])
        s = composition(x,ids[:,j],symbols)
        filled = np.isfinite(last[:,j]) & missing[:,j]
        match_count(s["observed"]+missing[:,j].sum(),int(eligible[:,j].sum()))
        s.update(method=name, unknown=missing[:,j].sum(), filled=filled.sum(),
                 unknown_end=sum(m["method"]==name and m["reason"].endswith("END") for m in rows),
                 raw=np.nanmean(x), last=np.nanmean(last[:,j]), stress=np.nanmean(stress[:,j]),
                 filled_mean=last[filled,j].mean(), paired_trim_n=ok.sum(),
                 trim=trim_delta(x[ok]), trim_random=trim_delta(y[ok,0]),
                 n_pairs=np.isfinite(delta).sum(), window_mean=np.nanmean(delta))
        for full,prefix in [(False,"day"),(True,"full")]:
            d = daily(delta,full)
            lo, hi = interval(d)
            s.update({prefix+"_n":np.isfinite(d).sum(),prefix+"_mean":np.nanmean(d),
                      prefix+"_lo":lo,prefix+"_hi":hi})
        result.append(s)
    export("comparison.csv",result)
    a.write(OUT/"manifest.json",dict(inputs=source,tag=tag,exclude=sorted(EXCLUDE),
                                  elapsed=time.monotonic()-start,after_review=True,promotion=False))
