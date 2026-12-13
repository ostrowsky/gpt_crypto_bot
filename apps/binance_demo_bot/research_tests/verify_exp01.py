"""Run with Python 3.11+ from the extracted evidence directory. No network."""
import csv
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def check(root,name,digest):
    path = (root/name).resolve()
    require(path.is_relative_to(root.resolve()),name)
    with path.open("rb") as f:
        require(hashlib.file_digest(f,"sha256").hexdigest()==digest,name)


def same(x,y):
    require(math.isclose(float(x),float(y),rel_tol=1e-9,abs_tol=1e-7),(x,y))


def audit(row,ids,cost):
    last = total = 0
    for sid,t,end,op,cl,qty,fee,gap,pnl in row["trades"]:
        require(1<=t<end<=4032 and t>=last and (t-1)%36==0,"timing")
        require(0<=sid==ids[(t-1)//36] and 5<=qty*op<=30.000001,"entry")
        same(fee,qty*op*cost/10000)
        same(pnl,(cl-op)*qty-fee)
        require(not gap and cl>0,"strict")
        total += pnl
        last = end
    if row["net"] is not None:
        same(row["net"],total)


def drawdown(v):
    high = v[0]
    worst = 0
    for x in v:
        high = max(high,x)
        worst = max(worst,1-x/high)
    return worst*100


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def table(p):
    with p.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def main(root):
    manifest = read(root/"sha256.json")
    for name,digest in manifest.items():
        check(root,name,digest)
    print("SHA256",len(manifest))
    folder = root/"early"/"robust"
    summary = table(folder/"summary.csv")
    paths = table(folder/"paths.csv")
    require(len(summary)==68 and len(paths)==204,"matrix size")
    count = trades = 0
    for c in (22,44):
        rows = [read(folder/f"{c}-{i:03}.json") for i in range(185)]
        names = {k for k in rows[0] if "/" not in k}
        require(len(names)==34,"variants")
        for i,ep in enumerate(rows):
            signals = read(root/"early"/"E4"/f"{i:03}.json")
            require(signals["origin"]*900==1572566400+i*1209600,"date")
            for name in names:
                r = ep[name]
                audit(r,signals["leaders"][:96],c)
                require((r["net"] is None)==(r["unknown"] is not None),"missing")
                if r["net"] is not None:
                    same(r["net"],r["daily"][-1]-100)
                count += 1
                trades += len(r["trades"])
        for s in summary:
            if int(s["cost"])!=c:
                continue
            v = [ep[s["name"]]["net"] for ep in rows]
            d = [x-ep["base"]["net"] for x,ep in zip(v,rows)
                 if x is not None and ep["base"]["net"] is not None]
            a = sorted(x for x in v if x is not None)
            for field,val in dict(known=len(a),unknown=185-len(a),wins=sum(x>0 for x in a),
                                  mean=statistics.mean(a),median=statistics.median(a),
                                  without_top3=statistics.mean(a[:-3]),pairs=len(d),
                                  delta=statistics.mean(d)).items():
                same(s[field],val)
        for s in paths:
            if int(s["cost"])!=c:
                continue
            stamp,n = {"2019":(0,2590),"2022":(1640995200,1798),"2024":(1704067200,1068)}[s["year"]]
            tag = s["name"]+"/"+str(stamp)
            blocks = [ep[tag] for ep in rows if tag in ep]
            v = [100.]+[x for daily,g,w in blocks for x in daily]
            require(len(v)==n+1,"duration")
            gap = tag+"/gap"
            strict = next((i*14+ep[gap]//288-2590+n for i,ep in enumerate(rows) if gap in ep),n)
            for field,val in dict(days=n,net=v[-1]-100,wins=sum(b>a for a,b in zip(v,v[1:])),
                                  dd_pct=drawdown(v),gaps=sum(b[1] for b in blocks),
                                  writeoffs=sum(b[2] for b in blocks),strict_days=strict,
                                  strict_net=v[strict]-100).items():
                same(s[field],val)
    print("E4C windows",count,"trade records",trades,"summaries",len(summary),"paths",len(paths))
    print("Arithmetic and integrity checks completed. No profitability certification.")


if __name__=="__main__":
    main(Path(sys.argv[1] if len(sys.argv)>1 else "."))
