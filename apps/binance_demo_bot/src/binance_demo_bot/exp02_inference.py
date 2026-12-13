"""Retrospective multiple-testing diagnostics, no live connections."""
import csv
import json
import math
from datetime import date,timedelta
from itertools import combinations
import numpy as np
from scipy.stats import norm,rankdata,skew,kurtosis
from exp02_costs import digest
from exp02_execution import ROOT as SOURCE

ROOT = SOURCE/"inference"
START = date(2019,11,1)


def date_check(i,stamp):
    if not 0<=i<185 or str(START+timedelta(days=i*14))!=stamp:
        raise ValueError((i,stamp))
    return i


def unique(data):
    out,aliases = {},{}
    for name,x in data.items():
        alias = next((k for k,y in out.items() if np.array_equal(x,y,equal_nan=True)),name)
        aliases[name] = alias
        if alias==name:
            out[name] = x
    return out,aliases


def save(file,header,rows):
    with (ROOT/file).open("w",newline="",encoding="utf8") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        for row in rows:
            writer.writerow([None if isinstance(x,float) and not np.isfinite(x) else x for x in row])


def read():
    data,paths,hashes = {},{},{}
    def record(file):
        value = digest(file)
        hashes[str(file.relative_to(SOURCE))] = value
        return value
    for i in range(185):
        file = SOURCE/f"{i:03}.json"
        record(file)
        item = json.loads(file.read_text())
        assert item["origin"]==1747296+i*1344
        for model in ("base","sd50","sd100"):
            for mode in "BCDEF":
                key = f"{model}/{mode}/strict"
                data.setdefault(key,np.full(185,np.nan))[i] = item["logs"][key]["net"]
    for folder,keys,field,count in [
            ("controls",["policy"],"net",66),("costs",["threshold","cost"],"strict",30),
            ("timing",["shift","delay","threshold"],"strict",72),
            ("stability",["policy"],"net",30)]:
        base = SOURCE/folder
        stamps = {s[66:]:s[:64] for s in (base/"sha256.txt").read_text().splitlines()}
        file = base/"windows.csv"
        assert record(file)==stamps[file.name]
        table = {}
        with file.open(encoding="utf8") as f:
            for r in csv.DictReader(f):
                i = date_check(int(r["block"]),r["date"])
                label = "/".join(r[k] for k in keys)
                rows = table.setdefault(label,{})
                assert i not in rows
                rows[i] = float(r[field]) if r[field] else np.nan
                assert bool(r["unknown"])==np.isnan(rows[i])
        assert len(table)==count and all(len(v)==185 for v in table.values())
        table = {k:np.array([v[i] for i in range(185)]) for k,v in table.items()}
        if folder=="controls":
            assert np.all(table["A"]==0)
            table = {k:np.mean([x for name,x in table.items() if name.startswith(k)],0)
                     for k in "BCDEFGHI"}
        if folder=="stability":
            for label,x in table.items():
                file = base/(label+".json")
                assert record(file)==stamps[file.name]
                rec = json.loads(file.read_text())
                np.testing.assert_equal(x,np.array([q["net"] for q in rec["strict"]],float))
                for mode in ("fixed","carry"):
                    q = rec[mode]
                    if q["net"] is None:
                        continue
                    assert len(q["daily"])==2590
                    v = np.diff(np.r_[100.,q["daily"][13::14]])
                    assert abs(v.sum()-q["net"])<1e-7
                    paths[label+"/"+mode] = v
        data.update({folder+"/"+k:v for k,v in table.items()})
    assert len(data)==155
    for key in ["controls/B","costs/22/22","timing/0/5/22","stability/22-base0"]:
        np.testing.assert_equal(data[key],data["base/C/strict"])
    pairs = [("controls/B","controls/C"),("controls/H","controls/D"),
             ("stability/35-base0","stability/22-base0"),
             ("stability/35-clean0","stability/35-base0"),
             ("stability/35-repeat","stability/35-union"),
             ("stability/35-vote","stability/35-union")]
    diff = {a+" minus "+b:data[a]-data[b] for a,b in pairs}
    (ROOT/"sources.json").write_text(json.dumps(hashes,indent=2))
    return data,diff,paths


def holm(p):
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(1,np.maximum.accumulate(np.asarray(p)[order]*np.arange(len(p),0,-1)))
    return adjusted


def power(z,critical,se):
    return [se*(critical-np.quantile(z,.2)),*[np.mean(z+x/se>critical) for x in (.25,.5,1)]]


def infer(a,k,length,b=19999):
    ok = np.isfinite(a).all(1)
    n = int(ok.sum())
    assert n>10
    x = a[ok]
    mu = x.mean(0)
    rng = np.random.default_rng(27011)
    weights = np.zeros((b,len(a)),np.int16)
    idx = rng.integers(len(a),size=b)
    rows = np.arange(b)
    for j in range(len(a)):
        if j:
            idx = np.where(rng.random(b)<1/length,rng.integers(len(a),size=b),(idx+1)%len(a))
        weights[rows,idx] += 1
    w = weights[:,ok].astype(float)
    assert np.all(w.sum(1)>0)
    noise = (w@x)/w.sum(1,keepdims=True)-mu
    se = noise.std(0,ddof=1)
    assert np.all(se>0)
    t,z = mu/se,noise/se
    maximum = z.max(1)
    def tail(sample,value):
        return (1+(sample>=value).sum(axis=0))/(b+1)
    raw = tail(z,t)
    adjusted = tail(maximum[:,None],t)
    white = tail(noise[:,:k].max(1),max(0,mu[:k].max()))
    drift = np.where(t[:k]<-np.sqrt(2*np.log(np.log(n))),t[:k],0.)
    spa = tail((z[:,:k]+drift).max(1),max(0,t[:k].max()))
    critical = np.quantile(maximum,.95,method="higher")
    fixed = np.quantile(z,.95,axis=0,method="higher")
    effort = []
    for i,s in enumerate(se):
        line = []
        for boundary in (fixed[i],critical):
            line.extend(power(z[:,i],boundary,s))
            line.append(math.ceil(len(a)*(s*(boundary+norm.ppf(.8))/.5)**2))
        effort.append(line)
    return dict(n=n,white=white,spa=spa,critical=critical,raw=raw,adjusted=adjusted,
                holm=holm(raw),mean=mu,se=se,t=t,lower=mu-critical*se,effort=effort)


def ratios(x):
    return x.mean(0)/x.std(0,ddof=1)


def dsr(x):
    r = ratios(x)
    gamma = np.euler_gamma
    k = len(r)
    benchmark = r.std(ddof=1)*((1-gamma)*norm.ppf(1-1/k)+gamma*norm.ppf(1-1/(k*np.e)))
    variance = 1-skew(x,axis=0)*r+(kurtosis(x,axis=0,fisher=False)-1)*r*r/4
    return norm.cdf((r-benchmark)*np.sqrt((len(x)-1)/variance))


def pbo(x):
    groups = np.array_split(np.arange(len(x)),10)
    bad = total = 0
    for selected in combinations(range(10),5):
        train = np.zeros(len(x),bool)
        train[np.concatenate([groups[i] for i in selected])] = True
        winner = ratios(x[train]).argmax()
        rank = rankdata(ratios(x[~train]))[winner]
        bad += int(rank<=(x.shape[1]+1)/2)
        total += 1
    return bad,total


def nested(x):
    def complete(a):
        return a[np.isfinite(a).all(1)]
    def pick(stop,width):
        history = complete(x[max(0,stop-width):stop])
        return int(history.mean(0).argmax()) if len(history) else None
    choices = []
    for stop in range(65,185,12):
        widths = (26,52,185)
        scores = []
        for width in widths:
            values = []
            for cut in range(stop-24,stop,8):
                choice = pick(cut,width)
                if choice is not None:
                    values.extend(complete(x[cut:cut+8])[:,choice])
            scores.append(np.mean(values) if values else -np.inf)
        width = widths[np.argmax(scores)]
        choices.append((stop,width,pick(stop,width)))
    return choices


def walk(data):
    keys = sorted(k for k in data if k.startswith("stability/"))
    x = np.column_stack([data[k] for k in keys])
    rows = []
    for start,width,pick in nested(x):
        assert pick is not None
        for j in range(start,start+12):
            v = x[j]
            rows.append([j,START+timedelta(days=j*14),start,width,keys[pick],np.isfinite(v).all(),
                         v[pick],v[keys.index("stability/35-base0")],v[keys.index("stability/35-clean0")]])
    save("nested.csv","block date cutoff lookback policy common selected base35 clean35".split(),rows)
    values = np.array([row[-3:] for row in rows if row[5]])
    print("nested",len(values),values.mean(0),np.median(values,0),(values>0).sum(0))


def run():
    ROOT.mkdir(exist_ok=True)
    data,diff,paths = read()
    base,aliases = unique(data)
    save("aliases.csv",["source","unique"],aliases.items())
    walk(data)
    stats,tests,effort = [],[],[]
    for name,strategies,contrasts in (("strict",base,diff),("continuous",paths,{})):
        keys = list(strategies)+list(contrasts)
        k = len(strategies)
        a = np.column_stack([*strategies.values(),*contrasts.values()])
        ok = np.isfinite(a).all(1)
        save(name+".csv",["block","date","common",*keys],
             ([j,START+timedelta(days=j*14),bool(ok[j]),*v] for j,v in enumerate(a)))
        scores = np.full(len(keys),np.nan)
        bad = total = None
        if name=="strict":
            x = a[ok,:k]
            scores[:k] = dsr(x)
            bad,total = pbo(x)
        for length in (4,2,8):
            s = infer(a,k,length)
            best = int(s["mean"][:k].argmax())
            stats.append([name,length,k,len(keys),s["n"],s["white"],s["spa"],s["critical"],
                          keys[best],scores[best],bad,total])
            print(stats[-1],flush=True)
            for j,key in enumerate(keys):
                tests.append([name,length,key,np.isfinite(a[:,j]).sum(),s["n"],
                              *[s[field][j] for field in ("mean","se","t","raw","adjusted","holm","lower")],
                              scores[j]])
                effort.append([name,length,key,*s["effort"][j]])
    save("families.csv","family length candidates tests common white spa critical best dsr_best bad splits".split(),stats)
    save("tests.csv","family length policy known common mean se t raw maxT holm lower dsr".split(),tests)
    save("power.csv",["family","length","policy"]+[m+"_"+v for m in ("fixed","joint")
         for v in ("mde80","power025","power050","power100","starts050")],effort)
    files = sorted([*ROOT.glob("*.csv"),ROOT/"sources.json"])
    (ROOT/"sha256.txt").write_text("".join(digest(f)+"  "+f.name+"\n" for f in files))
