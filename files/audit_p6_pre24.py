"""Offline only: docs/specs/p6-pre24.md."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import audit_p6_b_null as n
from audit_p6_exit_pair import alternate
from audit_p6_crest import origins

b = n.m.bridge
ROOT = n.ROOT/"pre24"
NAMES = np.array(b.a.sample()["symbols"])
assert len(set(NAMES))==659
END = n.m.prior.jan(2024)
START = n.m.prior.jan(2017)
FIRST = n.m.prior.jan(2019)
EXTRA = ["other","sale","full","resolved"]
COL = n.COL + EXTRA


def cut(z):
    return z[:np.searchsorted(z[:,0],END)]


def block(z,sid):
    z = z[int(-z[0,0])%4:]
    z = z[:len(z)//4*4]
    if len(z)<1468:
        return [],[]
    assert z[-1,0]<END
    legs,r = n.block_data(z,sid)
    if not len(r):
        return legs,[]
    t,o,h,l,c,_ = z.T
    high,low = h.reshape(-1,4).max(1),l.reshape(-1,4).min(1)
    sd,atr,_,_ = b.live.features(t[::4]/4,high,low,c[3::4])
    p = dict(o=o[::4],c=c[3::4],sd=sd,atr=atr)
    warm = np.flatnonzero(np.isfinite(sd))[0]
    bottom = origins(p["c"],sd,warm)
    top = bottom.copy()
    for i in range(warm+1,len(top)):
        if bottom[i]!=i:
            top[i] = i if p["c"][i]>p["c"][top[i-1]] else top[i-1]
    done,bound = b.swings(p["c"][warm:],sd[warm:])
    anchor = int(t[0])+4*(warm+1)
    lookup = {anchor+4*a:(anchor+4*k,.2*p["c"][warm+a]+.8*p["c"][warm+k]) for a,k,_ in done}
    alt = np.full((len(r),4),np.nan)
    for j in np.flatnonzero(r[:,7]):
        entry = int(r[j,1])
        i = (entry-int(t[0]))//4
        x = alternate(p,i,bottom,top)[1]
        if x<len(top):
            peak,floor = lookup.get(r[j,2],(-1000,np.inf))
            net = p["o"][x]/p["o"][i]*b.FEE-1
            stamp = int(t[0])+4*x
            alt[j] = net,stamp,int(abs(stamp-peak)<=24 and p["o"][x]>=floor and net>0),int(entry<=anchor+4*bound)
    return legs,np.column_stack((r[:,:9],alt,r[:,9:]))


def prepare(worker=0,total=1):
    ROOT.mkdir(exist_ok=True)
    for sid in range(worker,659,total):
        path = ROOT/f"{sid}.npz"
        if path.exists():
            continue
        z = cut(np.load(b.ROOT/(NAMES[sid]+".npy"),mmap_mode="r"))
        data = dict(count=len(z),first=z[0,0] if len(z) else -1)
        for seed in range(6):
            rows,legs = [],[]
            if len(z):
                for part in np.split(z,np.flatnonzero(np.diff(z[:,0])!=1)+1):
                    if len(part)<1468:
                        continue
                    a,r = block(n.shuffle(part,seed,sid),sid)
                    legs.extend(a)
                    if len(r):
                        rows.append(r)
            data["s"+str(seed)] = np.vstack(rows) if rows else np.empty((0,len(COL)+26))
            data["l"+str(seed)] = np.array(legs,dtype=int)
        temp = path.with_suffix(".tmp.npz")
        np.savez(temp,**data)
        temp.replace(path)
        if (sid-worker)%(total*20)==0:
            print(sid,flush=True)


def sample(seed):
    arrays,coverage = [],[]
    for sid,sym in enumerate(NAMES):
        with np.load(ROOT/f"{sid}.npz") as f:
            rows = f["s"+str(seed)]
            arrays.append(rows)
            coverage.append((sym,int(f["count"]),int(f["first"]),len(rows),len(f["l"+str(seed)])))
    if seed==0:
        pd.DataFrame(coverage,columns="symbol hours first alerts legs".split()).to_csv(ROOT/"coverage.csv",index=False)
    v = np.vstack(arrays)
    d = pd.DataFrame(v[:,:len(COL)],columns=COL)
    x = v[:,len(COL):]
    d["sym"] = NAMES[d.sid.to_numpy(int)]
    for col in ["known","hit","P6A"]:
        d[col] = d[col].astype(bool)
    d["day"] = d.entry.astype(int)//24
    d["year"] = pd.to_datetime(d.day,unit="D").dt.year
    for y in range(2019,2024):
        train = n.m.prior.train_mask(d,y).to_numpy() & ~d.P6A.to_numpy()
        test = (d.year==y).to_numpy() & ~d.P6A.to_numpy()
        d.loc[test,"b"] = n.m.rank(x,d.hit,train,test)
    assert (d.entry<END).all() and d.exit.max()<END and d.sale.max()<END
    d["keep"] = d.P6A | (d.b>=.65)
    return d


def prices(seed):
    px = np.full((END-START,len(NAMES)),np.nan)
    for sid,sym in enumerate(NAMES):
        z = cut(np.load(b.ROOT/(sym+".npy"),mmap_mode="r"))
        if not len(z):
            continue
        for part in np.split(z,np.flatnonzero(np.diff(z[:,0])!=1)+1):
            a = n.shuffle(part,seed,sid)
            px[a[:,0].astype(int)-START,sid] = a[:,1]
    # Hourly rebalanced, unavailable next quote marks an unchanged holding.
    valid = np.isfinite(px[:-1])
    ret = np.nansum(px[1:]/px[:-1]-1,axis=1)/np.maximum(1,valid.sum(1))
    market = np.r_[1.,np.cumprod(1+ret)]
    return px,market


def book(s,px,market,start,stress=False):
    cash = benchmark = 1.
    positions = {}
    accepted,stale = [],set()
    missing = {}
    resumed = written = 0
    equity,exposure,ref = [],[],[]
    entries = {}
    for r in s.sort_values(["entry","sym"]).itertuples():
        entries.setdefault(int(r.entry),[]).append(r)
    for t in range(start,END):
        i = t-START
        for sid,(until,qty,last) in list(positions.items()):
            price = px[i,sid]
            if not np.isfinite(price):
                stale.add(sid)
                if stress and t-missing.setdefault(sid,t)>=167:
                    written += 1
                    del positions[sid]
                    missing.pop(sid)
                    continue
                price = last
            elif stress and sid in missing:
                resumed += 1
                missing.pop(sid)
                until = t
            if until==t:
                cash += qty*price*(1-b.COST)
                del positions[sid]
            else:
                positions[sid] = until,qty,price
        nav = cash+sum(q*p for _,q,p in positions.values())
        for r in entries.get(t,[]):
            sid = int(r.sid)
            cost = min(nav/20,cash)
            if cost<=1e-10 or len(positions)>=20 or sid in positions:
                continue
            price = px[i,sid]
            assert price>0
            positions[sid] = r.exit,cost/(price*(1+b.COST)),price
            cash -= cost
            accepted.append(r.Index)
        value = sum(q*p for _,q,p in positions.values())
        nav = value+cash
        equity.append(nav)
        exposure.append(value/nav)
        ref.append(benchmark)
        if t+1<END:
            benchmark *= 1+exposure[-1]*(market[i+1]/market[i]-1)
    def dd(x):
        a = np.r_[1.,x]
        return 100*(a/np.maximum.accumulate(a)-1).min()
    g = s.loc[accepted]
    return [len(g),len(n.m.legs(g[g.hit])),equity[-1],dd(equity),np.mean(exposure)*100,
            ref[-1],dd(ref),len(positions),len(stale)] + ([resumed,written] if stress else [])


def daily_basket(px):
    # Same 61-day age requirement, daily rebalance. Carry missing
    # quotes up to one week and charge a total loss on timeout.
    wealth = np.ones(len(px))
    age = np.zeros(px.shape[1],int)
    missing = age.copy()
    weights = np.zeros(px.shape[1])
    last = np.zeros(px.shape[1])
    for i,row in enumerate(px):
        ok = np.isfinite(row)
        move = np.ones(len(row))
        mark = ok & (last>0)
        move[mark] = row[mark]/last[mark]
        missing = np.where(ok,0,missing+1)
        move[missing>=168] = 0
        if i and weights.sum()>0:
            weights *= move
            wealth[i] = wealth[i-1]*weights.sum()
            weights /= max(weights.sum(),1e-15)
        elif i:
            wealth[i] = wealth[i-1]
        age = np.where(ok,age+1,0)
        last[ok] = row[ok]
        if i%24==0:
            tradable = age>61*24
            if tradable.any():
                weights[ok] = 0
                weights += tradable*(max(0,1-weights.sum())/tradable.sum())
    return wealth


def claude(s):
    out = s.copy()
    out["net"],out["exit"] = s.other,s.sale
    out["hit"],out["known"] = s.full==1,s.resolved==1
    return out


def expected(d,s,key):
    counts = d.groupby(key).size()
    chosen = s.groupby(key).size()
    hits = d[d.hit].groupby(["sym","leg",key]).size().rename("h").reset_index()
    size = hits[key].map(counts)
    take = hits[key].map(chosen).fillna(0)
    prob = (1-hits.h/size).where(take>0,1.)
    hits["miss"] = prob.where(take<2,prob*(size-hits.h-1)/(size-1).clip(lower=1))
    return (1-hits.groupby(["sym","leg"]).miss.prod()).sum()


def signals(d,s,market):
    k = s[s.known]
    a = k[k.leg>=0]
    g = s.dropna(subset=["net"])
    i,j = g.entry.to_numpy(int)-START,g.exit.to_numpy(int)-START
    mkt = market[j]/market[i]-1
    ctrl = []
    for year,t,span in zip(g.year,i,j-i):
        lo = max(n.m.prior.jan(year)-START, int(d.entry.min())-START)
        hi = min(n.m.prior.jan(year+1)-START,len(market)-span)
        times = np.arange(lo,hi)
        times = times[times!=t]
        ctrl.append((market[times+span]/market[times]-1).mean() if len(times) else np.nan)
    byhour = d.groupby("entry").net
    hour = g.entry.map(byhour.mean())
    count = g.entry.map(byhour.count())
    same = (g.net-hour)[count>1]
    other = same*count[count>1]/(count[count>1]-1)
    best = g.groupby("year").net.mean().idxmax()
    return [len(s),s.day.nunique(),len(k),len(a),len(n.m.legs(a)),len(n.m.legs(k[k.hit])),
            expected(d,s,"day"),expected(d,s,"entry"),len(g),100*g.net.mean(),
            100*g[g.year!=best].net.mean(),100*(g.net-hour).mean(),len(same),100*other.mean(),
            100*mkt.mean(),100*np.nanmean(mkt-ctrl),100*(g.net-mkt).mean(),(j-i).mean()/24]


def week(d,s,px,market):
    t = s.entry.to_numpy(int)-START
    ok = t+168<len(market)
    t = t[ok]
    ids = s.sid.to_numpy(int)[ok]
    returns = px[t+168,ids]/px[t,ids]-1
    basket = market[t+168]/market[t]-1
    ref = []
    for y in s.year.to_numpy()[ok]:
        lo = max(n.m.prior.jan(y)-START,int(d.entry.min())-START)
        hi = min(n.m.prior.jan(y+1)-START,len(market)-168)
        ref.append((market[lo+168:hi+168]/market[lo:hi]-1).mean())
    return [len(t),np.isfinite(returns).sum(),100*np.mean(basket-ref),100*np.nanmean(returns-basket)]


def evaluate():
    rows,books,pairs = [],[],[]
    for seed in range(6):
        data = sample(seed)
        px,market = prices(seed)
        for window in ("full","B","review"):
            start = {"full":START,"B":FIRST,"review":n.m.prior.jan(2020)}[window]
            d = data[data.entry>=start].copy()
            p = n.first_two(d[d.P6A])
            c = claude(p)
            both = p.net.notna() & c.net.notna()
            delta = c.net[both]-p.net[both]
            pairs.append([seed,window,len(p),both.sum(),100*p.net[both].mean(),
                          100*c.net[both].mean(),100*delta.mean(),100*delta.median(),
                          len(n.m.legs(p[both & p.hit])),len(n.m.legs(c[both & c.hit]))])
            sets = dict(P6A=p,Claude=c)
            if window!="full":
                ab = n.first_two(d[d.keep])
                sets.update(raw=d.sort_values(["entry","sym"]).groupby("day").head(2),
                            priority=n.first_two(d.assign(b=0)),ensemble=ab,
                            protected=ab[ab.P6A],filtered=ab[~ab.P6A])
            for label,s in sets.items():
                pool = d
                if label=="Claude":
                    pool = pd.concat([d[~d.P6A],claude(d[d.P6A])])
                rows.append([seed,window,label,*signals(pool,s,market),*week(d,s,px,market)])
                if window!="review" and label in ("P6A","Claude","ensemble"):
                    books.append([seed,window,label,*book(s,px,market,start)])
                if seed==0 and window=="full":
                    s.to_csv(ROOT/(label+".csv"),index=False)
        print(seed,len(data),flush=True)
        for name,output,fields in [
            ("signals",rows,"rule alerts days known early legs cycles randDay randHour closed mean dropBest hour comparable others market timing excess duration n7 priced7 timing7 excess7"),
            ("books",books,"rule trades cycles equity drawdown exposure basket basketDD open stale"),
            ("pairs",pairs,"alerts matched GPT Claude delta median gptCycles claudeCycles")]:
            pd.DataFrame(output,columns=("seed period "+fields).split()).to_csv(ROOT/(name+".csv"),index=False)


def sensitivity():
    rows = []
    for seed in range(6):
        px,_ = prices(seed)
        market = daily_basket(px)
        parts = []
        for sid in range(len(NAMES)):
            with np.load(ROOT/f"{sid}.npz") as data:
                r = data["s"+str(seed)]
                parts.append(r[r[:,7]==1,:len(COL)])
        d = pd.DataFrame(np.vstack(parts),columns=COL)
        d["sym"] = NAMES[d.sid.to_numpy(int)]
        d["day"] = d.entry//24
        d["year"] = pd.to_datetime(d.day,unit="D").dt.year
        d["hit"] = d.hit.astype(bool)
        p = d.sort_values(["entry","sym"]).groupby("day").head(2)
        for name,s in [("P6A",p),("Claude",claude(p))]:
            best = s.groupby("year").net.sum().idxmax()
            rows.append([seed,name,best,s.loc[s.year!=best,"net"].mean()*100,
                         *book(s,px,market,START,True)])
        fields = "seed rule best dropSum trades cycles equity drawdown exposure basket basketDD open stale resumed written"
        pd.DataFrame(rows,columns=fields.split()).to_csv(ROOT/"stress.csv",index=False)
        print("stress",seed,flush=True)


if __name__=="__main__":
    prepare()
    evaluate()
    sensitivity()
