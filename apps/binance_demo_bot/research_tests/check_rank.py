import numpy as np,json,hashlib,collections
from pathlib import Path
d=Path(__file__).resolve().parents[1]/".runtime"/"exp01-economic"/"h04-results"
names=json.loads((d/"symbols.json").read_text())
leaders=[]
for i in range(1,30):
    f=d/str(i)
    j=json.loads((f/"done.json").read_text())
    with np.load(f/"test.npz") as p:
        assert j["validation_max"]<int(p["start"])-192
        leaders.extend(p["leaders"][:,1].tolist())
print(collections.Counter(names[x] for x in leaders if x>=0).most_common(6))
total=0
for path in d.glob("*-portfolio.json"):
    r=json.loads(path.read_text())
    for item in list(r["main"].values())+sum(r["episodes"].values(),[]):
        cash=100;finish=0
        for sym,start,end,price,close,q,cost,balance in item["trades"]:
            assert start>=finish and price*q<=30.000001
            cash+=(close-price)*q-cost
            assert abs(cash-balance)<1e-8
            finish=end
            total+=1
        if item["unknown"] is None:assert abs(cash-item["curve"][-1])<1e-8
print(total)
