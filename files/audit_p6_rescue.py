"""Book observations available at first-day loss decisions."""
import sys
from pathlib import Path
import json
import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_p6_exit_pair import prev, t, x, OUT, export
from fetch_p6_market import LOCAL, HOUR


def features(h, bid, ask, at):
    age = (at-h)/HOUR
    out = np.full(6, np.nan)
    valid = np.isfinite(bid[:, 1]+ask[:, 1]) & (bid[:, 1] > 0) & (ask[:, 1] > 0)
    now = valid & (age >= 0) & (age < 24)
    if now.sum() < 12:
        return out
    days = (at-1)//(24*HOUR)-(h-1)//(24*HOUR)
    base = np.isin(days, [7, 14, 21, 28]) & valid
    def change(q, ref):
        return np.log(q[now, 1].mean()/q[ref, 1].mean())
    if base.sum() >= 48:
        out[:2] = change(bid, base), change(ask, base)
        with np.errstate(invalid="ignore", divide="ignore"):
            skew = (bid[:, 5]-ask[:, 5])/(bid[:, 5]+ask[:, 5])
        out[4] = np.nanmean(skew[now])-np.nanmean(skew[base])
    for j, lag in enumerate((24, 72), 2):
        prior = valid & (age >= lag) & (age < lag+24)
        if prior.sum() >= 12:
            out[j] = change(bid, prior)-change(ask, prior)
    recent = valid & (age >= 0) & (age < 96)
    if recent.sum() >= 48:
        depth = (bid[recent, 1]+ask[recent, 1])
        out[5] = np.log(depth[-1]/depth.min())
    return out


def rank(data, train, y):
    mu, sd = np.nanmean(data[train], 0), np.nanstd(data[train], 0)
    z = np.clip(np.nan_to_num((data-mu)/(sd+1e-12)), -5, 5)
    z -= z[train].mean(0)
    coef = np.linalg.solve(z[train].T@z[train]+100*np.eye(6), z[train].T@(y[train]-y[train].mean()))
    score = z@coef
    return score >= np.quantile(score[train], 2/3)


def main():
    OUT.mkdir(exist_ok=True)
    with np.load(prev.OUT/"tracks.npz") as data:
        z = dict(data)
    sale = z["sale"]
    mask = (~z["control"] & (sale[:, 1] < sale[:, 0]) & np.isfinite(sale[:, 0])
            & (z["desc"][:, t.RESET] >= 0))
    early = z["desc"][:, t.PEAK] > 0
    assert (mask & early & (z["watch"] >= 118338)).sum() == 313
    stamp = sale[:, 1]*x.STEP
    delta = z["net"][:, 0]-z["net"][:, 1]
    root = LOCAL.parent
    mapping = json.loads((root/"p6/perps.json").read_bytes())
    X = np.full((len(mask), 6), np.nan)
    hashes = {}
    for sid, sym in enumerate(t.sample()["symbols"]):
        ids = np.flatnonzero(mask & (z["sid"] == sid))
        name = mapping.get(sym, sym)+".npz"
        parts = []
        for f in (LOCAL/name, root/"p6_depth/book"/name):
            if f.exists() and len(ids):
                hashes[str(f.relative_to(root))] = x.a.digest(f)
                with np.load(f) as data:
                    parts.append(np.column_stack([data["t"], data["bid"], data["ask"]]))
        if not parts:
            continue
        table = np.vstack(parts)
        h, ix = np.unique(table[:, 0], return_index=True)
        for i in ids:
            k = ix[np.searchsorted(h, stamp[i]-30*24*HOUR):np.searchsorted(h, stamp[i], side="right")]
            X[i] = features(table[k, 0], table[k, 1:7], table[k, 7:], stamp[i])
    has = np.isfinite(X).any(1)
    cut = int(np.datetime64("2025-01-01","ms").astype(int)/x.STEP)
    train = mask & has & (z["desc"][:, t.RESET] < cut) & (sale[:, 0] < cut)
    selected = rank(X, train, early.astype(float))
    rows = []
    for period, lo, hi in (("train", 0, cut), ("2025", cut, 122724), ("2026", 122724, np.inf),
                           ("from2024", 118338, np.inf)):
        pool = mask & (z["watch"] >= lo) & (z["watch"] < hi)
        if period == "train":
            pool = train
        for group, use in (("all", pool), ("covered", pool & has), ("early", pool & early),
                           ("other", pool & ~early), ("selected", pool & has & selected),
                           ("rest", pool & has & ~selected)):
            rows.append(dict(period=period, group=group, n=use.sum(), pairs=len(set(z["sid"][use])),
                             early=(use & early).sum(), book=(use & has).sum(),
                             recovery=(use & (z["net"][:, 0] > 0)).sum(),
                             benefit=delta[use].mean() if use.any() else None))
    export("book", rows)
    (OUT/"coverage.json").write_text(json.dumps(hashes))
    np.savez(OUT/"depth.npz", features=X, train=train, selected=selected & has)


if __name__ == "__main__":
    main()
