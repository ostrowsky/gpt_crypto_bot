"""Retrospective minute observations, see p6-exit-pair.md."""
from pathlib import Path
import numpy as np
import pandas as pd


def events(z, deduplicate=True):
    ts, op, high, close, volume, buys = z.T
    median = pd.Series(volume).shift().rolling(60).median().to_numpy()
    peak = pd.Series(high).shift().rolling(60).max().to_numpy()
    minute = (volume >= 3*median) & (buys >= .80*volume) & (close > op) & (median > 0)
    pair = minute & np.r_[False, minute[:-1]]
    flag = (close > peak) & (np.convolve(pair, np.ones(5), "full")[:len(z)] > 0)
    ix = np.flatnonzero(flag)
    ix = ix[(ix >= 66) & (ix+121 < len(ts))]
    gaps = np.r_[0, np.cumsum(np.diff(ts) != 60000)]
    ix = ix[gaps[ix+121] == gaps[ix-66]]
    if deduplicate and len(ix):
        ix = ix[np.r_[True, np.diff(ix) > 120]]
    return ix


def main():
    folder = Path(__file__).resolve().parents[1]/".runtime/p6_exit_pair"
    files = sorted(folder.glob("BTCUSDT-1m-*.npy"))
    z = np.vstack([np.load(f, allow_pickle=False) for f in files])
    assert np.all(np.diff(z[:, 0]) > 0)
    ix = events(z)
    net = z[ix+121, 1]/z[ix+1, 1]*(1-.0015)/(1+.0015)-1
    top = np.array([z[i+1:i+121, 2].max()/z[i+1, 1]-1 for i in ix])
    stamp = z[ix, 0].astype("datetime64[ms]")
    pd.DataFrame(dict(minute=stamp, net=net, high=top)).to_csv(folder/"btc-events.csv", index=False)
    print(len(files), len(z), z[[0, -1], 0].astype("datetime64[ms]"))
    for cut in ("2017", "2024"):
        keep = stamp >= np.datetime64(cut)
        print(cut, keep.sum(), (net[keep] > 0).sum(), (top[keep] >= .03).sum(),
              (top[keep] >= .05).sum(), net[keep].mean() if keep.any() else None)


if __name__ == "__main__":
    main()
