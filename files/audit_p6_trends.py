"""No network or Telegram. Compare runtime P6 with the frozen research ledger."""
from pathlib import Path
from collections import Counter
import sys
import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import p6_trends as p
import audit_swing_progression as ref


def replay():
    expected = ref.read("P6_full")
    watches = {(row[2], row[0]): row[1] for rows in ref.life.candidates("full").values() for row in rows}
    signals = {(v[2], v[0]): v[4] if v[4] < v[5] else None for v in expected}
    seen, actual = {}, {}
    touched = set()
    src = ref.w.OUT/"bars.npz"
    assert ref.a.digest(src) == ref.s.read("inputs")["bars"]
    with np.load(src, allow_pickle=False) as data:
        for i, sym in enumerate(data.files):
            bars = data[sym]
            for segment in np.split(bars, np.flatnonzero(np.diff(bars[:, 0]) != p.STEP)+1):
                state = {}
                for event in p.advance(state, segment):
                    key = sym, event["t"]
                    if event["kind"] == "watch":
                        seen[key] = event["rank"]
                    elif event["kind"] == "start":
                        assert key not in actual
                        actual[key] = None
                    elif event["kind"] == "end":
                        assert (sym, event["entry"]) in actual
                        actual[sym, event["entry"]] = event["t"]
                if state.get("ready"):
                    touched.add(sym)
            if i % 150 == 0:
                print(i, len(touched), len(actual), flush=True)
    for what, a, b in (("watch", seen, watches), ("trend", actual, signals)):
        mismatch = list(set(a.items()) ^ set(b.items()))
        print(what, len(a), len(b), "mismatches", len(mismatch), ascii(mismatch[:4]))
    assert len(touched) == 659 and seen == watches and actual == signals
    print("PASS", len(touched), ref.w.score(expected), Counter(v[6] for v in expected))


if __name__ == "__main__":
    replay()
