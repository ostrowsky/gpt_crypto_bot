"""Rebuild progress or final report from atomic symbol checkpoints."""
import csv
import json
import sys
from pathlib import Path
import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_impulse_universe import ROOT, sample


def metrics(events):
    a = np.array(events, float).reshape(-1, 3)
    n = len(a)
    return dict(events=n, positive=int((a[:, 1] > 0).sum()), high3=int((a[:, 2] >= .03).sum()),
                high5=int((a[:, 2] >= .05).sum()), mean=float(a[:, 1].mean()) if n else None,
                median=float(np.median(a[:, 1])) if n else None)


def report():
    names = sample()["symbols"]
    rows, events = [], []
    for name in names:
        path = ROOT/(name+".json")
        if not path.exists():
            rows.append(dict(symbol=name, status="unknown"))
            continue
        state = json.loads(path.read_bytes())
        finished = state["cursor"] == len(state["dates"])
        status = "partial" if not finished else "missing" if state["missing"] else "done"
        rows.append(dict(symbol=name, status=status, bars=state["bars"], gaps=state["gaps"],
                         start=str(np.datetime64(state["start"], "ms")) if state.get("start") else "",
                         end=str(np.datetime64(state["end"], "ms")) if state.get("end") else "",
                         files=state["cursor"], missing=len(state["missing"]), **metrics(state["events"])))
        if finished:
            events.extend(state["events"])
    assert len(rows) == 659
    summary = dict(counts={k: sum(r["status"] == k for r in rows)
                           for k in ("unknown", "partial", "missing", "done")},
                   bars=sum(r.get("bars", 0) for r in rows if r["status"] in ("missing", "done")),
                   all=metrics(events), recent=metrics([r for r in events if r[0] >= 1704067200000]))
    with (ROOT/"pairs.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    (ROOT/"summary.json").write_text(json.dumps(summary, indent=2))
    print(summary)


if __name__ == "__main__":
    report()
