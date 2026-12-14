"""Read-only source inventory for EXP-04.0; output is isolated to the demo runtime."""
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

APP = Path(__file__).resolve().parents[2]
ROOT = APP.parents[1]
OUT = APP/".runtime/exp04"


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def merge(events):
    rows = {}
    for track, source, item in events:
        if not all(item.get(key) for key in ("ts", "rule", "stage")):
            raise ValueError(source)
        key = track, json.dumps(item, sort_keys=True, ensure_ascii=False)
        entry = rows.setdefault(key, dict(item, track=track, sources=[]))
        entry["sources"].append(source)
    return sorted(rows.values(), key=lambda r: (r["track"], r["ts"], r["rule"]))


def flag(name):
    return "QUARANTINE" if ".invalid" in name or ".run1" in name else "INDEX_ONLY"


def checks(fc, train, test):
    try:
        result = dict(fc_robust=fc["robust"], g3a_gain=test["decision"]["gain_shown"],
                      train=train["paired_vs_fc"], test=test["paired_vs_fc"])
        for row in (result["train"], result["test"]):
            float(row["mean_pct"])
        if any(type(result[k]) is not bool for k in ("fc_robust", "g3a_gain")):
            raise ValueError("missing boolean verdict")
        return result
    except (KeyError, TypeError) as exc:
        raise ValueError("incomplete result") from exc


def studies():
    for key, folder in [("minute_direction", "minute_direction_benchmark_20261005_converged"),
                        ("seconds", "second_order_flow_catboost_20261005"),
                        ("execution", "order_flow_execution_spot_20261006_v2")]:
        yield key, "DIAGNOSTIC", ROOT/".runtime"/folder/"result.json"
    base = APP/".runtime"
    for key, folder in [
        ("FSA", "feature-ablation/FSA-1-BTCETH-20261029-v2"),
        ("RDE", "rl-direction-experiment/RDE-1-MAX519-20261029"),
        ("RFD", "receipt-flow-direction/RFD-1-20261118-v2"),
        ("FMR", "minute-portfolio-replay/FMR-1-20261118-v3"),
        ("PFD", "minute-portfolio-replay/PFD-AUDIT-20261118-v3")]:
        yield key, "RESEARCH_ONLY", base/folder/"report.json"
    for spec in ("exp01", "exp02", "exp03"):
        yield spec, "SPEC", ROOT/"docs/specs"/f"binance-demo-{spec}.md"
    for group in ("early", "early/extended", "early/holds", "early/fixed", "early/trail",
                  "early/seven", "early/risk", "early/boost", "early/robust",
                  "h04-results/portfolio-stats.csv", "continuation/contrasts.csv"):
        yield "EXP01/"+group, "HISTORICAL", base/"exp01-economic"/group/(
            "" if group.endswith(".csv") else "summary.csv")
    for code, folder in enumerate(("summary.csv", "controls/summary.csv", "costs/summary.csv",
                                   "timing/summary.csv", "stability/summary.csv",
                                   "inference/strict.csv", "diagnosis/annual.csv"), 1):
        yield f"EXP02.{code}", "HISTORICAL", base/"exp02"/folder
    for i, folder in enumerate(["selection/summary.csv"]*4 + ["management/summary.csv"]*6
                               + ["validation09/timing.csv", "validation09/costs.csv",
                                  "validation09/random.csv", "validation09/trim.csv"]
                               + ["sizing/summary.csv"]*3, 1):
        yield f"EXP02.H{i:02}", "CLOSED_E4_FAMILY", base/"exp02"/folder
    for i in range(1, 6):
        yield f"EXP03.S{i:02}", "CLOSED_E4_FAMILY", base/"exp03"/(
            f"s{i:02}.json" if i < 5 else "s05/report.json")


def table(name, fields, rows):
    with (OUT/name).open("w", encoding="utf-8-sig", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(fields.split())
        w.writerows(rows)


def build(c, w):
    OUT.mkdir(exist_ok=True)
    sources = {}
    def load(path):
        sources[str(path)] = fingerprint(path)
        return path.read_text(encoding="utf-8-sig")

    docs = Path("docs/audit/results")
    runtime = c/"trader/runtime"
    events = []
    for base in (c, w, runtime):
        for track in (["trader"] if base == runtime else ["trader", "signal_bot"]):
            path = base/"already_tried.jsonl" if base == runtime else base/docs/f"already_tried_{track}.jsonl"
            for n, line in enumerate(load(path).splitlines(), 1):
                events.append((track, f"{path}:{n}", json.loads(line)))
    ledger = merge(events)
    (OUT/"history.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False)+"\n" for x in ledger),
                                     encoding="utf8")
    entries = [["claude", x["track"], x["rule"], x["stage"], x["ts"], x.get("note", ""),
                " | ".join(x["sources"])] for x in ledger]
    gpt = list(studies())
    for key, kind, path in gpt:
        sources[str(path)] = fingerprint(path)
        entries.append(["gpt", "study", key, kind, "", "", str(path)])
    table("registry.csv", "project track id stage date note references", entries)
    groups = defaultdict(list)
    for directory in (c/docs, w/docs, runtime/"experiments"):
        files = sorted(directory.glob("*.json"))
        if not files:
            raise ValueError(directory)
        for path in files:
            digest = fingerprint(path)
            sources[str(path)] = digest
            groups[path.name, digest].append(str(path))
    ext = w/"trader/runtime/experiments/GPT_EXP02_REVIEW.json"
    json.loads(load(ext))
    groups[ext.name, sources[str(ext)]].append(str(ext))
    variants = Counter(k[0] for k in groups)
    table("evidence.csv", "name sha256 variants status locations",
          ([name, digest, variants[name], flag(name), " | ".join(paths)]
           for (name, digest), paths in sorted(groups.items())))
    trials = [json.loads(line) for line in load(runtime/"experiments/trials.jsonl").splitlines()]
    table("trials.csv", "line family name outcome",
          ([i, v.get("family"), v.get("name"), v.get("outcome")] for i, v in enumerate(trials, 1)))
    direct = checks(*(json.loads(load(w/docs/(name+".json"))) for name in
                      ("FC_BLOCKS", "G3A_TRAIN", "G3A_TEST")))
    for name in ("XSF_TRAIN", "IMOM_TRAIN", "FCSTK_TRAIN", "DIR_TRAIN", "DPOS_TRAIN", "OB_STEP1"):
        direct[name] = json.loads(load(runtime/"experiments"/(name+".json")))["verdict"]
    for name in ("2026-12-10-profitable-strategy-search", "2026-12-11-ta-long-timeframes"):
        load(w/"docs/reports"/(name+".md"))
    for name in ("fourth-review-1105", "funding-premium-g1g2-1105", "hype-short-family-1105",
                 "coinm-carry-g3a-1105", "fc-stk-staking-leg-1110"):
        load(w/"docs/specs/features"/(name+"-spec.md"))
    info = dict(events_read=len(events), unique_events=len(ledger), gpt_rows=len(gpt),
                rules={t: len({x["rule"] for x in ledger if x["track"] == t})
                       for t in ("trader", "signal_bot")},
                stages={t: Counter(x["stage"] for x in ledger if x["track"] == t)
                        for t in ("trader", "signal_bot")},
                json_versions=len(groups), conflicts=[k for k, n in variants.items() if n > 1],
                quarantined=sum(flag(k[0]) == "QUARANTINE" for k in groups),
                trial_rows=len(trials), checks=direct, sources=sources, promotion=False)
    (OUT/"manifest.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf8")
    print({k: v for k, v in info.items() if k not in ("stages", "checks", "sources")})


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]))
