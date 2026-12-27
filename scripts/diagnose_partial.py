"""Post-evaluation analysis. Never used as input to student training or admission."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
from statistics import fmean

from evaluate import digest, paired_bootstrap, read_json


def audit(path):
    frozen, report = read_json(path/"frozen.json"), read_json(path/"metrics.json")
    if digest(path/"predictions.jsonl") != frozen["predictions_sha256"] or (
            frozen["predictions_sha256"] != report["predictions_sha256"]):
        raise ValueError("Wrong ranking snapshot")
    key = "distill_k10:disagreement_half"
    rows = {}
    with (path/"per_query.csv").open(encoding="utf8", newline="") as f:
        for row in csv.DictReader(f):
            q = row["qid"]
            record = rows.setdefault(q, {})
            if row["system"] in record:
                raise ValueError("Duplicate result")
            record[row["system"]] = row
    if len(rows) != 648 or any(rec.keys() != report["systems"].keys() for rec in rows.values()):
        raise ValueError("Incomplete result")
    def diff(q, left="distill_k10", right="disagreement_half"):
        return float(rows[q][left]["ndcg@10"]) - float(rows[q][right]["ndcg@10"])
    deltas = [diff(q) for q in rows]
    ref = report["comparisons"][key]
    if not math.isclose(fmean(deltas), ref["delta_ndcg@10"], abs_tol=1e-14):
        raise ValueError("Different comparison")
    gains = [d for d in deltas if d > 1e-12]
    losses = [d for d in deltas if d < -1e-12]
    def group(ids):
        x = [diff(q) for q in ids]
        return dict(count=len(x), mean_delta=fmean(x), wins=sum(t>1e-12 for t in x),
                    losses=sum(t < -1e-12 for t in x))
    cuts = {n: group([q for q in rows if int(rows[q]["disagreement_half"]["qwen_pairs"]) == n])
            for n in (0, 20)}
    promotions = Counter()
    for line in (path/"predictions.jsonl").read_text("utf8").splitlines():
        row = json.loads(line)
        if row["system"] != "distill_k10":
            continue
        k = len(set(row["order"][:10]) - set(row["called"]))
        promotions[k] += 1
    energy = dict(mean_gain=fmean(gains), mean_loss=fmean(losses),
                  total_gain=math.fsum(gains), total_loss=math.fsum(losses))
    # Exploratory equal-cost comparisons. These do not change the locked primary test.
    gate = path.parent/"13-query-gate"
    with (gate/"decisions.csv").open(encoding="utf8", newline="") as f:
        old = {r["qid"]: r for r in csv.DictReader(f)}
    quarter = {}
    for name in ("ridge", "disagreement"):
        delta = []
        for q in rows:
            arm = "full" if int(old[q][name+"_rank"]) <= 162 else "retrieve_k0"
            delta.append(diff(q, "distill_k5", arm))
        quarter[name] = paired_bootstrap(delta, 5000, 42)
    return dict(comparison=key, magnitudes=energy, by_comparator_calls=cuts,
                unseen_docs_entering_top10=dict(sorted(promotions.items())),
                exploratory_k5_minus_quarter=quarter)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--path", type=Path, default=Path("reports/17-partial"))
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    result = json.dumps(audit(a.path), indent=2, allow_nan=False)+"\n"
    if a.out:
        a.out.write_text(result, encoding="utf8", newline="\n")
    print(result)
