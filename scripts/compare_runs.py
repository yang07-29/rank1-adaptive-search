"""Compare two evaluate.py runs on exactly the same qrels and set of queries."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from evaluate import digest, paired_bootstrap

METRICS = ("ndcg@10", "mrr@10", "recall@10", "candidate_recall", "oracle_ndcg@10")


def load(path, system):
    report = json.loads((path / "summary.json").read_text(encoding="utf-8"))
    if system not in report["systems"]:
        raise ValueError(f"No {system!r} in {path}")
    rows = {}
    with (path / "per_query.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["system"] != system:
                continue
            if row["qid"] in rows:
                raise ValueError("Duplicate query")
            rows[row["qid"]] = row
    if len(rows) != report["n_queries"]:
        raise ValueError("Query count does not match summary")
    for m in METRICS:
        mean = sum(float(x[m]) for x in rows.values()) / len(rows)
        if abs(mean - report["systems"][system][m]) > 1e-9:
            raise ValueError(f"Inconsistent {m}")
    return rows, report


def compare(a, b, name_a, name_b, n=5000, seed=42):
    ref, meta_a = load(a, name_a)
    test, meta_b = load(b, name_b)
    if set(ref) != set(test) or meta_a["sha256"]["qrels"] != meta_b["sha256"]["qrels"]:
        raise ValueError("Different queries or qrels. Do not compare.")
    changes = []
    for q in sorted(ref):
        item = {"qid": q}
        for m in METRICS:
            item[m] = float(test[q][m]) - float(ref[q][m])
        item["rank_before"] = ref[q]["first_rank"]
        item["rank_after"] = test[q]["first_rank"]
        changes.append(item)
    report = {"reference": name_a, "experiment": name_b,
              "reference_report": digest(a / "summary.json"), "experiment_report": digest(b / "summary.json"),
              "n_queries": len(ref), "resamples": n, "seed": seed,
              "sign": "experiment minus reference", "metrics": {}}
    for m in METRICS:
        ci = paired_bootstrap([x[m] for x in changes], n, seed)
        ci["delta"] = ci.pop("delta_ndcg@10")
        ci["before"] = meta_a["systems"][name_a][m]
        ci["after"] = meta_b["systems"][name_b][m]
        report["metrics"][m] = ci
    return report, sorted(changes, key=lambda r: (r["ndcg@10"], r["qid"]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("reference", "experiment", "out-dir"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--reference-name", default="initial")
    p.add_argument("--experiment-name", default="initial")
    args = p.parse_args()
    comparison, changes = compare(args.reference, args.experiment, args.reference_name, args.experiment_name)
    args.out_dir.mkdir(exist_ok=True, parents=True)
    (args.out_dir / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n", encoding="utf-8")
    with (args.out_dir / "changes.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=changes[0].keys())
        writer.writeheader()
        writer.writerows(changes)
    print(json.dumps(comparison["metrics"]["ndcg@10"], indent=2))


if __name__ == "__main__":
    main()
