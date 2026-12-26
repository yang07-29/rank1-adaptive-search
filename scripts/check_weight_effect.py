"""Post-hoc control: hold all five feature columns fixed, vary only their weights."""
import argparse
import json
import math
from pathlib import Path
from statistics import fmean

from evaluate import digest, metrics, paired_bootstrap
from explain_ranking import ledger
from pairwise_rank import NAMES
from replay_transfer import require


def compare(data):
    results, features, _, _ = data
    fixed, learned, equal_rrf = [], [], []
    for qid in sorted(results):
        orders, rel, row = results[qid]
        vectors = features[qid]
        # Summing vs averaging produces the same ranking. Match predict()'s tie break.
        order = sorted(vectors, key=lambda d: (math.fsum(vectors[d]), d), reverse=True)
        require(set(order) == set(orders["learned@20"]), "Mismatched candidate sets")
        fixed.append(metrics(order, rel)["ndcg@10"])
        learned.append(row["learned@20"]["ndcg@10"])
        equal_rrf.append(row["blend@20"]["ndcg@10"])
    delta = [a-b for a, b in zip(learned, fixed, strict=True)]
    return {"scope": "Post-hoc diagnostic on previously evaluated FiQA2018 queries",
            "n_queries": len(fixed), "features": list(NAMES), "fixed_weights": [1.0]*len(NAMES),
            "two_rank_rrf": fmean(equal_rrf), "five_equal": fmean(fixed), "five_fitted": fmean(learned),
            "seed": 42, "resamples": 5000, "order": "query ID, ascending lexical",
            "fitted_minus_equal": paired_bootstrap(delta, 5000, 42)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reports", type=Path, default=Path("reports"))
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    result = compare(ledger(args.reports))
    result["manifest_sha256"] = digest(args.reports / "11-pairwise/manifest.json")
    body = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(body, encoding="utf8", newline="\n")
    else:
        print(body, end="")
