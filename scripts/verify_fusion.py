"""Replay both fixed-ten score sources and verify all orders, paired intervals and audits."""
import argparse
import math
import tempfile
from pathlib import Path

from audit_fusion import audit
from evaluate import digest, read_json
from partial_rank import check
from run_fusion import BASE, POLICIES, checked_rows, evaluate, predict


def equivalent(left, right, path="root"):
    """Only floating-point results may vary at their last few digits across platforms."""
    if isinstance(left, dict):
        check(isinstance(right, dict) and left.keys() == right.keys(), f"Different fields at {path}")
        for k, v in left.items():
            equivalent(v, right[k], path+"/"+str(k))
    elif isinstance(left, list):
        check(isinstance(right, list) and len(left) == len(right), f"Different lengths at {path}")
        for i, (a, b) in enumerate(zip(left, right, strict=True)):
            equivalent(a, b, f"{path}/{i}")
    elif type(left) is float:
        check(type(right) is float and math.isclose(left, right, abs_tol=1e-12, rel_tol=0),
              f"Different value at {path}")
    else:
        check(type(left) == type(right) and left == right, f"Different value at {path}")


def verify(root):
    folder = root/"23-fusion"
    model = folder/"model.json"
    for name in ("fresh", "archive"):
        location = folder/name
        original = read_json(location/"metrics.json")
        old, archive = checked_rows(root, location, original["predictions_sha256"])
        check(digest(location/"per_query.csv") == original["per_query_sha256"], "Per-query file changed")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            scores = root/"21-ten-forward/scores.json" if name == "fresh" else None
            predict(root, out, model, scores)
            sha = digest(out/"predictions.jsonl")
            new, replay = checked_rows(root, out, sha)
            for k in ("scores_sha256", "plan_sha256", "model_sha256", "source", "queries", "pairs_per_policy"):
                equivalent(old[k], new[k], k)
            equivalent(archive, replay, "prediction")
            current = evaluate(root, out, sha)
            # The prediction digest also covers decimal weights, which can differ by < 1e-12.
            # Compare actual weights above. Retain all ranks, CSV checksums and paired tests.
            for record in (current, original):
                del record["predictions_sha256"]
            equivalent(original, current, "metrics")
            print(f"{name}: {len(replay)} queries, {len(POLICIES)} matched ten-call policies + 2 controls OK")
    equivalent(read_json(folder/"audit.json"), audit(root), "post-hoc")
    print("Matched ablations and drift checks OK")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reports", type=Path, default=BASE/"reports")
    verify(p.parse_args().reports)
