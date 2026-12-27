"""Independent, standard-library audit of the CQADupStack primary comparison.

No ranking/evaluation package imports, no model loading or network access.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean

BASE = Path(__file__).resolve().parents[1]
FOLDER = BASE / "reports" / "24-cqa"
PUBLISHED = "24d2c6aeda10f8ec0cfd5fcdfee8024f0c5acca4e96796680aecc30377114e78"
EPS = 1e-12


def need(ok, key):
    if not ok:
        raise ValueError(f"Inconsistent archive: {key}")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def ndcg(order, relevant):
    """Binary labels. Use *all* positives in the denominator, including absent documents."""
    need(bool(relevant) and len(set(order)) == len(order), "empty qrels or duplicate candidates")
    discounts = [1 / math.log2(i + 2) for i in range(10)]
    gain = math.fsum(d for doc, d in zip(order, discounts) if doc in relevant)
    ideal = math.fsum(discounts[:len(relevant)])
    return gain / ideal


def near(a, b, key):
    need(math.isclose(a, b, abs_tol=EPS, rel_tol=0), key)


def audit(folder=FOLDER, case=None):
    snap = read(folder / "frozen.json")
    report = read(folder / "metrics.json")
    routing = read(folder / "routing.json")
    need(sha(folder / "predictions.json") == snap["predictions_sha256"] ==
         report["predictions_sha256"] == PUBLISHED, "unpublished predictions")
    need(sha(folder / "judgments.json") == report["judgments_sha256"] and
         sha(folder / "metrics.json") == routing["primary_sha256"], "changed scores or judgments")
    for k, v in snap["inputs"].items():
        need(sha(folder / k) == v, k)
    orders = read(folder / "predictions.json")
    positives = read(folder / "judgments.json")["positives"]
    grids = read(folder / "assignment.json")
    groups = read(folder / "selection.json")["groups"]
    selected = {f"{g}/{q}" for g, meta in groups.items() for q in meta["selected"]}
    with (folder / "paired.csv").open(encoding="utf8", newline="") as stream:
        data = list(csv.DictReader(stream))
    rows = {r["forum"] + "/" + r["qid"]: r for r in data}
    need(len(groups) == 12 and all(len(x["selected"]) == 54 for x in groups.values())
         and set(rows) == selected == set(orders) == set(positives) and len(rows) == len(data) == 648,
         "sample coverage")
    need(set(report["forums"]) == set(groups) == set(grids), "forum coverage")
    scores = {}
    for q in sorted(rows):
        rec = orders[q]
        a, b = (rec["order"][p] for p in ("static", "context"))
        pool = set(a)
        truth = positives[q]
        need(len(a) == len(b) == len(pool) == 20 and pool == set(b)
             and len(rec["called"]) == len(set(rec["called"])) == 10
             and rec["called"] == rec["order"]["retrieval_only"][:10] and set(rec["called"]) <= pool,
             f"{q} pool or budget")
        need(all(v == 1 for v in truth.values()), f"{q} nonbinary")
        s, t = ndcg(a, truth), ndcg(b, truth)
        for k, value in [("static", s), ("context", t), ("delta", t-s)]:
            near(float(rows[q][k]), value, f"{q} {k}")
        scores[q] = (s, t, t-s)
        if q == case:
            print(q, "positives", sorted(truth), "read", rec["called"])
            for p, seq, value in (("static", a, s), ("context", b, t)):
                print(p, f"{value:.8f}", "ranks", [i for i, doc in enumerate(seq, 1) if doc in truth],
                      "weights", [round(v, 6) for v in rec["weights"][p]], "top10", seq[:10])
    need(case is None or case in rows, f"unknown case {case}")
    primary = report["primary"]
    means, shuffled = [], []
    for g in sorted(groups):
        matrix, qs = grids[g]["matrix"], grids[g]["ids"]
        need(len(matrix) == len(qs) == 54 and qs == sorted(k for k in rows if k.startswith(g + "/")),
             f"{g} matrix")
        for i, q in enumerate(qs):
            need(len(matrix[i]) == 54 and all(0 <= x <= 1 for x in matrix[i]), f"{g} values")
            near(matrix[i][i], scores[q][1], q)
        shuffled.append(fmean(x for row in matrix for x in row))
        means.append(fmean(scores[q][2] for q in qs))
        row = report["forums"][g]
        near(means[-1], row["delta"], g)
        for j, key in enumerate(["static", "context"]):
            near(fmean(scores[q][j] for q in qs), row["scores"][key]["ndcg@10"], key)
        for k, fn in (("wins", lambda d: d > EPS), ("ties", lambda d: abs(d) <= EPS),
                      ("losses", lambda d: d < -EPS)):
            need(sum(fn(scores[q][2]) for q in qs) == row[k], f"{g} {k}")
    for k in ("wins", "ties", "losses"):
        need(sum(v[k] for v in report["forums"].values()) == report["overall"][k], k)
    for j, key in enumerate(["static", "context"]):
        near(fmean(row[j] for row in scores.values()), report["scores"][key]["ndcg@10"], key)
    near(fmean(means), primary["delta"], "overall contrast")
    expected = fmean(shuffled)
    for key, value in (("uniform_reassignment", expected), ("assignment", fmean(r[1] for r in scores.values()) - expected),
                       ("weight_set", expected - fmean(r[0] for r in scores.values()))):
        near(routing["overall"][key], value, key)
    pos = sum(x > 0 for x in means)
    omit = [fmean(means[:i] + means[i+1:]) for i in range(12)]
    for g, value in zip(sorted(groups), omit, strict=True):
        near(primary["leave_one_out"][g], value, g)
    # Confidence interval simulation is checked separately by cqa_evaluate.py verify.
    low, high = primary["stratified_ci"]
    need(0 < high-low and pos == primary["positive"] and primary["stable"] ==
         (low > 0 and pos >= 8 and min(omit) > 0), "verdict")
    need(snap["calls"] == 6480 and routing["cells"] == 34992, "evidence counts")
    return report, routing


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=FOLDER)
    parser.add_argument("--case", help="forum/qid, e.g. mathematica/15734")
    args = parser.parse_args()
    result, routing = audit(args.folder, args.case)
    p = result["primary"]
    print("Verified 648 pairs of rankings, 12 groups, 34992 matrix entries (shape, range and aggregates).")
    print(f"Delta {p['delta']:+.8f}  positive {p['positive']}/12  stable {p['stable']}")
    print(f"Assigned minus shuffled mean {routing['overall']['assignment']:+.8f}")
