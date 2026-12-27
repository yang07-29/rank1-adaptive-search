"""Paired, post-hoc FiQA analysis of first relevant ranks and nDCG@10 contributions."""
import argparse
import csv
from hashlib import sha256
import io
import json
import math
from pathlib import Path
from statistics import fmean

from evaluate import digest, paired_bootstrap, read_json
from replay_transfer import reconstruct, require

BEFORE, AFTER = "initial", "learned@20"
BANDS = ("1", "2-3", "4-10", "11-20", "miss")
GROUPS = ("gained", "lost", "retained", "other", "missed")


def band(rank):
    if rank is None:
        return 4
    require(type(rank) is int and 1 <= rank <= 20, "Invalid first relevant rank")
    return next(i for i, limit in enumerate((1, 3, 10, 20)) if rank <= limit)


def query_row(qid, orders, rel, scores):
    left, right = orders[BEFORE], orders[AFTER]
    require(len(left) == len(right) == len(set(left)) == 20 and set(left) == set(right),
            f"{qid}: candidate set changed")
    a, b = scores[BEFORE], scores[AFTER]
    old, new = a["first_rank"], b["first_rank"]
    require((old is None) == (new is None), f"{qid}: candidate coverage changed")
    for docs, rank in ((left, old), (right, new)):
        actual = next((i for i, d in enumerate(docs, 1) if rel.get(d, 0) > 0), None)
        require(actual == rank, f"{qid}: first relevant rank disagrees with judgments")
    if old is None:
        group = "missed"
    elif old == 1:
        group = "retained" if new == 1 else "lost"
    else:
        group = "gained" if new == 1 else "other"
    x, y = a["ndcg@10"], b["ndcg@10"]
    return dict(qid=qid, group=group, initial_rank=old, learned_rank=new,
                initial_top_doc=left[0], learned_top_doc=right[0],
                initial_first_relevant_doc=left[old - 1] if old else None,
                learned_first_relevant_doc=right[new - 1] if new else None,
                initial_ndcg=x, learned_ndcg=y, delta_ndcg=y-x)


def summarize(rows, reference):
    n = len(rows)
    require(len({r["qid"] for r in rows}) == n, "Duplicate query")
    rows = sorted(rows, key=lambda r: r["qid"])
    require(reference["n_queries"] == n == 648 and reference["reference"] == BEFORE
            and reference["top_k"] == 20, "Unexpected FiQA evaluation population")
    matrix = [[0 for _ in BANDS] for _ in BANDS]
    for r in rows:
        matrix[band(r["initial_rank"])][band(r["learned_rank"])] += 1
    groups = {}
    for name in GROUPS:
        values = [r["delta_ndcg"] for r in rows if r["group"] == name]
        groups[name] = dict(count=len(values), mean_delta=fmean(values) if values else None,
                            contribution=math.fsum(values)/n)
    require(sum(g["count"] for g in groups.values()) == n, "Unknown group")
    avg = {}
    for arm, field in ((BEFORE, "initial_ndcg"), (AFTER, "learned_ndcg")):
        saved = reference["systems"][arm]
        avg[arm] = fmean(r[field] for r in rows)
        require(math.isclose(avg[arm], saved["ndcg@10"], rel_tol=0, abs_tol=1e-12),
                f"{arm}: mean nDCG@10 mismatch")
        require(n - groups["missed"]["count"] == saved["candidate_hit_queries"],
                f"{arm}: coverage mismatch")
    delta = fmean(r["delta_ndcg"] for r in rows)
    for expected in (reference["comparisons"][AFTER]["delta_ndcg@10"], avg[AFTER]-avg[BEFORE],
                     math.fsum(group["contribution"] for group in groups.values())):
        require(math.isclose(delta, expected, rel_tol=0, abs_tol=1e-12), "nDCG@10 decomposition mismatch")

    # Bootstrap paired 0/1 hit differences over all queries, including the misses.
    diffs = [int(r["learned_rank"] == 1) - int(r["initial_rank"] == 1) for r in rows]
    interval = paired_bootstrap(diffs, 5000, 42)["ci95"]
    retained = matrix[0][0]
    same_doc = sum(r["initial_top_doc"] == r["learned_top_doc"] for r in rows if r["group"] == "retained")
    unchanged = math.fsum(groups[g]["contribution"] for g in ("retained", "other", "missed"))
    return {
        "scope": "Post-hoc FiQA2018 diagnostic, learned@20 minus initial on fixed candidates.",
        "n_queries": n, "rows": BEFORE, "columns": AFTER, "bands": BANDS, "matrix": matrix,
        "bootstrap": {"unit": "query", "order": "lexical qid", "seed": 42, "resamples": 5000,
                      "statistic": "mean paired top-1 hit difference, percentile interval"},
        "top1": {"before": sum(matrix[0])/n, "after": sum(row[0] for row in matrix)/n,
                 "delta": fmean(diffs), "ci95": interval, "gained": diffs.count(1),
                 "lost": diffs.count(-1), "retained": retained, "retained_same_doc": same_doc,
                 "retained_changed_doc": retained-same_doc, "unchanged_count": diffs.count(0),
                 "unchanged_contribution": unchanged},
        "ndcg@10": {"before": avg[BEFORE], "after": avg[AFTER], "delta": delta},
        "group_definition": "Top-1 hit status. Other = hits within 20 but neither first. Missed = no hit in 20.",
        "contribution_definition": "Sum of paired nDCG@10 changes in a group divided by all 648 queries.",
        "groups": groups,
    }


def audit(root):
    # This replay checks the model and candidate hashes, duplicate query/system
    # pairs and every per-query metric against the archived evaluation CSV.
    decoded = reconstruct(root, "fiqa")
    path = root / "06-fiqa-rrf-bf16/eval"
    # Keep the original decimal values after validation, even on platforms
    # whose log2 differs by one unit in the last place.
    with (path / "per_query.csv").open(encoding="utf8", newline="") as f:
        for record in csv.DictReader(f):
            if record["system"] in (BEFORE, AFTER):
                decoded[record["qid"]][2][record["system"]]["ndcg@10"] = float(record["ndcg@10"])
    rows = [query_row(q, *decoded[q]) for q in sorted(decoded)]
    result = summarize(rows, read_json(path / "summary.json"))
    result["input_sha256"] = {p.relative_to(root).as_posix(): digest(p) for p in (
        path / "per_query.csv", path / "summary.json", root / "10-fiqa-transfer/positive_ranks.json",
        root / "11-pairwise/manifest.json")}
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    table = stream.getvalue().encode("utf8")
    result["per_query_sha256"] = sha256(table).hexdigest()
    body = json.dumps(result, indent=2, allow_nan=False)+"\n"
    return {"per_query.csv": table, "summary.json": body.encode("utf8")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--check", action="store_true", help="Verify the archive without writing files")
    args = parser.parse_args()
    folder = args.out or args.reports / "19-first-hits"
    files = audit(args.reports)
    if not args.check:
        folder.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        path = folder / name
        if args.check:
            require(path.read_bytes() == data, f"Archive mismatch: {path}")
        else:
            path.write_bytes(data)
    print(f"{'Verified' if args.check else 'Wrote'} {folder} (648 paired queries)")


if __name__ == "__main__":
    main()
