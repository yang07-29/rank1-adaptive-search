"""Evaluate frozen partial-Qwen rankings. No fitting, selection or model calls.

Each JSONL row declares qid, system, order (all 20 candidates), and called
(the subset scored by Qwen). Counts audit the declaration, not GPU execution.
Use --compare X:Y for paired X minus Y differences; repeat for more contrasts.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import fmean, stdev

from evaluate import digest, metrics, paired_bootstrap, read_json, unique_object

DEPTH, N_QUERIES = 20, 648
SEED, RESAMPLES = 42, 5000
HALF = ("ridge_half", "disagreement_half")
MEASURES = ("ndcg@10", "mrr@10", "recall@10", "top1_agreement", "top10_overlap")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def allowed_counts(system):
    if system == "full":
        return (DEPTH,)
    if system in HALF:
        return (0, DEPTH)
    match = re.fullmatch(r"[a-zA-Z0-9][\w.+-]*_k(0|5|10|15|20)", system)
    require(match, f"Unknown system or budget: {system!r}")
    return (int(match[1]),)


def load_predictions(path, positions, expected_sha256=None):
    # Hash exactly the bytes being parsed, including line endings.
    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None:
        require(sha == expected_sha256.lower(), "Prediction SHA-256 mismatch")
    systems = {}
    for i, line in enumerate(raw.decode("utf-8-sig").splitlines(), 1):
        row = json.loads(line, object_pairs_hook=unique_object)
        require(isinstance(row, dict) and row.keys() == {"qid", "system", "order", "called"},
                f"Invalid prediction fields on line {i}")
        q, name = row["qid"], row["system"]
        require(isinstance(q, str) and q.strip() and q in positions
                and isinstance(name, str) and name.strip(), f"Invalid query or system on line {i}")
        rows = systems.setdefault(name, {})
        require(q not in rows, f"Duplicate prediction: {name}/{q}")
        for key in ("order", "called"):
            ids = row[key]
            require(isinstance(ids, list) and all(isinstance(d, str) and d in positions[q] for d in ids)
                    and len(set(ids)) == len(ids), f"Invalid {key}: {name}/{q}")
        require(len(row["order"]) == len(positions[q]) == DEPTH, f"Incomplete ranking: {name}/{q}")
        n = len(row["called"])
        require(n in allowed_counts(name), f"Invalid call budget: {name}/{q}")
        rows[q] = (row["order"], n)
    require("full" in systems, "Missing full reference")
    for name, rows in systems.items():
        require(rows.keys() == positions.keys(), f"Incomplete query coverage: {name}")
        if name in HALF:
            require(sum(n for _, n in rows.values()) == len(positions)*DEPTH//2,
                    f"Invalid total budget: {name}")
    return systems, sha


def judgments(positions, offsets):
    """Offsets are 1-based in the hybrid order, never in a predicted order."""
    require(offsets.keys() == positions.keys(), "Judgment coverage mismatch")
    rels = {}
    for q, docs in positions.items():
        prior = list(docs)
        ranks, count = offsets[q]["ranks"], offsets[q]["positives"]
        require(type(count) is int and count > 0 and isinstance(ranks, list)
                and all(type(i) is int and 1 <= i <= len(prior) for i in ranks)
                and ranks == sorted(set(ranks)) and len(ranks) <= count, f"Invalid judgments: {q}")
        rels[q] = {prior[i-1]: 1 for i in ranks}
        # Non-string keys cannot collide with document IDs. Keep all corpus
        # positives in the denominators of Recall and ideal DCG.
        rels[q].update({("outside", i): 1 for i in range(count-len(ranks))})
    return rels


def score(systems, rels):
    summaries, detail = {}, {}
    for name, rows in sorted(systems.items()):
        current = {}
        for q in sorted(rels):
            order, n = rows[q]
            full = systems["full"][q][0]
            m = metrics(order, rels[q])
            current[q] = dict(qid=q, system=name, qwen_pairs=n, first_doc=order[0],
                              first_rank=m["first_rank"], top1_agreement=int(order[0] == full[0]),
                              top10_overlap=len(set(order[:10]).intersection(full[:10])) / 10,
                              **{k: m[k] for k in MEASURES[:3]})
        detail[name] = current
        summaries[name] = {k: fmean(r[k] for r in current.values()) for k in MEASURES}
        summaries[name].update(qwen_pairs=sum(n for _, n in rows.values()),
                               qwen_queries=sum(n > 0 for _, n in rows.values()))
    return summaries, detail


def compare(detail, pair):
    left, right = pair.split(":")
    cases = []
    for q in sorted(detail[left]):
        a, b = detail[left][q], detail[right][q]
        d = a["ndcg@10"] - b["ndcg@10"]
        a["delta:" + pair] = d
        cases.append(dict(qid=q, delta=d, left=a["ndcg@10"], right=b["ndcg@10"],
                          left_rank=a["first_rank"], right_rank=b["first_rank"]))
    values = [c["delta"] for c in cases]
    result = paired_bootstrap(values, RESAMPLES, SEED)
    result["standard_error"] = stdev(values) / math.sqrt(len(values))
    for label, sign in (("worst", -1), ("best", 1)):
        chosen = [r for r in cases if sign*r["delta"] > 1e-12]
        result[label] = sorted(chosen, key=lambda r: -sign*r["delta"])[:5]
    return result


def verify_controls(root, systems, summaries, archive):
    """Match entire reference permutations and admission decisions, including ties."""
    pair, gate = root / "11-pairwise", root / "13-query-gate"
    hashes = read_json(pair / "manifest.json")["fiqa"]
    require(digest(gate / "frozen.json") == archive["frozen_sha256"], "Changed gate snapshot")
    frozen = read_json(gate / "frozen.json")
    require(digest(gate / "priority.json") == frozen["priority_sha256"]
            and frozen["columns"] == ["ridge", "disagreement"], "Changed gate priority")
    priority = read_json(gate / "priority.json")
    require(priority.keys() == systems["full"].keys(), "Gate coverage mismatch")
    orders = {}
    for key, filename in (("rank_scores", "margins.json"), ("retrieval_only", "retrieval_only.json")):
        path = pair / "fiqa" / filename
        require(digest(path) == hashes[key], f"Changed {filename}")
        orders[key] = {q: sorted(s, key=lambda d: (s[d], d), reverse=True)
                       for q, s in read_json(path).items()}
    for q, (order, _) in systems["full"].items():
        require(order == orders["rank_scores"][q], f"full differs from learned@20: {q}")
    budgets = {r["percent"]: r["ndcg@10"] for r in archive["budgets"]}
    for i, name in enumerate(HALF):
        if name not in systems:
            continue
        selected = set(sorted(priority, key=lambda q: (-priority[q][i], q))[:len(priority)//2])
        for q, (order, n) in systems[name].items():
            branch = "rank_scores" if q in selected else "retrieval_only"
            require(bool(n) == (q in selected) and order == orders[branch][q], f"Gate mismatch: {name}/{q}")
        require(abs(summaries[name]["ndcg@10"] - budgets[50][frozen["columns"][i]]) < 1e-12,
                f"Archived nDCG mismatch: {name}")
    require(abs(summaries["full"]["ndcg@10"] - budgets[100]["ridge"]) < 1e-12,
            "Archived nDCG mismatch: full")


def evaluate(root, predictions, out, comparisons=(), expected_sha256=None):
    pair = root / "11-pairwise"
    pos = pair / "fiqa/positions.json"
    positions = read_json(pos)
    require(len(positions) == N_QUERIES and digest(pos) == read_json(pair / "manifest.json")["fiqa"]["positions"],
            "Wrong candidate snapshot or query count")
    systems, sha = load_predictions(predictions, positions, expected_sha256)
    for spec in comparisons:
        require(spec.count(":") == 1 and all(s in systems for s in spec.split(":")),
                f"Unknown comparison: {spec}")
    require(len(set(comparisons)) == len(comparisons), "Duplicate comparison")
    # No access to outcome files until the prediction snapshot has passed all input checks.
    labels = root / "10-fiqa-transfer/positive_ranks.json"
    archive = read_json(root / "13-query-gate/evaluation.json")
    require(digest(labels) == archive["target_labels_sha256"], "Changed judgments")
    summary, detail = score(systems, judgments(positions, read_json(labels)))
    verify_controls(root, systems, summary, archive)
    report = dict(predictions_sha256=sha, positions_sha256=digest(pos), judgments_sha256=digest(labels),
                  n_queries=len(positions), seed=SEED, resamples=RESAMPLES, systems=summary,
                  comparisons={s: compare(detail, s) for s in comparisons})
    out.mkdir(parents=True, exist_ok=True)
    fields = ["qid", "system", "qwen_pairs", "first_doc", "first_rank", *MEASURES]
    with (out / "per_query.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields + ["delta:" + s for s in comparisons], lineterminator="\n")
        writer.writeheader()
        for rows in detail.values():
            writer.writerows(rows.values())
    (out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf8", newline="\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--expected-sha256")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--compare", action="append", default=[], metavar="X:Y")
    args = parser.parse_args()
    try:
        report = evaluate(args.reports, args.predictions, args.out, args.compare, args.expected_sha256)
    except (ValueError, OSError, KeyError) as err:
        parser.error(str(err))
    print(json.dumps(report["systems"], indent=2))
