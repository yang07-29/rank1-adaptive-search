"""Audit the fate of candidates missing a Qwen score on FiQA2018.

Post-hoc only. Compare distill_k10 with cascade_k10, whose top ten is exactly
the same ten observed documents. "Relevant" always means positively judged.
A document without a positive judgment may simply be unjudged. Counts of
documents are query-document pairs, not unique document IDs across queries.
"""
import argparse
from collections import Counter
import csv
import io
import json
from math import comb
from pathlib import Path
from statistics import fmean

from eval_partial import DEPTH, N_QUERIES, judgments, require
from evaluate import digest, metrics, read_json, unique_object

ROOT = Path(__file__).resolve().parents[1]
BEFORE, AFTER = "cascade_k10", "distill_k10"
K = 10
HIT_CHANGE = {(False, False): "neither", (False, True): "gained",
              (True, False): "lost", (True, True): "both"}


def load_orders(path, plan, positions):
    """Check full rankings and admission lists before opening judgments."""
    require(plan.keys() == positions.keys(), "Query coverage mismatch in plan")
    rows = {BEFORE: {}, AFTER: {}}
    with path.open(encoding="utf-8-sig") as f:
        for line in f:
            item = json.loads(line, object_pairs_hook=unique_object)
            name = item["system"]
            if name not in rows:
                continue
            q, order = item["qid"], item["order"]
            require(q in plan and q not in rows[name], f"Unknown or duplicate {name}/{q}")
            pool = list(positions[q])
            require(len(pool) == DEPTH and plan[q]["rrf"] == pool, f"Changed RRF order: {q}")
            head = plan[q]["head"]
            require(sorted(head) == sorted(pool) and item["called"] == head[:K],
                    f"Wrong Qwen calls: {name}/{q}")
            require(isinstance(order, list) and sorted(order) == sorted(pool),
                    f"Bad permutation: {name}/{q}")
            if name == BEFORE:
                require(set(order[:K]) == set(head[:K]), f"Invalid cascade top ten: {q}")
            rows[name][q] = order
    for name, current in rows.items():
        require(current.keys() == plan.keys(), f"Incomplete coverage: {name}")
    return rows


def summarize(before, after, labels):
    require(before.keys() == after.keys() == labels.keys() and before, "Unmatched queries")
    ranks = [dict(rank=i, unread=0, unread_relevant=0, read=0, read_relevant=0)
             for i in range(1, DEPTH+1)]
    cases = {"gained": [], "lost": []}
    counts = Counter()
    detail = []
    for q in sorted(before):
        # load_orders checked that this set is the exact list scored by both arms.
        observed = set(before[q][:K])
        order, rel = after[q], labels[q]
        for bucket, d in zip(ranks, order, strict=True):
            state = "read" if d in observed else "unread"
            bucket[state] += 1
            bucket[state+"_relevant"] += int(d in rel)
        incoming = [d for d in order[:K] if d not in observed]
        outgoing = [d for d in before[q][:K] if d not in order[:K]]
        require(len(incoming) == len(outgoing), f"Unbalanced exchange: {q}")
        added = [d for d in incoming if d in rel]
        removed = [d for d in outgoing if d in rel]
        old_hit = any(d in rel for d in observed)
        new_hit = any(d in rel for d in order[:K])
        group = HIT_CHANGE[old_hit, new_hit]
        counts[group] += 1
        if group in cases:
            cases[group].append(dict(qid=q, incoming_relevant=added, outgoing_relevant=removed))
        counts.update(queries_with_unread=int(bool(incoming)), unread=len(incoming),
                      unread_relevant=len(added), displaced=len(outgoing),
                      displaced_relevant=len(removed), hit_before=int(old_hit), hit_after=int(new_hit))
        detail.append(dict(qid=q, hit_change=group, incoming=" ".join(incoming),
                           incoming_relevant=" ".join(added), outgoing=" ".join(outgoing),
                           outgoing_relevant=" ".join(removed)))
    n = len(detail)
    for key in ("gained", "lost", "both", "neither"):
        counts.setdefault(key, 0)
    require(sum(r["unread"] for r in ranks) == n*(DEPTH-K)
            and sum(r["read"] for r in ranks) == n*K, "Invalid observation totals")
    require(sum(r["unread"] for r in ranks[:K]) == counts["unread"]
            and sum(r["unread_relevant"] for r in ranks[:K]) == counts["unread_relevant"]
            and sum(r["read_relevant"] for r in ranks[K:]) == counts["displaced_relevant"],
            "Inconsistent rank and exchange counts")
    # Two-sided exact McNemar test conditional on discordant query outcomes.
    # Counts of documents are not independent trials.
    wins, losses = counts["gained"], counts["lost"]
    discordant = wins + losses
    tail = sum(comb(discordant, i) for i in range(min(wins, losses)+1))
    paired = dict(unit="query", statistic="hit@10", test="exact McNemar, two-sided",
                  discordant=discordant, delta=(wins-losses)/n,
                  p_value=min(1.0, 2*tail / (2**discordant)), post_hoc=True)
    result = dict(queries=n, before=BEFORE, after=AFTER, k=K, by_rank=ranks,
                  top10=dict(counts), paired=paired, cases=cases)
    return result, detail


def audit(root):
    base = root/"17-partial"
    lock, report = read_json(base/"frozen.json"), read_json(base/"metrics.json")
    paths = {"predictions": base/"predictions.jsonl", "plan": base/"plan.json",
             "positions": root/"11-pairwise/fiqa/positions.json",
             "judgments": root/"10-fiqa-transfer/positive_ranks.json"}
    hashes = {key+"_sha256": digest(path) for key, path in paths.items()}
    for key, value in hashes.items():
        require(value == (lock if key == "plan_sha256" else report)[key], f"Mismatch: {key}")
    require(lock["predictions_sha256"] == hashes["predictions_sha256"], "Changed predictions")
    positions = read_json(paths["positions"])
    require(len(positions) == lock["queries"] == report["n_queries"] == N_QUERIES,
            "Unexpected query count")
    orders = load_orders(paths["predictions"], read_json(paths["plan"]), positions)
    rels = judgments(positions, read_json(paths["judgments"]))
    for name, rows in orders.items():
        baseline = report["systems"][name]
        quality = fmean(metrics(order, rels[q])["ndcg@10"] for q, order in rows.items())
        require(abs(quality-baseline["ndcg@10"]) < 1e-12 and baseline["qwen_pairs"] == K*len(rows),
                f"Archived score or budget mismatch: {name}")
    result, detail = summarize(orders[BEFORE], orders[AFTER], rels)
    result["inputs"] = hashes
    return result, detail


def publish(out, result, detail, check=False):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(detail[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(detail)
    files = {"summary.json": json.dumps(result, indent=2, allow_nan=False)+"\n",
             "per_query.csv": buffer.getvalue()}
    for name, text in files.items():
        path = out/name
        if check:
            require(path.is_file() and path.read_bytes() == text.encode("utf8"),
                    f"Missing or stale {path}")
        else:
            out.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, default=ROOT/"reports")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--check", action="store_true", help="Compare the archive without writing files")
    args = parser.parse_args()
    summary, details = audit(args.reports)
    publish(args.out or args.reports/"20-unread", summary, details, args.check)
    print("Verified" if args.check else "Saved", summary["queries"], "queries", summary["top10"])
