"""Separate fixed-call prediction from outcome evaluation. See docs/fusion-protocol.md."""
import argparse
import csv
import io
import json
import math
import sys
from pathlib import Path
from statistics import fmean

import numpy as np

from evaluate import digest, metrics, paired_bootstrap, read_json, unique_object
from fusion import BASIC, FITTED, rank_ten
from partial_rank import admission, check, inputs, ranked
from run_partial import resources, save

POLICIES = BASIC + FITTED
ALL = POLICIES + ("retrieval_only", "dense_only")
BASE = Path(__file__).resolve().parents[1]
CONTRASTS = [(n, "original") for n in POLICIES[1:]] + [
    ("feedback", "anchor"), ("dense", "anchor"), ("context", "static"),
    ("dense_only", "retrieval_only"), ("dense", "dense_only")]


def plan_for(root):
    p = root/"17-partial/plan.json"
    check(digest(p) == read_json(p.parent/"frozen.json")["plan_sha256"], "Plan changed")
    plan = read_json(p)
    check(len(plan) == 648, "Missing queries")
    return plan


def ten_scores(root, plan, scores):
    """Construct a 6,480-item boundary; full archives never enter the ranker."""
    if scores:
        meta = read_json(scores.parent/"meta.json")
        check(digest(scores) == meta["scores_sha256"], "Fresh scores changed")
        values = read_json(scores)
        path = scores
    else:
        path = root/"06-fiqa-rrf-bf16/scores.jsonl"
        frozen = read_json(root/"17-partial/frozen.json")
        check(digest(path) == frozen["cache_sha256"], "Historical scores changed")
        values = {q: {} for q in plan}
        with path.open(encoding="utf-8-sig") as f:
            for line in f:
                item = json.loads(line, object_pairs_hook=unique_object)
                q, d = item["qid"], item["docid"]
                if d in plan[q]["head"][:10]:
                    check(d not in values[q], "Duplicate observation")
                    values[q][d] = item["score"]
    check(values.keys() == plan.keys() and all(set(values[q]) == set(a["head"][:10])
          for q, a in plan.items()), "Not exactly the ten planned scores")
    return values, digest(path)


def predict(root, out, model, scores):
    pos, raw, w, retrieval, _, nets = resources(root, root/"17-partial")
    plan = plan_for(root)
    gate = read_json(model)
    observed, source_hash = ten_scores(root, plan, scores)
    check(plan.keys() == pos.keys(), "Missing query")
    result = {}
    for q, item in plan.items():
        ids = list(pos[q])
        x = inputs(pos[q], raw[q])
        head = admission(ids, x, retrieval, 20)
        check(head == item["head"] and ids == item["rrf"], "Inconsistent pre-score order")
        called = head[:10]
        methods = rank_ten(ids, x, called, observed[q], w, nets, gate)
        orders = {name: order for name, (order, _) in methods.items()}
        orders.update(retrieval_only=head, dense_only=ranked(ids, x[:, 1]))
        result[q] = dict(called=called, order=orders, weights={k: coeff for k, (_, coeff) in methods.items()})
    out.mkdir(exist_ok=True, parents=True)
    path = out/"predictions.jsonl"
    with path.open("w", encoding="utf8", newline="\n") as f:
        for q, row in result.items():
            f.write(json.dumps({"qid": q, **row}, separators=(",", ":"), allow_nan=False)+"\n")
    frozen = dict(queries=len(result), pairs_per_policy=sum(len(r["called"]) for r in result.values()),
                  source="fresh_fp32" if scores else "archived_bf16",
                  predictions_sha256=digest(path), scores_sha256=source_hash,
                  plan_sha256=digest(root/"17-partial/plan.json"), model_sha256=digest(model),
                  protocol_sha256=digest(BASE/"docs/fusion-protocol.md"),
                  implementation_sha256=digest(BASE/"scripts/fusion.py"),
                  python=sys.version.split()[0], numpy=np.__version__)
    save(out/"frozen.json", frozen)
    print(frozen["predictions_sha256"])


def checked_rows(root, out, expected):
    path = out/"predictions.jsonl"
    frozen = read_json(out/"frozen.json")
    plan = plan_for(root)
    check(digest(path) == expected == frozen["predictions_sha256"], "Prediction checksum mismatch")
    check(frozen["plan_sha256"] == digest(root/"17-partial/plan.json") and
          frozen["protocol_sha256"] == digest(BASE/"docs/fusion-protocol.md") and
          frozen["implementation_sha256"] == digest(BASE/"scripts/fusion.py") and
          frozen["pairs_per_policy"] == 6480 and frozen["queries"] == 648, "Snapshot mismatch")
    rows = {}
    with path.open(encoding="utf8") as stream:
        for line in stream:
            r = json.loads(line, object_pairs_hook=unique_object)
            q = r["qid"]
            check(q not in rows and q in plan and r["called"] == plan[q]["head"][:10], "Call mismatch")
            check(set(r["order"]) == set(ALL) and set(r["weights"]) == set(POLICIES), "Policy mismatch")
            check(all(sorted(order) == sorted(plan[q]["rrf"]) for order in r["order"].values()),
                  "Changed pool")
            check(r["order"]["retrieval_only"] == plan[q]["head"], "Wrong retrieval control")
            rows[q] = r
    check(plan.keys() == rows.keys(), "Missing prediction")
    if frozen["source"] == "archived_bf16":
        legacy = root/"17-partial/predictions.jsonl"
        check(digest(legacy) == read_json(legacy.parent/"frozen.json")["predictions_sha256"], "Old predictions")
        matched = set()
        with legacy.open(encoding="utf8") as stream:
            for line in stream:
                r = json.loads(line)
                if r["system"] == "distill_k10":
                    old = rows[r["qid"]]
                    check(r["order"] == old["order"]["original"] and r["called"] == old["called"],
                          "Historical ranking did not reproduce")
                    matched.add(r["qid"])
        check(matched == rows.keys(), "Incomplete old baseline")
    return frozen, rows


def evaluate(root, out, expected):
    from eval_partial import judgments
    frozen, rows = checked_rows(root, out, expected)
    source = root/"10-fiqa-transfer/positive_ranks.json"
    check(digest(source) == read_json(root/"17-partial/metrics.json")["judgments_sha256"], "Wrong judgments")
    rels = judgments({q: r["rrf"] for q, r in plan_for(root).items()}, read_json(source))
    qs = sorted(rels)
    systems, details, comparisons = {}, {}, {}
    for name in ALL:
        result = {q: metrics(rows[q]["order"][name], rels[q]) for q in qs}
        details[name] = result
        entry = {k: fmean(r[k] for r in result.values()) for k in ("ndcg@10", "mrr@10", "recall@10")}
        entry.update(first_hits=sum(r["first_rank"] == 1 for r in result.values()),
                     qwen_pairs=6480 if name in POLICIES else 0)
        systems[name] = entry
    for left, right in CONTRASTS:
        diff = {q: details[left][q]["ndcg@10"]-details[right][q]["ndcg@10"] for q in qs}
        result = paired_bootstrap(list(diff.values()), 5000, 42)
        for label, sign in (("best", 1), ("worst", -1)):
            chosen = [q for q in qs if sign*diff[q] > 1e-12]
            result[label] = [dict(qid=q, delta=diff[q], before=details[right][q]["first_rank"],
                                  after=details[left][q]["first_rank"])
                             for q in sorted(chosen, key=lambda q: -sign*diff[q])[:5]]
        comparisons[left+":"+right] = result
    buf = io.StringIO(newline="")
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["qid", "system", "first_doc", "first_rank", "ndcg@10", "mrr@10", "recall@10"])
    for q in qs:
        for name in ALL:
            r = details[name][q]
            writer.writerow([q, name, rows[q]["order"][name][0], r["first_rank"], r["ndcg@10"],
                             r["mrr@10"], r["recall@10"]])
    (out/"per_query.csv").write_bytes(buf.getvalue().encode("utf8"))
    report = dict(source=frozen["source"], queries=len(qs), predictions_sha256=expected,
                  judgments_sha256=digest(source), per_query_sha256=digest(out/"per_query.csv"),
                  bootstrap={"resamples": 5000, "seed": 42, "unit": "query"},
                  primary="anchor:original", systems=systems, comparisons=comparisons)
    save(out/"metrics.json", report)
    print({k: round(v["ndcg@10"], 6) for k, v in systems.items()})
    print("Primary", comparisons["anchor:original"]["ci95"])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("predict", "evaluate"))
    parser.add_argument("--reports", type=Path, default=BASE/"reports")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--scores", type=Path, help="Use fresh scores.json (default: masked BF16 archive)")
    parser.add_argument("--expected-sha256")
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    if a.step == "predict":
        predict(a.reports, a.out, a.model or a.reports/"23-fusion/model.json", a.scores)
    else:
        if not a.expected_sha256:
            parser.error("Supply the digest recorded before evaluation.")
        evaluate(a.reports, a.out, a.expected_sha256)
