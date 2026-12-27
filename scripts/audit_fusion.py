"""Post-hoc FiQA checks. No model calls, new fits or choices of hyperparameters."""
import argparse
import json
import math
from pathlib import Path
from statistics import fmean

import numpy as np

from eval_partial import judgments
from evaluate import digest, metrics, paired_bootstrap, read_json
from fusion import reweight
from pairwise_rank import NAMES
from partial_rank import check, inputs, ranked
from run_fusion import ALL, BASE, checked_rows, plan_for, ten_scores
from run_partial import resources, save

MATCHED = ("anchor", "static", "context")
RESAMPLES, SEED = 5000, 42


def matched_order(ids, x, name, weights, fitted, frozen):
    """Check coefficients without Qwen evidence and retain the exact saved triple."""
    check(name in MATCHED, "Weights must be independent of Qwen scores")
    w = reweight(name, weights, x, np.full(len(ids), np.nan), fitted)
    check(len(frozen) == 3 and all(math.isclose(w[k], v, abs_tol=1e-12, rel_tol=0)
                                   for k, v in zip(NAMES[:3], frozen)), "Coefficient mismatch")
    return ranked(ids, [math.fsum(a*b for a, b in zip(row, frozen, strict=True))
                        for row in x[:, :3]])


def diagnostics(root, run, source):
    folder = root/"23-fusion"
    report = read_json(folder/run/"metrics.json")
    snap, rows = checked_rows(root, folder/run, report["predictions_sha256"])
    gate = folder/"model.json"
    check(snap["source"] == report["source"] == source and
          digest(gate) == snap["model_sha256"], "Wrong experiment or gate")
    pos, evidence, weights, _, _, _ = resources(root, root/"17-partial")
    fitted = read_json(gate)
    qs = sorted(rows)
    orders = {}
    for q in qs:
        ids = list(pos[q])
        x = inputs(pos[q], evidence[q])
        orders[q] = {k: rows[q]["order"][k] for k in MATCHED}
        for k in MATCHED:
            orders[q][k+"_zero"] = matched_order(ids, x, k, weights, fitted, rows[q]["weights"][k])
    labels = root/"10-fiqa-transfer/positive_ranks.json"
    check(digest(labels) == report["judgments_sha256"] ==
          read_json(root/"17-partial/metrics.json")["judgments_sha256"], "Changed labels")
    rels = judgments(pos, read_json(labels))
    values, systems, comparisons = {}, {}, {}
    for k in orders[qs[0]]:
        values[k] = [metrics(orders[q][k], rels[q])["ndcg@10"] for q in qs]
        value = fmean(values[k])
        if k in MATCHED:
            check(abs(value-report["systems"][k]["ndcg@10"]) < 1e-12, "Reported metric changed")
        systems[k] = {"ndcg@10": value, "qwen_pairs": len(qs)*10 if k in MATCHED else 0}
    for a, b in [(k, k+"_zero") for k in MATCHED]+[("context", "anchor")]:
        ds = [x-y for x, y in zip(values[a], values[b], strict=True)]
        comparisons[a+":"+b] = paired_bootstrap(ds, RESAMPLES, SEED)
    return dict(source=source, predictions_sha256=snap["predictions_sha256"],
                scores_sha256=snap["scores_sha256"], systems=systems, comparisons=comparisons), rows


def drift(old, new, archive, fresh):
    """Compare identical qid/docid pairs and first-document changes, not hit status."""
    check(old.keys() == new.keys() == archive.keys() == fresh.keys(), "Unmatched queries")
    changes = []
    for q in sorted(old):
        check(old[q].keys() == new[q].keys() == set(archive[q]["called"]) == set(fresh[q]["called"]),
              "Unmatched calls")
        for d, a in old[q].items():
            b = new[q][d]
            check(0 <= a <= 1 and 0 <= b <= 1, "Invalid probability")
            changes.append(abs(b-a))
    flips = {k: sum(archive[q]["order"][k][0] != fresh[q]["order"][k][0] for q in old)
             for k in ALL}
    check(flips["retrieval_only"] == flips["dense_only"] == 0, "Retrieval drift")
    return dict(pairs=len(changes), changed_scores=sum(d != 0 for d in changes),
                mean_abs_diff=fmean(changes), max_abs_diff=max(changes),
                changed_first_doc=flips)


def earlier_policies(root, rows):
    """Archived BF16 only. The older policies impose different per-query caps."""
    base = root/"17-partial"
    ref = read_json(base/"metrics.json")
    path = base/"predictions.jsonl"
    check(digest(path) == ref["predictions_sha256"], "Old predictions changed")
    plan = plan_for(root)
    labels = judgments({q: x["rrf"] for q, x in plan.items()},
                       read_json(root/"10-fiqa-transfer/positive_ranks.json"))
    qs = sorted(rows)
    previous = {"disagreement_half": {}, "full": {}}
    with path.open(encoding="utf8") as f:
        for line in f:
            r = json.loads(line)
            q, k = r["qid"], r["system"]
            if k in previous:
                check(q not in previous[k], "Duplicated old query")
                previous[k][q] = r
    out = {}
    for key, target in previous.items():
        check(target.keys() == rows.keys(), "Unmatched earlier policy")
        before = [metrics(target[q]["order"], labels[q])["ndcg@10"] for q in qs]
        count = sum(len(target[q]["called"]) for q in qs)
        check(count == ref["systems"][key]["qwen_pairs"] and
              abs(fmean(before)-ref["systems"][key]["ndcg@10"]) < 1e-12, "Stale previous result")
        after = [metrics(rows[q]["order"]["anchor"], labels[q])["ndcg@10"] for q in qs]
        diff = [a-b for a, b in zip(after, before, strict=True)]
        out["anchor:"+key] = dict(baseline_pairs=count, baseline_ndcg=fmean(before),
                                  **paired_bootstrap(diff, RESAMPLES, SEED))
    return out


def audit(root):
    archive, old_rows = diagnostics(root, "archive", "archived_bf16")
    result = dict(scope="Post-hoc matched retrieval ablations. Left minus right. No multiplicity correction.",
                  queries=len(old_rows), bootstrap=dict(resamples=RESAMPLES, seed=SEED, unit="query"),
                  archive=archive, earlier_bf16=earlier_policies(root, old_rows))
    if (root/"23-fusion/fresh").exists():
        fresh, new_rows = diagnostics(root, "fresh", "fresh_fp32")
        plan = plan_for(root)
        a, a_sha = ten_scores(root, plan, None)
        b, b_sha = ten_scores(root, plan, root/"21-ten-forward/scores.json")
        check(a_sha == archive["scores_sha256"] and b_sha == fresh["scores_sha256"], "Score file mismatch")
        for name in MATCHED:
            key = name+"_zero"
            check(archive["systems"][key] == fresh["systems"][key], "Zero-call control changed")
        result.update(fresh=fresh, drift=drift(a, b, old_rows, new_rows))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, default=BASE/"reports")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    path = args.out or args.reports/"23-fusion/audit.json"
    summary = audit(args.reports)
    path.parent.mkdir(parents=True, exist_ok=True)
    save(path, summary)
    print("Saved", path, list(summary))
