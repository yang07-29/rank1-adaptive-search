"""Plan Qwen calls first. Export target orders WITHOUT qrels or any evaluation artifacts."""
import argparse
import json
from pathlib import Path

import numpy as np

from evaluate import digest, load_scores, read_json, unique_object
from partial_rank import (admission, check, combine, decode, exact_features,
                          expected_features, inputs, observe, partial_order, posterior)
from query_gate import choose

ROOT = Path(__file__).resolve().parents[1]


def resources(root, student):
    pair, base = root / "11-pairwise", root / "15-evidence"
    meta = read_json(pair / "manifest.json")
    evidence_meta = read_json(base / "manifest.json")["fiqa"]
    frozen = read_json(student / "training.json")
    files = [(pair/"fiqa/positions.json", meta["fiqa"]["positions"]), (pair/"model.json", meta["model"]),
             (base/"fiqa.json", evidence_meta["scores_sha256"]), (student/"student.json", frozen["model_sha256"])]
    check(not meta["target_labels_used"] and frozen["training"] == "scifact" and
          all(digest(path) == sha for path, sha in files), "Input fingerprint changed")
    pos, model, raw, saved = [read_json(path) for path, _ in files]
    check(pos.keys() == raw.keys() and len(pos) == 648, "Missing candidate rows")
    return (pos, raw, model["full"]["weights"], model["retrieval_only"]["full"]["weights"],
            saved, decode(saved))


def allocate(root, pos, raw, retrieval):
    """Pre-commit all requests; no outcome files or target probabilities needed."""
    gate = root / "13-query-gate"
    check(digest(gate/"priority.json") == read_json(gate/"frozen.json")["priority_sha256"], "Changed gate")
    priority = read_json(gate/"priority.json")
    check(priority.keys() == pos.keys(), "Gate coverage mismatch")
    whole = [choose({q: a[i] for q, a in priority.items()}, len(pos)//2) for i in (0, 1)]
    rows = {}
    for q in sorted(pos):
        ids, x = list(pos[q]), inputs(pos[q], raw[q])
        head = admission(ids, x, retrieval, 20)
        rows[q] = {"head": head, "rrf": ids, "ridge": q in whole[0], "disagreement": q in whole[1]}
    return rows


def one(ids, x, admitted, lookup, nets, weights, explain=False):
    """Adapter boundary shared with the independent CPU measurements."""
    visible = observe(ids, admitted, lookup)
    pmfs = posterior(x, visible, nets)
    pmf = pmfs.mean(axis=0)
    features = expected_features(ids, visible, pmf)
    order = combine(ids, x, weights, features)
    if explain:
        print("docid        observed   E[score]  E[discount]   final rank")
        for i, d in enumerate(ids):
            actual = "hidden" if np.isnan(visible[i]) else f"{visible[i]:.4f}"
            print(f"{d:12} {actual:>8}   {features[1][i]:.5f}    {features[0][i]:.5f}       {order.index(d)+1:2}")
    return order, visible, pmfs


def rows_for_query(q, item, x, scores, weights, saved, nets):
    ids, head = item["rrf"], item["head"]

    def record(name, order, called):
        return {"qid": q, "system": name, "order": order, "called": called}

    yield record("retrieve_k0", head, [])
    for k in (0, 5, 10, 15, 20):
        selected = head[:k]
        order, visible, pmfs = one(ids, x, selected, scores.__getitem__, nets, weights)
        yield record(f"distill_k{k}", order, selected)
        if k == 10:
            def control(name, dist, rule):
                result = partial_order(ids, x, selected, visible, dist, weights, rule)
                return record(name+"_k10", result, selected)
            yield control("mean", pmfs.mean(0), "mean")
            yield control("prior", np.broadcast_to(saved["prior"], pmfs.shape[1:]), "integrate")
            yield control("cascade", None, "cascade")
            for seed, pmf in zip(saved["seeds"], pmfs, strict=True):
                yield control("seed"+str(seed), pmf, "integrate")
            rrf, _, _ = one(ids, x, ids[:10], scores.__getitem__, nets, weights)
            yield record("rrf_k10", rrf, ids[:10])
        if k == 20:
            full = combine(ids, x, weights, exact_features(ids, visible))
            check(order == full, f"Full observation mismatch at {q}")
            yield record("full", full, ids)
            for key in ("ridge", "disagreement"):
                on = item[key]
                yield record(key+"_half", full if on else head, ids if on else [])


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n", encoding="utf8", newline="\n")


def run(root, student, out, plan_only, qid=None, k=10, supplied=None):
    pos, raw, weights, retrieval, saved, nets = resources(root, student)
    if qid:
        check(qid in pos, "Unknown query")
        ids = list(pos[qid])
        x = inputs(pos[qid], raw[qid])
        selected = admission(ids, x, retrieval, k)
        print("Admitted IDs:", *selected)
        if plan_only:
            return
        if supplied:
            scores = json.loads(supplied.read_text("utf-8-sig"), object_pairs_hook=unique_object)
            check(isinstance(scores, dict) and set(scores) == set(selected), "Supply only the admitted scores")
        else:
            path = root/"06-fiqa-rrf-bf16/scores.jsonl"
            check(digest(path) == read_json(root/"11-pairwise/manifest.json")["fiqa"]["scores"], "Score cache")
            scores = {d: v[0] for d, v in load_scores(path, [qid])[qid].items() if d in selected}
        order, *_ = one(ids, x, selected, scores.__getitem__, nets, weights, explain=True)
        print("Ranking:", *order)
        return

    out.mkdir(parents=True, exist_ok=True)
    plan = out/"plan.json"
    save(plan, allocate(root, pos, raw, retrieval))
    if plan_only:
        return
    calls = read_json(plan)
    cache = root/"06-fiqa-rrf-bf16/scores.jsonl"
    check(digest(cache) == read_json(root/"11-pairwise/manifest.json")["fiqa"]["scores"], "Score cache")
    raw_scores = load_scores(cache, calls)  # offline environment; only observe() queries this per system
    export = out/"predictions.jsonl"
    n = 0
    with export.open("w", encoding="utf8", newline="\n") as stream:
        for q, item in calls.items():
            x = inputs(pos[q], raw[q])
            p = {d: vals[0] for d, vals in raw_scores[q].items()}
            for row in rows_for_query(q, item, x, p, weights, saved, nets):
                stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False)+"\n")
                n += 1
    save(out/"frozen.json", dict(rows=n, queries=len(calls), predictions_sha256=digest(export),
         plan_sha256=digest(plan), student_sha256=digest(student/"student.json"),
         cache_sha256=digest(cache), evidence_sha256=digest(root/"15-evidence/fiqa.json"),
         protocol_sha256=digest(ROOT/"docs/partial-protocol.md")))
    print(n, "rows frozen:", digest(export))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, default=ROOT/"reports")
    parser.add_argument("--student", type=Path, default=ROOT/"reports/17-partial")
    parser.add_argument("--out", type=Path, default=ROOT/"artifacts/partial")
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--qid")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--supplied", type=Path, help="Use a JSON object of admitted docid -> probability only")
    a = parser.parse_args()
    if a.supplied and (not a.qid or a.plan_only):
        parser.error("--supplied requires --qid in scoring mode")
    run(a.reports, a.student, a.out, a.plan_only, a.qid, a.k, a.supplied)
