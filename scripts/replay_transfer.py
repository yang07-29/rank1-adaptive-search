"""Rebuild two-domain rankings from the public numeric ledger. No model download required."""
import argparse
import csv
import math
from pathlib import Path
from statistics import fmean

from evaluate import digest, load_scores, metrics, read_json
from pairwise_rank import K, NAMES, L2, crossfit, features, fit, predict, retrieval_only
from replay_demo import replay

SYSTEMS = ("initial", "rerank@20", "blend@20", "retrieval_only", "learned@20")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def projected(rows, bundle, source):
    if not source:
        return predict(rows, bundle["full"])
    result = {}
    for fold in bundle["folds"]:
        hold = fold["held_out"]
        require(len(hold) == len(set(hold)) == 60 and not result.keys() & set(hold)
                and fold["queries"] == len(rows) - len(hold), "Overlapping or malformed held-out fold")
        result.update(predict({q: rows[q] for q in hold}, fold))
    require(result.keys() == rows.keys(), "Incorrect out-of-fold coverage")
    return result


def verify_margins(expected, saved):
    require(expected.keys() == saved.keys(), "Missing query predictions")
    for q, values in expected.items():
        require(values.keys() == saved[q].keys() and all(
            math.isclose(y, saved[q][d], rel_tol=1e-11, abs_tol=1e-11) for d, y in values.items()),
            f"Learned ranking mismatch for query {q}")


def verify_refit(rows, judgments, archived):
    """Refit from the source only, without using a single target position label."""
    folds, _ = crossfit(rows, judgments)
    full = fit(rows, judgments, set(rows))
    for a, b in zip([*folds, full], [*archived["folds"], archived["full"]], strict=True):
        for key in ("held_out", "queries", "effective_queries", "pairs"):
            require(a.get(key) == b.get(key), f"Refit mismatch for {key}")
        for key in NAMES:
            require(math.isclose(a["weights"][key], b["weights"][key], abs_tol=1e-8),
                    f"Refit mismatch for {key}")


def reconstruct(root, short, refit=False):
    source = short == "scifact"
    size = 300 if source else 648
    trained = root / "11-pairwise"
    folder = trained / short
    cache = root / f"06-{short}-rrf-bf16"
    comp = root / f"10-{short}-transfer"
    manifest = read_json(trained / "manifest.json")
    model = read_json(trained / "model.json")
    require(not manifest["target_labels_used"] and manifest["model"] == digest(trained / "model.json")
            and model["source"] == "SciFact" and model["l2"] == L2, "Wrong training provenance")
    hashes = manifest[short]
    for name, file in (("rank_scores", folder / "margins.json"), ("retrieval_only", folder / "retrieval_only.json"),
                       ("positions", folder / "positions.json"), ("scores", cache / "scores.jsonl"),
                       ("config", cache / "config.json")):
        require(hashes[name] == digest(file), f"{short}: {name} digest")
    positions = read_json(folder / "positions.json")
    scores = load_scores(cache / "scores.jsonl", positions)
    inputs = features(positions, scores)
    ranker = projected(inputs, model, source)
    control = projected(retrieval_only(inputs), model["retrieval_only"], source)
    verify_margins(ranker, read_json(folder / "margins.json"))
    verify_margins(control, read_json(folder / "retrieval_only.json"))
    labels = read_json(comp / "positive_ranks.json")
    require(len(inputs) == size and inputs.keys() == labels.keys(), "Missing evaluation queries")
    results, judgments = {}, {}
    for q, docs in scores.items():
        orders, rel, row = replay(docs, labels[q])
        for name, data in (("learned@20", ranker), ("retrieval_only", control)):
            ordered = sorted(docs, key=lambda d: (data[q][d], d), reverse=True)
            orders[name] = ordered
            row[name] = metrics(ordered, rel)
        results[q] = orders, rel, row
        if source:
            judgments[q] = {d: 1 for d in docs if d in rel}
    if source and refit:
        verify_refit(inputs, judgments, model)
        verify_refit(retrieval_only(inputs), judgments, model["retrieval_only"])
    seen = set()
    for path, is_control in ((cache / "eval", False), (comp / "retrieval-only", True)):
        report = read_json(path / "summary.json")
        if is_control:
            require(report["sha256"]["run"] == hashes["retrieval_only"], "Wrong retrieval control")
        else:
            for key in ("run", "scores", "rank_scores"):
                require(report["sha256"][key] == hashes[key], f"Wrong evaluation {key}")
        with (path / "per_query.csv").open(encoding="utf8", newline="") as stream:
            for saved in csv.DictReader(stream):
                if is_control and saved["system"] != "initial":
                    continue
                key = "retrieval_only" if is_control else saved["system"]
                q = saved["qid"]
                require((q, key) not in seen, "Repeated metric row")
                seen.add((q, key))
                for name, value in results[q][2][key].items():
                    ok = saved[name] == "" if value is None else math.isclose(float(saved[name]), value, abs_tol=1e-12)
                    require(ok, f"{short}/{q}/{key}: {name} mismatch")
    require(seen == {(q, k) for q in scores for k in SYSTEMS}, "Incomplete system coverage")
    return results


def run(root, refit=False, qid=None):
    for short in ("scifact", "fiqa"):
        rows = reconstruct(root, short, refit)
        print(f"{short} | {len(rows)} queries | {len(rows)*K:,} scores | {len(rows)*len(SYSTEMS):,} rankings verified")
        for key in SYSTEMS:
            value = fmean(row[2][key]["ndcg@10"] for row in rows.values())
            print(f"  {key:>15}  nDCG@10 = {value:.6f}")
        if short == "fiqa" and qid is not None:
            require(qid in rows, "Unknown FiQA query")
            orders, rel, _ = rows[qid]
            print(f"Query {qid}, {len(rel)} known positives in the corpus. * indicates a judged positive.")
            print("document     " + "".join(f"{name:>16}" for name in SYSTEMS))
            for d in orders["learned@20"]:
                print(("*" if d in rel else " ") + f"{d:<12}" +
                      "".join(f"{orders[key].index(d)+1:>16}" for key in SYSTEMS))
    if refit:
        print("Source-only refit: verified ten fold models and both frozen models.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    parser.add_argument("--refit", action="store_true", help="Also reproduce all source fits with NumPy")
    parser.add_argument("--qid", help="Inspect a FiQA query")
    args = parser.parse_args()
    run(args.reports, args.refit, args.qid)
