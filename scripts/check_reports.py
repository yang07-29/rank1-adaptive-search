"""Verify the checked-in evidence using only Python's standard library."""
import argparse
import csv
import json
import math
from pathlib import Path
from collections import defaultdict
from statistics import fmean
from evaluate import digest, read_json


def require(ok, message):
    if not ok:
        raise ValueError(message)


def close(a, b):
    return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-10)


def verify_eval(folder, meta):
    systems = defaultdict(dict)
    with (folder / "per_query.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            key, q = row["system"], row["qid"]
            require(q not in systems[key], f"{folder}: duplicate {q} in {key}")
            systems[key][q] = row
    require(systems.keys() == meta["systems"].keys(), f"{folder}: wrong systems")
    common = next(iter(systems.values())).keys()
    for key, records in systems.items():
        require(records.keys() == common and len(records) == meta["n_queries"], f"{folder}: query IDs")
        expected = meta["systems"][key]
        for m in ("ndcg@10", "mrr@10", "recall@10", "candidate_recall", "oracle_ndcg@10"):
            xs = [float(row[m]) for row in records.values()]
            require(all(0 <= v <= 1.000000001 for v in xs), f"{folder}/{key}/{m}: range")
            require(close(fmean(xs), expected[m]), f"{folder}/{key}/{m}: mean")
        for m in ("planned_pairs", "scored_pairs", "tokens"):
            if expected[m] is not None:
                require(close(sum(float(r[m]) for r in records.values()), expected[m]), f"{folder}/{key}/{m}")
    return len(systems)


def verify(root):
    index, n = {}, 0
    for path in root.rglob("summary.json"):
        meta = read_json(path)
        if "systems" not in meta:
            continue
        n += verify_eval(path.parent, meta)
        index[digest(path)] = meta
    require(n > 0, "No evaluation evidence found")
    paired = 0
    for path in root.rglob("comparison.json"):
        obj = read_json(path)
        a = index[obj["reference_report"]]["systems"][obj["reference"]]
        b = index[obj["experiment_report"]]["systems"][obj["experiment"]]
        for m, x in obj["metrics"].items():
            require(close(a[m], x["before"]) and close(b[m], x["after"]), f"{path}/{m}: value")
            require(close(b[m]-a[m], x["delta"]), f"{path}/{m}: direction")
            require(x["wins"] + x["ties"] + x["losses"] == obj["n_queries"], f"{path}: sample size")
        paired += 1
    for path in root.rglob("telemetry.json"):
        stats, folder = read_json(path), path.parent
        scores = folder / "scores.jsonl"
        meta = read_json(folder / "eval/summary.json")
        config = read_json(folder / "config.json")
        require(config["source"] == meta["sha256"]["run"] and config["top_k"] == meta["top_k"]
                and config["query_count"] == meta["n_queries"], f"{folder}: ranking source or shape")
        require(digest(scores) == stats["scores_sha256"] == meta["sha256"]["scores"],
                f"{folder}: scores")
        rows = [json.loads(line) for line in scores.read_text(encoding="utf-8").splitlines()]
        require(len(rows) == len({(r["qid"], r["docid"]) for r in rows}) == stats["pairs"] == config["pair_count"],
                f"{folder}: duplicate or missing predictions")
        require(sum(row["tokens"] for row in rows) == stats["tokens"], f"{folder}: tokens")
        require(sum(row["repaired"] for row in rows) == stats["retries"]
                and sum(row["capped"] for row in rows) == stats["capped"], f"{folder}: generation counters")
        require(close(sum(row["seconds"] for row in rows), stats["generation_seconds"]), f"{folder}: batch time")
        require(all(0 <= row["score"] <= 1 for row in rows), f"{folder}: probability")
        if folder.name.startswith("06-"):
            protocol = read_json(folder / "protocol.json")
            arm = protocol.get("arm", "standard-label")
            require(arm in {"standard-label", "standard-reasoning", "hard-reasoning"}, f"{folder}: unknown arm")
            training = root / f"05-{arm}" / "metrics.json"
            require(digest(training) == protocol["training_metrics_sha256"], f"{folder}: training provenance")
    for path in root.glob("08-blend-*/eval/summary.json"):
        meta = read_json(path)
        k, systems = meta["top_k"], meta["systems"]
        a, b = systems[f"rerank@{k}"], systems[f"blend@{k}"]
        for key in ("scored_pairs", "tokens", "candidate_recall", "oracle_ndcg@10"):
            require(close(a[key], b[key]), f"{path}: unequal fusion inputs for {key}")
        pair = read_json(path.parents[1] / "vs-model/comparison.json")
        require(pair["experiment_report"] == digest(path) and pair["conditions"]["same_score_cache"]
                and pair["conditions"]["same_run"], f"{path}: missing paired fusion control")
    for path in root.rglob("cv.json"):
        for filename, sha in read_json(path)["sha256"].items():
            if filename != "oof.json":  # large candidate runs are regenerated from the model
                require(digest(path.parent / filename) == sha, f"{path}: {filename}")
    for path in root.glob("05-*/metrics.json"):
        info = read_json(path)
        variant = path.parent.name.split("-")[1]
        require(info["manifest_sha256"] == digest(root / "04-data" / variant / "manifest.json"),
                f"{path}: training input hashes")
        trace = [json.loads(s) for s in (path.parent / "train.jsonl").read_text().splitlines()]
        require([x["step"] for x in trace] == list(range(1, info["steps"]+1)), f"{path}: training steps")
        require(info["merged"] and all(math.isfinite(x["loss"]) for x in trace), f"{path}: incomplete model")
    if (root / "11-pairwise/manifest.json").is_file():
        from replay_transfer import reconstruct
        audit = read_json(root / "10-prompt-audit/summary.json")
        baseline = root / "06-scifact-rrf-label/config.json"
        for key in ("scifact", "fiqa"):
            cache = root / f"06-{key}-rrf-bf16"
            cfg = read_json(cache / "config.json")
            check = audit["datasets"][key]
            protocol = read_json(cache / "protocol.json")
            require(cfg["model_files"] == read_json(baseline)["model_files"] and
                    cfg["model_files"]["tokenizer.json"] == audit["merged"]
                    and protocol["frozen_from"] == digest(baseline) and not protocol["target_labels_used_in_scoring"]
                    and check["pairs"] == cfg["pair_count"] and check["run"] == cfg["source"]
                    and check["mismatches"] == 0, f"{key}: different inputs or trained weights")
            reconstruct(root, key)
    print(f"Verified {n} system summaries and {paired} paired comparisons.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reports", type=Path, default=Path("reports"))
    verify(p.parse_args().reports)
