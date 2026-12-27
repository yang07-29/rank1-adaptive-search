"""Attach pre-inference BM25 and BGE scores to the published FiQA and SciFact candidates."""
import argparse
import hashlib
import json
import math
from pathlib import Path

from hybrid import digest, fuse


DATASETS = {"scifact": "SciFact", "fiqa": "FiQA2018"}
DEPTH, CANDIDATES, RRF_K = 100, 20, 60
SCHEMA = {"columns": ["bm25_raw", "bge_cosine"], "source_depth": DEPTH,
          "candidates": CANDIDATES, "missing": "null when source rank is zero"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def valid(value, dense):
    return (type(value) in (int, float) and math.isfinite(value)
            and (not dense or -1 <= value <= 1))


def prefix(scores, dense=False):
    """Match the stable BM25 tie break and the descending BGE document-ID tie break."""
    require(len(scores) >= DEPTH and all(valid(v, dense) for v in scores.values()),
            "Incomplete or invalid source scores")
    key = (lambda d: (scores[d], d)) if dense else scores.get
    return {d: i for i, d in enumerate(sorted(scores, key=key, reverse=True)[:DEPTH], 1)}


def extract(positions, sparse, dense):
    """Reconstruct both source ranks and the complete hybrid prefix before taking scores."""
    require(list(positions) == list(sparse) == list(dense), "Unexpected query order or coverage")
    result, hybrid = {}, {}
    for q, docs in positions.items():
        left, right = prefix(sparse[q]), prefix(dense[q], dense=True)
        ranking = fuse(left, right, RRF_K)
        hybrid[q] = dict(list(ranking.items())[:DEPTH])
        require(list(docs) == list(ranking)[:CANDIDATES], f"{q}: wrong RRF candidates or order")
        result[q] = {}
        for d, pair in docs.items():
            ranks = [left.get(d, 0), right.get(d, 0)]
            require(pair == ranks and all(type(x) is int for x in pair), f"{q}/{d}: source rank mismatch")
            result[q][d] = [float(scores[d]) if rank else None
                            for scores, rank in zip((sparse[q], dense[q]), ranks, strict=True)]
    # Reproduce hybrid.write_json's serialization, including the final newline.
    data = json.dumps(hybrid, ensure_ascii=False, allow_nan=False) + "\n"
    return result, hashlib.sha256(data.encode("utf8")).hexdigest()


def check_rows(positions, rows):
    """Validate the portable subset without needing either full retrieval run."""
    require(list(rows) == list(positions), "Wrong evidence queries or order")
    missing = [0, 0]
    for q, docs in positions.items():
        require(len(docs) == CANDIDATES and list(rows[q]) == list(docs), f"{q}: candidate order")
        observed = [[], []]
        for d, ranks in docs.items():
            scores = rows[q][d]
            require(len(scores) == len(ranks) == 2 and ranks != [0, 0], f"{q}/{d}: invalid pair")
            for j, (score, rank) in enumerate(zip(scores, ranks, strict=True)):
                require(type(rank) is int and 0 <= rank <= DEPTH, f"{q}/{d}: invalid rank")
                if rank == 0:
                    require(score is None, f"{q}/{d}: score outside top 100")
                    missing[j] += 1
                else:
                    require(valid(score, j == 1), f"{q}/{d}: invalid score")
                    observed[j].append((rank, score, d))
        for j, items in enumerate(observed):
            items.sort()
            for (i, x, a), (k, y, b) in zip(items, items[1:]):
                require(i < k and x >= y and (not j or x != y or a > b), f"{q}: score/rank conflict")
    return dict(queries=len(rows), pairs=len(rows) * CANDIDATES,
                bm25_missing=missing[0], bge_missing=missing[1])


def inputs(reports, short):
    config = reports / f"02-{short}-hybrid/config.json"
    positions = reports / f"11-pairwise/{short}/positions.json"
    cfg, ranks = read(config), read(positions)
    require(cfg["top_k"] == DEPTH and cfg["rrf_k"] == RRF_K and len(ranks) == cfg["queries"],
            f"{short}: unexpected retrieval configuration")
    info = dict(config_sha256=digest(config), positions_sha256=digest(positions),
                bm25_sha256=cfg["input_sha256"][DATASETS[short] + "_default_predictions.json"],
                dense_sha256=cfg["output_sha256"]["dense.json"], rrf_sha256=cfg["output_sha256"]["rrf.json"])
    return ranks, info


def verify(reports, out=None):
    """Check both archived datasets using only their hybrid configs and position tables."""
    out = out or reports / "15-evidence"
    manifest = read(out / "manifest.json")
    require(all(manifest.get(k) == v for k, v in SCHEMA.items()), "Wrong evidence schema")
    for short in DATASETS:
        positions, info = inputs(reports, short)
        path = out / f"{short}.json"
        info.update(check_rows(positions, read(path)), scores_sha256=digest(path))
        require(info == manifest[short], f"{short}: evidence manifest mismatch")
    return manifest


def build(root, reports, out):
    manifest = dict(SCHEMA)
    files = {}
    for short, name in DATASETS.items():
        positions, info = inputs(reports, short)
        sparse = root / "data/runs" / f"{name}_default_predictions.json"
        dense = root / f"results/02-{short}-hybrid/dense.json"
        require(digest(sparse) == info["bm25_sha256"], f"{short}: BM25 digest mismatch")
        require(digest(dense) == info["dense_sha256"], f"{short}: BGE digest mismatch")
        rows, rrf_sha = extract(positions, read(sparse), read(dense))
        require(rrf_sha == info["rrf_sha256"], f"{short}: reconstructed RRF digest mismatch")
        files[short] = (json.dumps(rows, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n").encode()
        info.update(check_rows(positions, rows), scores_sha256=hashlib.sha256(files[short]).hexdigest())
        manifest[short] = info
    out.mkdir(parents=True, exist_ok=True)
    for short, data in files.items():
        (out / f"{short}.json").write_bytes(data)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf8", newline="\n")
    return verify(reports, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="Experiment directory with data/runs and results")
    parser.add_argument("--reports", type=Path, default=Path(__file__).resolve().parents[1] / "reports")
    parser.add_argument("--out", type=Path, help="Default: REPORTS/15-evidence")
    parser.add_argument("--verify", action="store_true", help="Only check published scores, ranks and hashes")
    args = parser.parse_args()
    if args.verify:
        result = verify(args.reports, args.out)
    elif args.root:
        result = build(args.root, args.reports, args.out or args.reports / "15-evidence")
    else:
        parser.error("--root is required to extract scores, or use --verify for offline checks")
    print(json.dumps(result, indent=2))
