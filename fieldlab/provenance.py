"""Pin a local reproduction after independently retraining the historical Qwen checkpoint."""

import argparse
from pathlib import Path

from .io import OUT, REPO, digest, read, require, write

CONFIG = REPO / "reports/06-fiqa-rrf-bf16/config.json"


def model_record(root):
    path = root / OUT / "retraining.json"
    reference = read(CONFIG)
    if not path.exists():
        return dict(kind="published", files=reference["model_files"], reference=digest(CONFIG))
    info = read(path)
    require(
        info["kind"] == "local_retrain"
        and info["reference"] == digest(CONFIG)
        and info["files"].keys() == reference["model_files"].keys(),
        "Invalid local base manifest",
    )
    return info


def register(root):
    reference = read(CONFIG)
    path = root / "results" / reference["model"]
    out = root / OUT
    require(not out.exists() or not any(out.iterdir()), "Start with a fresh study directory")
    meta = read(path.parent / "metrics.json")
    recipe = dict(
        mode="label",
        model="Qwen2.5-1.5B",
        seed=12345,
        rank=32,
        lr=0.0001,
        steps=128,
        batch_size=2,
        accumulation=8,
        max_length=2500,
        train_pairs=2048,
        dev_pairs=256,
    )
    require(all(meta[k] == v for k, v in recipe.items()), "Initialization recipe mismatch")
    require(
        meta["manifest_sha256"] == digest(root / "results/04-data/standard/manifest.json"),
        "Training-manifest drift",
    )
    cfg = read(path / "config.json")
    require(
        cfg["model_type"] == "qwen2" and cfg["hidden_size"] == 1536 and cfg["num_hidden_layers"] == 28,
        "Unexpected initialization architecture",
    )
    hashes = {n: digest(path / n) for n in reference["model_files"]}
    require(
        hashes["vocab.json"] == reference["model_files"]["vocab.json"]
        and hashes["merges.txt"] == reference["model_files"]["merges.txt"],
        "Different vocabulary",
    )
    identity = dict(
        kind="local_retrain",
        files=hashes,
        reference=digest(CONFIG),
        recipe=recipe,
        training_manifest=meta["manifest_sha256"],
        dtype=meta["dtype"],
    )
    write(out / "retraining.json", identity)
    print("Local retraining run pinned. Published and local outcomes are separate experiments.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--register-retrain", action="store_true", required=True)
    register(p.parse_args().root)
