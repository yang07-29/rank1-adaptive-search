"""Copy completed, non-textual experimental results into a reviewable directory."""
import argparse
import csv
import hashlib
import json
import re
import shutil
from pathlib import Path

# Do not export generations, prompts, raw datasets, checkpoints or host logs.
SAFE = {
    "config.json", "telemetry.json", "summary.json", "comparison.json", "per_query.csv",
    "changes.csv", "manifest.json", "model.json", "oof_policy.json", "policy.json",
    "assignments.json", "target_predictions.csv", "oof_predictions.csv", "metrics.json",
    "protocol.json", "cv.json", "weights.json", "transfer_config.json", "provenance.json",
    "positive_ranks.json", "positions.json", "margins.json", "retrieval_only.json",
}
NUMERIC = {"step", "loss", "target_tokens", "lr", "grad_norm"}
SCORES = {"qid", "docid", "score", "tokens", "repaired", "capped", "seconds"}


def check_file(path):
    payload = path.read_text(encoding="utf-8")
    if re.search(r"(/public/home/|[A-Za-z]:\\+Users\\+|hf_[\w]{20,}|gh[pousr]_[\w]{20,})", payload):
        raise ValueError(f"Host path or private credential in {path.name}")
    if path.suffix == ".jsonl":
        keys = NUMERIC if path.name == "train.jsonl" else SCORES
        for line in payload.splitlines():
            row = json.loads(line)
            if not row or not set(row) <= keys or any(not isinstance(x, (int, float, bool))
                                                      for k, x in row.items() if k not in {"qid", "docid"}):
                raise ValueError(f"Unexpected field in {path.name}")
    elif path.suffix == ".json":
        json.loads(payload)
    elif path.suffix == ".csv":
        with path.open(encoding="utf-8", newline="") as f:
            if set(next(csv.reader(f))) & {"text", "query", "prompt", "response", "passage"}:
                raise ValueError("Text column in report")


def collect(root, output, name):
    if not re.fullmatch(r"\d\d-[\w-]+", name):
        raise ValueError("Expected numbered experiment directory")
    src = root / name
    if src.is_symlink() or not src.is_dir():
        raise FileNotFoundError(src)
    if name.startswith(("01-", "06-")):
        meta = json.loads((src / "telemetry.json").read_text())
        report = json.loads((src / "eval/summary.json").read_text())
        scores = (src / "scores.jsonl").read_bytes()
        actual = hashlib.sha256(scores).hexdigest()
        if (actual != meta["scores_sha256"] or actual != report["sha256"]["scores"]
                or len(scores.splitlines()) != meta["pairs"]):
            raise ValueError("Incomplete score cache or mismatched evaluation")
    if name.startswith("05-") and not json.loads((src / "metrics.json").read_text()).get("merged"):
        raise ValueError("Missing merge confirmation")
    paths = []
    for path in sorted(src.rglob("*")):
        rel = path.relative_to(src)
        if not path.is_file() or path.is_symlink() or {"adapter", "merged", "shards"} & set(rel.parts):
            continue
        if path.name not in SAFE:
            if not (str(rel) == "train.jsonl" and name.startswith("05-") or
                    str(rel) == "scores.jsonl" and name.startswith(("01-", "06-"))):
                continue
        check_file(path)
        paths.append(path)
    if not paths:
        raise ValueError(f"No reports in {name}")
    for path in paths:
        dst = output / path.relative_to(root)
        dst.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(path, dst)
    print(f"{name}: {len(paths)} report files")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("experiments", nargs="+")
    args = p.parse_args()
    for experiment in args.experiments:
        collect(args.results, args.out_dir, experiment)
