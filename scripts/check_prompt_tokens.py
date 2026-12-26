"""Compare the original Qwen tokenizer plus the two training tags against the merged model."""
import hashlib
import sys
from pathlib import Path
from transformers import AutoTokenizer

from run_rank1 import read_json, select, digest, load_source, load_texts, atomic_json

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train_ext"))
from train_lora import TAGS, label_ids
from score_labels import prompt


def main(root):
    base = root / "models/Qwen2.5-1.5B"
    merged = root / "results/05-standard-label/merged"
    inputs = AutoTokenizer.from_pretrained(base, local_files_only=True)
    inputs.add_special_tokens({"additional_special_tokens": TAGS}, replace_additional_special_tokens=False)
    deployed = AutoTokenizer.from_pretrained(merged, local_files_only=True)
    if label_ids(inputs) != label_ids(deployed):
        raise ValueError("Different true/false token IDs")
    cls, get_prompt = load_source(root / "upstream/rank1", "transformers")
    report = {"base": digest(base / "tokenizer.json"), "merged": digest(merged / "tokenizer.json"),
              "answer_ids": label_ids(inputs), "datasets": {}}
    for key, name, expected in [("scifact", "SciFact", 6000), ("fiqa", "FiQA2018", 12960)]:
        path = root / f"results/02-{key}-hybrid/rrf.json"
        pairs = select(read_json(path), 20)
        if len(pairs) != expected:
            raise ValueError("Incomplete run")
        data = root / "data" / key
        queries = load_texts(data / "queries.jsonl", {q for q, _ in pairs})
        docs = load_texts(data / "corpus.jsonl", {d for _, d in pairs}, True)
        lengths = []
        for i in range(0, len(pairs), 64):
            texts = [prompt(cls, get_prompt(name), queries[q], docs[d]) for q, d in pairs[i:i+64]]
            a = inputs(texts, add_special_tokens=False)["input_ids"]
            b = deployed(texts, add_special_tokens=False)["input_ids"]
            if a != b:
                raise ValueError(f"{key}: inconsistent token IDs in batch starting at {i}")
            lengths.extend(map(len, a))
        report["datasets"][key] = {"pairs": len(lengths), "tokens": sum(lengths), "maximum": max(lengths),
                                   "run": digest(path), "mismatches": 0,
                                   "task_sha256": hashlib.sha256(get_prompt(name).encode()).hexdigest()}
        print(name, report["datasets"][key], flush=True)
    out = root / "results/10-prompt-audit"
    out.mkdir(exist_ok=True)
    atomic_json(out / "summary.json", report)


if __name__ == "__main__":
    main(Path.cwd())
