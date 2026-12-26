"""Prepare paired Rank1 SFT runs. Offline, Python 3.10+, standard library only."""

import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


INSTRUCTION = "Determine if the following passage is relevant to the query. Answer only with 'true' or 'false'."
RESULT = re.compile(r"<think>(.+?)</think>\s+(true|false)", re.DOTALL)
STOPWORDS = set("a an the is are of what where when why how do does can in on at to for and or".split())


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def digest(*parts):
    data = json.dumps(parts, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def file_hash(path):
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest()


def records(path):
    """The official train.json is a pretty-printed array. Also accept local JSONL."""
    with path.open(encoding="utf-8-sig") as f:
        if path.suffix.lower() == ".jsonl":
            for line in f:
                if line.strip():
                    yield json.loads(line)
            return
        # Decode one object at a time instead of holding the 688 MB array twice.
        decoder, ws = json.JSONDecoder(), re.compile(r"\s*")
        buf, pos, state, eof = "", 0, "start", False
        while True:
            pos = ws.match(buf, pos).end()
            if pos == len(buf):
                if eof:
                    if state == "end":
                        return
                    raise ValueError("Incomplete JSON array")
                buf, pos = f.read(1 << 20), 0
                eof = not buf
                continue
            c = buf[pos]
            if state == "start" and c == "[":
                state = "first"
            elif state in ("first", "comma") and c == "]":
                state = "end"
            elif state == "comma" and c == ",":
                state = "next"
            elif state in ("first", "next") and c == "{":
                try:
                    row, pos = decoder.raw_decode(buf, pos)
                except json.JSONDecodeError:
                    if eof or len(buf) - pos > (8 << 20):
                        raise
                    more = f.read(1 << 20)
                    buf, pos, eof = buf[pos:] + more, 0, not more
                    continue
                yield row
                state = "comma"
                continue
            else:
                raise ValueError("Expected an array of JSON objects or use a .jsonl file")
            pos += 1


def excluded_queries(paths):
    """Read query texts only. Never use relevance judgments for training."""
    blocked = set()
    for path in paths:
        if path.suffix.lower() == ".jsonl":
            data = records(path)
        elif path.suffix.lower() == ".json":
            data = json.loads(path.read_text(encoding="utf-8-sig"))
            if isinstance(data, dict):
                data = data.get("queries", data)
            if isinstance(data, dict):
                data = data.values()
        else:
            data = path.read_text(encoding="utf-8-sig").splitlines()
        count = 0
        for item in data:
            q = item.get("text", item.get("query")) if isinstance(item, dict) else item
            if not isinstance(q, str):
                raise ValueError(f"Expected query texts in {path.name}")
            if normalize(q):
                blocked.add(normalize(q))
                count += 1
        if not count:
            raise ValueError(f"Empty exclusion file: {path.name}")
    return blocked


def difficulty(query, passage):
    """Lexical proxy for a difficult *labeled* negative, with no learned statistics."""
    q = set(re.findall(r"\w+", query)) - STOPWORDS
    p = set(re.findall(r"\w+", passage)) - STOPWORDS
    return 2 * len(q & p) / max(1, len(q) + len(p))


@dataclass(slots=True)
class Example:
    query_id: str
    label: str
    order: str
    row_hash: str
    row_number: int
    hardness: float


def parse(row):
    if not isinstance(row, dict) or row.get("instruction", "").strip() != INSTRUCTION:
        raise ValueError("Missing or unexpected Rank1 instruction")
    text = row["input"].replace("\r\n", "\n").strip()
    query, delim, passage = text.partition("\nPassage:")
    query = normalize(query.removeprefix("Query:"))
    passage = normalize(passage)
    result = RESULT.fullmatch(row["output"].strip())
    if not (text.startswith("Query:") and delim and query and passage and result and result[1].strip()):
        raise ValueError("Invalid query, passage or reasoning target")
    return query, passage, result[2]


def collect(path, blocked, seed):
    counts, pairs, conflicts = Counter(), {}, set()
    for i, row in enumerate(records(path)):
        counts["read"] += 1
        try:
            q, p, label = parse(row)
        except (AttributeError, ValueError, KeyError, TypeError):
            counts["invalid"] += 1
            continue
        if q in blocked:
            counts["excluded"] += 1
            continue
        key = digest(q, p)
        if key in conflicts:
            counts["conflicting_rows"] += 1
            continue
        raw = digest(row["input"], row["output"])
        prev = pairs.get(key)
        if prev is not None:
            if prev.label != label:
                conflicts.add(key)
                del pairs[key]
                counts["conflicting_rows"] += 2
                continue
            counts["duplicates"] += 1
            if prev.row_hash <= raw:
                continue
        pairs[key] = Example(digest(seed, "split", q), label, digest(seed, "order", key),
                             raw, i, difficulty(q, p) if label == "false" else 0.0)
    if not pairs or counts["invalid"] > counts["read"] / 100:
        raise ValueError(f"Unusable input or >1% malformed rows: {dict(counts)}")
    counts["retained_pairs"] = len(pairs)
    counts["conflicting_pairs"] = len(conflicts)
    return pairs, counts


def select(pool, limit, hard_fraction=0.0):
    """Preserve the available class ratio, using the same positives across arms."""
    ordered = sorted(pool, key=lambda r: r.order)
    pos = [r for r in ordered if r.label == "true"]
    neg = [r for r in ordered if r.label == "false"]
    if not pos or not neg:
        raise ValueError("Each split needs both labels. Increase the input size or dev fraction.")
    if limit > len(ordered):
        raise ValueError(f"Requested {limit} pairs from {len(ordered)} available")
    if not limit or limit == len(ordered):
        if hard_fraction:
            raise ValueError("Hard-negative selection needs a train size below the available pool")
        return ordered
    k_pos = max(1, min(limit - 1, round(limit * len(pos) / len(ordered))))
    k_neg = limit - k_pos
    forced = round(k_neg * hard_fraction)
    if forced:
        hard = sorted(neg, key=lambda r: -r.hardness)[:forced]
        used = {r.order for r in hard}
        neg = hard + [r for r in neg if r.order not in used]
    return sorted(pos[:k_pos] + neg[:k_neg], key=lambda r: r.order)


def split(pairs, args):
    cutoff = int(args.dev_fraction * (1 << 64))
    train, dev = [], []
    for r in pairs.values():
        (dev if int(r.query_id[:16], 16) < cutoff else train).append(r)
    return {"train": select(train, args.train_size, args.hard_fraction),
            "dev": select(dev, args.dev_size)}


def config(args, mode):
    """Single-device Qwen recipe for LLaMA-Factory v0.9.3."""
    root = args.out_dir.resolve()
    model = Path(args.model)
    return {
        "model_name_or_path": str(model.resolve()) if model.exists() else args.model,
        "stage": "sft", "do_train": True, "do_eval": True,
        "finetuning_type": "lora", "lora_rank": 32, "lora_alpha": 64, "lora_target": "all",
        "dataset_dir": str(root), "dataset": f"{mode}_train", "eval_dataset": f"{mode}_dev",
        "template": "empty", "cutoff_len": 2500, "preprocessing_num_workers": 4,
        "output_dir": str(root / f"adapter_{mode}"), "overwrite_output_dir": False,
        "logging_steps": 5, "save_strategy": "steps", "save_steps": 250, "save_total_limit": 2,
        "per_device_train_batch_size": args.batch_size,
        "gradient_accumulation_steps": 128 // args.batch_size,
        "learning_rate": 0.0001, "num_train_epochs": 2.0, "max_steps": args.max_steps,
        "lr_scheduler_type": "cosine", "warmup_ratio": 0.05, "bf16": True,
        "add_special_tokens": "<think>,</think>", "resize_vocab": True,
        "per_device_eval_batch_size": 1, "eval_strategy": "epoch", "prediction_loss_only": True,
        "seed": args.seed, "report_to": "none",
    }


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def prepare(args):
    if not (0 < args.dev_fraction < 1 and 0 <= args.hard_fraction <= 1):
        raise ValueError("Use 0 < dev-fraction < 1 and 0 <= hard-fraction <= 1")
    if any(n < 0 or n == 1 for n in (args.train_size, args.dev_size)):
        raise ValueError("Sizes must be zero (all) or at least 2")
    if args.max_steps == 0 or args.max_steps < -1:
        raise ValueError("Use --max-steps -1 for two epochs or a positive step count")
    out = args.out_dir
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Choose a new or empty output directory: {out}")
    blocked = excluded_queries(args.exclude_queries)
    pairs, counts = collect(args.source, blocked, args.seed)
    groups = split(pairs, args)
    if {r.query_id for r in groups["train"]} & {r.query_id for r in groups["dev"]}:
        raise RuntimeError("A query leaked across train/dev")
    wanted = {r.row_number: r for group in groups.values() for r in group}
    # Retain only the sampled examples in memory on the second pass.
    chosen = {}
    for i, row in enumerate(records(args.source)):
        if i not in wanted:
            continue
        if digest(row["input"], row["output"]) != wanted[i].row_hash:
            raise RuntimeError("Training source changed between passes")
        chosen[i] = (row["input"].replace("\r\n", "\n").strip() + "\n", row["output"].strip())
    out.mkdir(parents=True, exist_ok=True)
    files, stats = {}, {}
    for name, group in groups.items():
        hardness = [r.hardness for r in group if r.label == "false"]
        stats[name] = {"pairs": len(group), "queries": len({r.query_id for r in group}),
                       "labels": dict(Counter(r.label for r in group)),
                       "pair_order_sha256": digest([r.order for r in group]),
                       "mean_negative_dice": sum(hardness) / len(hardness)}
        for mode in ("reasoning", "label"):
            key = f"{mode}_{name}"
            filename = f"{key}.jsonl"
            with (out / filename).open("w", encoding="utf-8", newline="\n") as f:
                for r in group:
                    text, response = chosen[r.row_number]
                    target = response if mode == "reasoning" else " " + r.label
                    f.write(json.dumps({"instruction": INSTRUCTION, "input": text, "output": target},
                                       ensure_ascii=False) + "\n")
            files[key] = {"file_name": filename, "formatting": "alpaca",
                          "columns": {"prompt": "instruction", "query": "input", "response": "output"}}
    save_json(out / "dataset_info.json", files)
    for mode in ("reasoning", "label"):
        # JSON scalar syntax also works in YAML. No PyYAML dependency for preparation.
        lines = [f"{k}: {json.dumps(v, ensure_ascii=False)}\n" for k, v in config(args, mode).items()]
        (out / f"{mode}.yaml").write_text("".join(lines), encoding="utf-8")
    manifest = {
        "source_sha256": file_hash(args.source), "excluded_queries": len(blocked),
        "excluded_set_sha256": digest(sorted(blocked)), "counts": dict(counts),
        "seed": args.seed, "dev_fraction": args.dev_fraction, "hard_fraction": args.hard_fraction,
        "query_overlap": 0, "splits": stats,
        "data_sha256": {key: file_hash(out / val["file_name"]) for key, val in files.items()},
    }
    save_json(out / "manifest.json", manifest)
    return manifest


def parser():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--source", type=Path, required=True)
    arg.add_argument("--exclude-queries", type=Path, action="append", required=True)
    arg.add_argument("--out-dir", type=Path, required=True)
    arg.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    arg.add_argument("--seed", type=int, default=12345)
    arg.add_argument("--dev-fraction", type=float, default=0.01)
    arg.add_argument("--train-size", type=int, default=10000, help="0 selects all training pairs")
    arg.add_argument("--dev-size", type=int, default=0, help="0 selects all development pairs")
    arg.add_argument("--hard-fraction", type=float, default=0.0, help="Fraction of negatives forced by Dice score")
    arg.add_argument("--batch-size", type=int, choices=(1, 2, 4, 8, 16), default=2)
    arg.add_argument("--max-steps", type=int, default=-1)
    return arg


if __name__ == "__main__":
    print(json.dumps(prepare(parser().parse_args()), indent=2))
