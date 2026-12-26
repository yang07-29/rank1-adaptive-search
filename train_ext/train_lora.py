"""Offline single-GPU LoRA smoke run for paired data from prepare.py."""

import argparse
import itertools
import json
import math
import os
import random
import time
from pathlib import Path

if __package__:
    from .prepare import file_hash, parse, records, save_json
else:
    from prepare import file_hash, parse, records, save_json


TAGS = ["<think>", "</think>"]


def encode(tok, text):
    return tok.encode(text, add_special_tokens=False)


def label_ids(tok):
    labels = [encode(tok, " " + ans) for ans in ("false", "true")]
    if any(len(x) != 1 for x in labels) or labels[0] == labels[1]:
        raise ValueError("Expected distinct single tokens for ' false' and ' true'")
    return [x[0] for x in labels]


def load_pairs(root, split, mode, tok, limit):
    """Identical sample filters for both runs. Never shorten a supervised target."""
    examples, dropped = [], 0
    long_rows = records(root / f"reasoning_{split}.jsonl")
    short_rows = records(root / f"label_{split}.jsonl")
    for a, b in itertools.zip_longest(long_rows, short_rows):
        if a is None or b is None or a["instruction"] != b["instruction"] or a["input"] != b["input"]:
            raise ValueError(f"Mismatched input pairs in {split}")
        if b["output"] != " " + parse(a)[2]:
            raise ValueError(f"Mismatched relevance labels in {split}")
        prompt = encode(tok, a["instruction"] + "\n" + a["input"])
        reasoning = encode(tok, a["output"]) + [tok.eos_token_id]
        label = encode(tok, b["output"]) + [tok.eos_token_id]
        if reasoning[-2] != label[0]:
            raise ValueError("Reasoning target must end in the same space-prefixed answer token")
        if len(prompt) + len(reasoning) > limit:
            dropped += 1
            continue
        examples.append((prompt, reasoning if mode == "reasoning" else label))
    if not examples:
        raise ValueError(f"No usable {split} examples. Check --max-length.")
    return examples, dropped


def collate(examples, pad, device):
    """Left-pad to align target ends. Only the last T logits are needed for T target tokens."""
    import torch
    width = max(len(p) + len(y) - 1 for p, y in examples)
    keep = max(len(y) for _, y in examples)
    ids, masks, labels = [], [], []
    for p, target in examples:
        # Each next-token label aligns with its predecessor, including the last prompt token.
        seq = p + target[:-1]
        gap = width - len(seq)
        ids.append([pad] * gap + seq)
        masks.append([0] * gap + [1] * len(seq))
        labels.append([-100] * (keep - len(target)) + target)
    ids, masks, labels = (torch.tensor(x, device=device, dtype=torch.long) for x in (ids, masks, labels))
    return {"input_ids": ids, "attention_mask": masks,
            "position_ids": (masks.cumsum(-1) - 1).clamp_min(0), "logits_to_keep": keep}, labels


def microbatch(model, rows, pad, device, choices=None):
    import torch.nn.functional as F
    x, y = collate(rows, pad, device)
    logits = model(**x, use_cache=False).logits
    loss = F.cross_entropy(logits.float().flatten(0, 1), y.flatten(), ignore_index=-100, reduction="sum")
    correct = None
    if choices is not None:
        # Label examples have one answer token followed by EOS. No gold reasoning is used.
        predicted = logits[:, 0, choices].argmax(-1)
        correct = (predicted == (y[:, 0] == choices[1]).long()).sum()
    return loss, correct


def evaluate(model, rows, batch, pad, device, choices):
    import torch
    model.eval()
    tokens = sum(len(y) for _, y in rows)
    total = correct = 0
    with torch.no_grad():
        for i in range(0, len(rows), batch):
            loss, hits = microbatch(model, rows[i:i + batch], pad, device, choices)
            total += float(loss)
            if hits is not None:
                correct += int(hits)
    out = {"loss": total / tokens, "target_tokens": tokens}
    if not math.isfinite(out["loss"]):
        raise FloatingPointError("Non-finite development loss")
    if choices is not None:
        out["binary_accuracy"] = correct / len(rows)
    return out


def setup_model(base, tok, device, rank):
    """Qwen2.5 may already have spare embedding rows. Do not shrink its padded vocabulary."""
    import torch
    from peft import LoraConfig, get_peft_model

    init_words = [encode(tok, "think"), encode(tok, "end")]
    original = tok.get_vocab()
    tok.add_special_tokens({"additional_special_tokens": TAGS}, replace_additional_special_tokens=False)
    tag_ids = [tok.convert_tokens_to_ids(t) for t in TAGS]
    if len(set(tag_ids)) != 2 or any(encode(tok, t) != [i] for t, i in zip(TAGS, tag_ids)):
        raise ValueError("Failed to register distinct reasoning tokens")
    if len(tok) > base.get_input_embeddings().weight.shape[0]:
        base.resize_token_embeddings(len(tok), mean_resizing=False)
    tied = base.config.tie_word_embeddings
    layers = [base.get_input_embeddings()] + ([] if tied else [base.get_output_embeddings()])
    with torch.no_grad():
        for layer in layers:
            for tag, idx, source in zip(TAGS, tag_ids, init_words):
                if tag not in original:
                    layer.weight[idx].copy_(layer.weight[source].float().mean(0).to(layer.weight.dtype))
    # PEFT ties the output wrapper automatically when the base shares its input/output table.
    token_map = tag_ids if tied else {"embed_tokens": tag_ids, "lm_head": tag_ids}
    cfg = LoraConfig(task_type="CAUSAL_LM", r=rank, lora_alpha=2 * rank, lora_dropout=0.,
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                     "gate_proj", "up_proj", "down_proj"],
                     trainable_token_indices=token_map)
    model = get_peft_model(base, cfg).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    updates = [p for n, p in model.named_parameters() if "trainable_tokens_delta" in n and p.requires_grad]
    if len(updates) != len(layers):
        raise RuntimeError("Check PEFT trainable tokens and tied embeddings")
    for p in trainable:
        p.data = p.data.float()
    return model, trainable, updates


def shuffled(rows, seed):
    rng = random.Random(seed)
    order = list(range(len(rows)))
    while True:
        rng.shuffle(order)
        for i in order:
            yield rows[i]


def train(args):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["USE_TF"] = "0"
    os.environ["USE_FLAX"] = "0"
    import torch
    import peft
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    if min(args.steps, args.batch_size, args.accumulation, args.max_length, args.rank) < 1 or args.lr <= 0:
        raise ValueError("Positive training arguments required")
    if not args.model.is_dir():
        raise FileNotFoundError(f"Expected a local model directory: {args.model}")
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise FileExistsError("Choose an empty --out-dir for each run")
    if not args.cpu and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        raise RuntimeError("A BF16 GPU is required. --cpu is intended for tiny offline tests only.")
    transformers.set_seed(args.seed)
    device, dtype = ("cpu", torch.float32) if args.cpu else ("cuda:0", torch.bfloat16)
    if not args.cpu:
        torch.cuda.reset_peak_memory_stats()
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if tok.eos_token_id is None:
        raise ValueError("Missing EOS token")
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    choices = label_ids(tok) if args.mode == "label" else None
    base = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True, dtype=dtype,
                                               attn_implementation="sdpa")
    model, params, updates = setup_model(base, tok, device, args.rank)
    initial = [p.detach().clone() for p in updates]
    train_rows, skipped_train = load_pairs(args.data_dir, "train", args.mode, tok, args.max_length)
    dev_rows, skipped_dev = load_pairs(args.data_dir, "dev", args.mode, tok, args.max_length)
    info = {
        "mode": args.mode, "model": args.model.name, "seed": args.seed, "rank": args.rank, "lr": args.lr,
        "steps": args.steps, "batch_size": args.batch_size, "accumulation": args.accumulation,
        "max_length": args.max_length, "dtype": str(dtype), "torch": torch.__version__,
        "transformers": transformers.__version__, "peft": peft.__version__,
        "train_pairs": len(train_rows), "dev_pairs": len(dev_rows),
        "dropped_train": skipped_train, "dropped_dev": skipped_dev,
        "trainable_parameters": sum(p.numel() for p in params),
        "manifest_sha256": file_hash(args.data_dir / "manifest.json"),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    info["dev_before"] = evaluate(model, dev_rows, args.batch_size, pad, device, choices)
    print(json.dumps(info), flush=True)
    model.train()
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.)
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(args.steps * 0.05), args.steps)
    stream = shuffled(train_rows, args.seed)
    global_batch = args.batch_size * args.accumulation
    seen_tokens = 0
    start = time.perf_counter()
    with (args.out_dir / "train.jsonl").open("w", encoding="utf-8") as log:
        for step in range(1, args.steps + 1):
            group = list(itertools.islice(stream, global_batch))
            count = sum(len(y) for _, y in group)
            seen_tokens += count
            optimizer.zero_grad(set_to_none=True)
            total = 0
            for j in range(0, global_batch, args.batch_size):
                loss, _ = microbatch(model, group[j:j + args.batch_size], pad, device)
                (loss / count).backward()
                total = total + loss.detach()
                del loss
            norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            lr = optimizer.param_groups[0]["lr"]
            optimizer.step()
            scheduler.step()
            item = {"step": step, "loss": float(total) / count, "target_tokens": count,
                    "lr": lr, "grad_norm": float(norm)}
            print(json.dumps(item), file=log, flush=True)
            if step == 1 or step % 10 == 0 or step == args.steps:
                print(json.dumps(item), flush=True)
    if not args.cpu:
        torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    info.update({"seconds_training": seconds, "pairs_seen": global_batch * args.steps,
                 "target_tokens": seen_tokens, "target_tokens_per_second": seen_tokens / seconds,
                 "tag_delta_norm": [float((p.detach() - q).norm()) for p, q in zip(updates, initial)],
                 "peak_gpu_bytes": 0 if args.cpu else torch.cuda.max_memory_allocated()})
    info["dev_after"] = evaluate(model, dev_rows, args.batch_size, pad, device, choices)
    adapter = args.out_dir / "adapter"
    model.save_pretrained(adapter, save_embedding_layers=False, safe_serialization=True)
    tok.save_pretrained(adapter)
    save_json(args.out_dir / "metrics.json", info)
    if args.merge:
        full = model.merge_and_unload(safe_merge=True)
        full.tie_weights()
        full.save_pretrained(args.out_dir / "merged", safe_serialization=True)
        tok.save_pretrained(args.out_dir / "merged")
        info["merged"] = True
        save_json(args.out_dir / "metrics.json", info)
    print(json.dumps(info), flush=True)
    return info


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data-dir", "model", "out-dir"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--mode", required=True, choices=("label", "reasoning"))
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--accumulation", type=int, default=8)
    p.add_argument("--steps", type=int, default=64)
    p.add_argument("--max-length", type=int, default=1536)
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--merge", action="store_true", help="Also export a standalone model in merged/")
    p.add_argument("--cpu", action="store_true", help="FP32 for tiny tests")
    return p


if __name__ == "__main__":
    train(parser().parse_args())
