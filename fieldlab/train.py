"""Paired LoRA experiments. All objectives share the same examples, steps and token batches."""

import argparse
from pathlib import Path
import random
from time import monotonic

import torch
from .decoder import answer_rows, checkpoint, collate, load, margins, parity, tokenize
from .io import OUT, digest, fingerprint, read, require, write
from .objectives import group_loss

SEEDS = (42, 137, 2026)
OBJECTIVES = ("point", "softmax", "masked")
LAYERS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
MICRO, ACCUMULATE, CAP = 8, 4, 256
LR = 4e-5


def dataset(root):
    data = root / "data/qqp"
    audit, rows = read(data / "audit.json"), read(data / "groups.json.gz")
    require(fingerprint(rows) == audit["groups_sha256"], "QQP group fingerprint mismatch")
    return rows, audit


def prepare(tok, rows, *, source=True):
    size, pos, pairs = [], [], []
    for group in rows:
        docs = group["positive"] + group["negative"]
        pairs += [(group["query"], d) for d in docs]
        size.append(len(docs))
        pos.append(len(group["positive"]))
    encoded, clipped = tokenize(tok, pairs, CAP, source=source)
    groups = []
    cursor = 0
    for k, n in zip(pos, size, strict=True):
        groups.append((encoded[cursor : cursor + n], k))
        cursor += n
    require(cursor == len(pairs), "Lost training pairs")
    return groups, dict(
        pairs=cursor,
        clipped=clipped,
        tokens=sum(map(len, encoded)),
        sequences_sha256=fingerprint(encoded),
    )


def plan(groups, seed, bucket=True):
    """Length bucketing controls padding. Shuffle within buckets and across optimizer steps."""
    rng = random.Random(seed)
    step = MICRO * ACCUMULATE
    order = list(range(len(groups)))
    rng.shuffle(order)
    if bucket:
        order.sort(key=lambda i: max(map(len, groups[i][0])))
    steps = [order[i : i + step] for i in range(0, len(order), step)]
    for batch in steps:
        rng.shuffle(batch)
    rng.shuffle(steps)
    return steps


def build_lora(base, rank=8):
    from peft import LoraConfig, get_peft_model

    config = LoraConfig(
        task_type="CAUSAL_LM",
        target_modules=list(LAYERS),
        r=rank,
        lora_alpha=2 * rank,
        lora_dropout=0.05,
        bias="none",
    )
    wrapped = get_peft_model(base, config)
    params = [(name, v) for name, v in wrapped.named_parameters() if v.requires_grad]
    require(
        params and all("lora_" in name and v.dtype == torch.float32 for name, v in params),
        "Expected only FP32 adapter parameters",
    )
    return wrapped, [v for _, v in params]


def train(root, kind, seed, limit=None, source="qqp", *, unclipped=False, rank=8):
    import transformers
    import peft
    from transformers import get_cosine_schedule_with_warmup

    transformers.set_seed(seed)
    name = kind if source == "qqp" else source
    require(not unclipped or (source == "qqp" and kind in ("point", "masked")), "Invalid ablation")
    require(
        rank == 8 or (rank == 4 and source == "qqp" and kind == "masked" and not unclipped),
        "Invalid rank control",
    )
    if rank == 4:
        name = "fit"
    destination = "smoke" if limit else "models"
    if rank == 4:
        destination = "rank-control/" + destination
    if unclipped:
        destination = "clip-control/" + destination
    out = root / OUT / destination / f"{name}-{seed}"
    require(not (out / "run.json").exists(), f"Already trained: {out.name}")
    out.mkdir(exist_ok=True, parents=True)
    if source == "qqp":
        rows, audit = dataset(root)
    else:
        from .mine import training

        require(kind == "masked", "Mining arms use a fixed ranking loss")
        rows, audit = training(root, source)
    tok, base = load(checkpoint(root))
    groups, usage = prepare(tok, rows[:limit], source=source == "qqp")
    # Mining controls have different passage lengths. Keep their anchor order paired.
    schedule = plan(groups, seed, bucket=source == "qqp")
    head = answer_rows(base)
    pad = tok.pad_token_id
    probe = [x[0][0] for x in groups[:8]]
    check = parity(base, head, *collate(probe, pad, base.device))
    wrapped, trainable = build_lora(base, rank=rank)
    optimizer = torch.optim.AdamW(trainable, lr=LR, weight_decay=0.01, fused=True)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, max(1, round(0.06 * len(schedule))), len(schedule)
    )
    config = dict(
        kind=kind,
        source=source,
        seed=seed,
        rank=rank,
        alpha=2 * rank,
        dropout=0.05,
        layers=LAYERS,
        learning_rate=LR,
        groups=len(groups),
        effective_groups=MICRO * ACCUMULATE,
        epochs=1,
        steps=len(schedule),
        training_sha256=audit["groups_sha256"],
        order_sha256=fingerprint(schedule),
        trainable=sum(v.numel() for v in trainable),
        total=sum(p.numel() for p in wrapped.parameters()),
        device=torch.cuda.get_device_name(),
        torch=torch.__version__,
        peft=peft.__version__,
        transformers=transformers.__version__,
        parity=check,
        **usage,
    )
    print(config, flush=True)
    wrapped.train()
    torch.cuda.reset_peak_memory_stats()
    curves, slots, seen = [], 0, 0
    start = monotonic()
    for step, batch in enumerate(schedule, 1):
        optimizer.zero_grad(set_to_none=True)
        stats = []
        for begin in range(0, len(batch), MICRO):
            items = [groups[i] for i in batch[begin : begin + MICRO]]
            sizes = [len(x) for x, _ in items]
            count = [k for _, k in items]
            ids, last = collate([r for docs, _ in items for r in docs], pad, base.device)
            slots += ids.numel()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                # PEFT instruments decoder layers in place. Do not autocast the 2-row readout.
                hidden = base.model(input_ids=ids, use_cache=False).last_hidden_state
            x = hidden[torch.arange(len(ids), device=ids.device), last]
            logits = torch.nn.functional.linear(x.float(), head)
            value = logits[:, 1] - logits[:, 0]
            losses = group_loss(value, sizes, count, kind)
            (losses.sum() / len(batch)).backward()
            stats.append(losses.detach())
        cap = float("inf") if unclipped else 1.0
        grad = torch.nn.utils.clip_grad_norm_(trainable, cap, error_if_nonfinite=True)
        lr = optimizer.param_groups[0]["lr"]
        optimizer.step()
        scheduler.step()
        loss = torch.cat(stats).mean().item()
        seen += len(batch)
        curves.append(dict(step=step, seen=seen, loss=loss, grad_norm=float(grad), learning_rate=lr))
        if step % 20 == 0 or step in (1, len(schedule)):
            print(kind, seed, curves[-1], round(monotonic() - start, 2), flush=True)
    torch.cuda.synchronize()
    elapsed = monotonic() - start
    require(seen == len(groups) and any(r["grad_norm"] > 0 for r in curves), "No optimizer progress")
    wrapped.eval()
    with torch.inference_mode():
        with_adapter = margins(base, head, *collate(probe, pad, base.device))
        with wrapped.disable_adapter():
            before = margins(base, head, *collate(probe, pad, base.device))
        difference = float((with_adapter - before).abs().mean())
    require(difference > 0, "No change in scores")
    wrapped.save_pretrained(out, safe_serialization=True, save_embedding_layers=False)
    summary = dict(
        **config,
        seconds=elapsed,
        slots=slots,
        peak_allocated=torch.cuda.max_memory_allocated(),
        adapter_sha256=digest(out / "adapter_model.safetensors"),
        probe_mean_shift=difference,
    )
    if unclipped:
        summary["clip_norm"] = None
    write(out / "curve.json", curves)
    write(out / "run.json", summary)
    print(
        "Finished", kind, seed, "elapsed", round(elapsed, 2), "mean absolute logit change", difference
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=OBJECTIVES)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--source", choices=["qqp", "random", "mined", "screened", "matched"], default="qqp")
    a = p.parse_args()
    train(a.root, a.kind, a.seed, 96 if a.smoke else None, source=a.source)
