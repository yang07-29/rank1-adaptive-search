"""Continue the chosen LoRA on paired intentions. Training never opens the target test file."""

import argparse
import gc
from pathlib import Path
from time import monotonic

import torch
from torch.nn import functional as F

from . import contrast_data as data
from .contrast_math import paired, step, vector
from .decoder import answer_rows, checkpoint, collate, load
from .io import OUT, digest, fingerprint, read, require, write
from .mine import training as old_data
from .train import prepare

LR, DECAY, MICRO = 2.0e-5, 0.01, 4


def source_proof():
    folder = Path(__file__).parent
    return {
        name: digest(folder / (name + ".py"))
        for name in (
            "contrast_data",
            "contrast_math",
            "contrast_train",
            "decoder",
            "io",
            "train",
            "mine",
        )
    }


def model(root, adapter, expected, *, trainable):
    from peft import PeftModel

    require(digest(adapter / "adapter_model.safetensors") == expected, "Wrong starting adapter")
    tok, base = load(checkpoint(root))
    wrapped = PeftModel.from_pretrained(
        base, adapter, is_trainable=trainable, local_files_only=True
    )
    return tok, wrapped, answer_rows(wrapped.get_base_model())


def memory(root, tok):
    rows, audit = old_data(root, "screened")
    prior = data.previous(root)
    meta = read(prior / "training.json")[data.DEPLOYED]
    require(audit["groups_sha256"] == meta["training_sha256"], "Memory source differs")
    groups, tokens = prepare(tok, rows, source=False)
    require(
        len(groups) == 4096
        and tokens["sequences_sha256"] == meta["sequences_sha256"]
        and all(len(g) == 3 and positives == 1 for g, positives in groups),
        "Replay mismatch",
    )
    return [g for g, _ in groups], tokens["sequences_sha256"]


def training_inputs(root, tok):
    source, counts = data.training(root)
    current = data.encode(tok, source)
    old, old_sha = memory(root, tok)
    proof = dict(
        training=fingerprint(source),
        filtered=counts,
        replay=old_sha,
        tokens_sha256=fingerprint(current),
        longest=max(len(row) for g in current for row in g),
    )
    return current, old, proof


def backward(base, head, params, groups, pad, arm):
    """Accumulate a mean over groups, including the short last optimizer step."""
    for p in params:
        p.grad = None
    terms, slots, valid = [], 0, 0
    for i in range(0, len(groups), MICRO):
        rows = [tokens for unit in groups[i : i + MICRO] for tokens in unit]
        ids, last = collate(rows, pad, head.device)
        valid += sum(map(len, rows))
        slots += ids.numel()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=head.is_cuda):
            hidden = base.model(input_ids=ids, use_cache=False).last_hidden_state
        x = hidden[torch.arange(len(ids), device=ids.device), last]
        logits = F.linear(x.float(), head)
        margins = logits[:, 1] - logits[:, 0]
        if arm == "memory":
            z = margins.reshape(-1, 3)
            losses = F.softplus(torch.logsumexp(z[:, 1:], dim=1) - z[:, 0])
        else:
            losses = paired(margins, arm)
        (losses.sum() / len(groups)).backward()
        terms.append(losses.detach())
    return vector(params, gradients=True), dict(
        loss=torch.cat(terms).mean().item(), slots=slots, tokens=valid
    )


def update(base, head, params, optimizer, current, replay, pad, arm):
    new, nstats = backward(base, head, params, current, pad, arm)
    # Replay consumes no draws from the next target microbatch's dropout stream.
    with torch.random.fork_rng(devices=[head.device] if head.is_cuda else []):
        old, ostats = backward(base, head, params, replay, pad, "memory")
    check = step(params, optimizer, new, old, arm)
    return dict(task=nstats, replay=ostats, lr=optimizer.param_groups[0]["lr"], **check)


def train(root, name, cache, *, smoke=False):
    import peft
    import transformers

    where = root / data.RUN / ("smoke" if smoke else "models") / name
    where.mkdir(exist_ok=True, parents=True)
    history = where / "run.json"
    if history.exists():
        audit = read(history)
        require(
            audit["sources"] == source_proof()
            and audit["adapter"] == digest(where / "adapter_model.safetensors")
            and audit["curve"] == digest(where / "curve.json"),
            "Resume check failed",
        )
        print("Already complete", name, flush=True)
        return
    parent = read(data.previous(root) / "training.json")[data.DEPLOYED]
    arm, seed = name.split("-")
    seed = int(seed)
    transformers.set_seed(seed)
    path = root / OUT / "models" / data.DEPLOYED
    tok, wrapped, head = model(root, path, parent["adapter_sha256"], trainable=True)
    if not cache:
        cache.extend(training_inputs(root, tok))
    current, old, proof = cache
    base = wrapped.get_base_model()
    params = [v for _, v in wrapped.named_parameters() if v.requires_grad]
    require(
        sum(p.numel() for p in params) == parent["trainable"] == 9232384
        and all(p.dtype == torch.float32 for p in params),
        "Trainable set changed",
    )
    batches = data.schedule(len(current), len(old), seed)
    if smoke:
        batches = batches[:2]
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=DECAY, fused=True)
    scheduler = transformers.get_cosine_schedule_with_warmup(
        optimizer, max(1, round(len(batches) * 0.06)), len(batches)
    )
    torch.cuda.reset_peak_memory_stats()
    wrapped.train()
    # Set the seed again AFTER tokenization/adapter load so caching changes no randomness.
    transformers.set_seed(seed)
    rows, seen = [], 0
    start = monotonic()
    print("Start", name, proof, len(batches), flush=True)
    for i, (indices, anchors) in enumerate(batches, 1):
        stats = update(
            base,
            head,
            params,
            optimizer,
            [current[j] for j in indices],
            [old[j] for j in anchors],
            tok.pad_token_id,
            arm,
        )
        scheduler.step()
        seen += len(indices)
        rows.append(dict(i=i, seen=seen, **stats))
        if i in (1, len(batches)) or i % 20 == 0:
            print(
                name,
                i,
                seen,
                "task",
                round(stats["task"]["loss"], 5),
                "replay",
                round(stats["replay"]["loss"], 5),
                "pred",
                stats["proposal"],
                "stored",
                stats["stored"],
                round(monotonic() - start, 2),
                flush=True,
            )
    torch.cuda.synchronize()
    seconds = monotonic() - start
    require(smoke or seen == data.EPOCHS * len(current), "Skipped groups")
    require(any(r["stored_norm"] > 0 for r in rows), "No update")
    wrapped.save_pretrained(where, safe_serialization=True, save_embedding_layers=False)
    write(where / "curve.json", rows)
    write(
        history,
        dict(
            arm=arm,
            seed=seed,
            parent=parent["adapter_sha256"],
            training=proof,
            order=fingerprint(batches),
            groups=seen,
            memory_groups=len(batches) * data.REPLAY,
            steps=len(batches),
            rate=LR,
            decay=DECAY,
            seconds=seconds,
            trainable=sum(p.numel() for p in params),
            device=torch.cuda.get_device_name(),
            peak=torch.cuda.max_memory_allocated(),
            sources=source_proof(),
            torch=torch.__version__,
            transformers=transformers.__version__,
            peft=peft.__version__,
            curve=digest(where / "curve.json"),
            adapter=digest(where / "adapter_model.safetensors"),
        ),
    )


def run(root, smoke):
    cache = []
    for name in ["step-42"] if smoke else data.NAMES[1:]:
        train(root, name, cache, smoke=smoke)
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    run(args.root, args.smoke)
