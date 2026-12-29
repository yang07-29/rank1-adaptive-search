"""Train the stored-parameter control in a separate folder, never replacing the reference.

The top-level row is the original step algorithm evaluated on the *current*
trajectory. The nested guard entry is the only state taken to the next step.
"""

import argparse
import gc
from pathlib import Path
from time import monotonic

import torch

from . import contrast_data as data, contrast_train as train
from .contrast_math import dot, install, step, vector
from .contrast_train import LR, DECAY, model, training_inputs
from .discrete_step import guard
from .io import OUT, digest, fingerprint, read, require, write


def source_proof():
    return {
        **train.source_proof(),
        **{
            k: digest(Path(__file__).with_name(k + ".py")) for k in ("discrete_step", "guard_train")
        },
    }


@torch.no_grad()
def guarded_step(params, optimizer, new, memory):
    before = vector(params, gradients=False)
    proposals = []

    def capture(*_):
        proposals.append(vector(params, gradients=False))

    hook = optimizer.register_step_post_hook(capture)
    try:
        stats = step(params, optimizer, new, memory, "step")
    finally:
        hook.remove()
    require(len(proposals) == 1, "Expected one AdamW proposal")
    adam = proposals[0]
    stored = vector(params, gradients=False)
    require(
        dot(stored - before, memory) == stats["stored"]
        and dot(adam - before, memory) == stats["proposal"],
        "Proposal mismatch",
    )
    if stats["stored"] > 0:
        target, note = guard(before, adam, memory)
        require(note["mode"] in {"search", "fallback"}, "Unexpected guard action")
        install(params, target, gradients=False)
    else:
        corrected = stats["proposal"] > 0
        note = dict(
            mode="projection" if corrected else "adam",
            dot=stats["stored"],
            extra=0,
            scale=stats["proposal"] / dot(memory, memory) if corrected else 0.0,
        )
        target = stored
    final = vector(params, gradients=False)
    v = final - before
    require(
        torch.equal(target, final) and dot(v, memory) == note["dot"] <= 0,
        "Failed stored-step readback",
    )
    note.update(
        changed=int((final != stored).sum().item()),
        distance=torch.linalg.vector_norm(final.double() - stored.double()).item(),
        moved=not torch.equal(before, final),
        norm=dot(v, v) ** 0.5,
    )
    return dict(**stats, guard=note)


def update(base, head, params, optimizer, current, replay, pad):
    new, nstats = train.backward(base, head, params, current, pad, "step")
    with torch.random.fork_rng(devices=[head.device] if head.is_cuda else []):
        old, ostats = train.backward(base, head, params, replay, pad, "memory")
    check = guarded_step(params, optimizer, new, old)
    return dict(task=nstats, replay=ostats, lr=optimizer.param_groups[0]["lr"], **check)


def trial(root, seed, cache):
    import peft
    import transformers

    name = f"guard-{seed}"
    where = root / data.RUN / "guard" / "models" / name
    original = root / data.RUN / "models" / f"step-{seed}"
    ref = read(original / "run.json")
    require(
        ref["sources"] == train.source_proof()
        and ref["seed"] == seed
        and ref["arm"] == "step"
        and digest(original / "curve.json") == ref["curve"]
        and digest(original / "adapter_model.safetensors") == ref["adapter"],
        "Reference trajectory changed",
    )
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
    require(ref["parent"] == parent["adapter_sha256"], "Different initialization")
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
    require(
        len(batches) == ref["steps"] == 120
        and fingerprint(batches) == ref["order"]
        and ref["training"] == proof
        and ref["rate"] == LR
        and ref["decay"] == DECAY,
        "Different schedule, inputs or optimizer",
    )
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
                "before guard",
                stats["stored"],
                "final",
                stats["guard"]["dot"],
                stats["guard"]["mode"],
                round(monotonic() - start, 2),
                flush=True,
            )
    torch.cuda.synchronize()
    seconds = monotonic() - start
    require(seen == data.EPOCHS * len(current), "Skipped groups")
    require(any(r["guard"]["moved"] for r in rows), "No update")
    wrapped.save_pretrained(where, safe_serialization=True, save_embedding_layers=False)
    write(where / "curve.json", rows)
    write(
        history,
        dict(
            arm="guard",
            reference=fingerprint(ref),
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


def run(root):
    cache = []
    for seed in data.SEEDS:
        trial(root, seed, cache)
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    run(p.parse_args().root)
