"""Replay FP32 writes on A100 and inspect a read-only alternative to each step.

Training inputs only. This module never reads forum relevance judgments,
NevIR test data or evaluation results. It does not save new checkpoints.
"""

import argparse
import gc
from pathlib import Path
from time import perf_counter

import torch

from . import contrast_data as data, contrast_train as train
from .contrast_math import step, vector
from .discrete_step import diagnose
from .io import OUT, digest, fingerprint, read, require, write


def compare_final(model, adapter):
    import peft
    from safetensors.torch import load_file

    other = load_file(adapter, device="cpu")
    here = peft.get_peft_model_state_dict(model, save_embedding_layers=False)
    require(
        len(other) == len(here) == 392 and other.keys() == here.keys(), "Wrong final tensor names"
    )
    mismatches = []
    for k, value in here.items():
        ref = other[k]
        require(ref.dtype == value.dtype and ref.shape == value.shape, "Wrong final layout")
        if not torch.equal(ref, value.detach().cpu()):
            mismatches.append(k)
    return dict(total=len(other), different=len(mismatches))


def observe(base, head, params, optimizer, current, old, pad):
    """Read the post-Adam proposal via a hook. The training update runs unchanged."""
    new, nstats = train.backward(base, head, params, current, pad, "step")
    with torch.random.fork_rng(devices=[head.device]):
        memory, ostats = train.backward(base, head, params, old, pad, "memory")
    before = vector(params, gradients=False)
    seen = []

    def capture(*_):
        seen.append(vector(params, gradients=False))

    hook = optimizer.register_step_post_hook(capture)
    try:
        stats = step(params, optimizer, new, memory, "step")
    finally:
        hook.remove()
    after = vector(params, gradients=False)
    require(len(seen) == 1, "Wrong number of AdamW proposals")
    note = diagnose(before, seen[0], memory, after)
    require(
        note["proposal"] == stats["proposal"]
        and note["stored"] == stats["stored"]
        and torch.equal(after, vector(params, gradients=False)),
        "Observer affected the training state",
    )
    return dict(task=nstats, replay=ostats, lr=optimizer.param_groups[0]["lr"], **stats), note


def trial(root, seed, cache):
    import transformers

    name = f"step-{seed}"
    folder = root / data.RUN / "models" / name
    run = read(folder / "run.json")
    adapter = folder / "adapter_model.safetensors"
    ref = read(folder / "curve.json")
    require(
        run["sources"] == train.source_proof()
        and digest(adapter) == run["adapter"]
        and fingerprint(ref) == run["curve"]
        and run["arm"] == "step"
        and run["seed"] == seed,
        "Wrong source checkpoint or training log",
    )
    transformers.set_seed(seed)
    tok, model, head = train.model(
        root, root / OUT / "models" / data.DEPLOYED, run["parent"], trainable=True
    )
    if not cache:
        cache.extend(train.training_inputs(root, tok))
    current, old, proof = cache
    params = [p for p in model.parameters() if p.requires_grad]
    base = model.get_base_model()
    batches = data.schedule(len(current), len(old), seed)
    require(
        proof == run["training"]
        and fingerprint(batches) == run["order"]
        and len(batches) == len(ref) == 120
        and sum(p.numel() for p in params) == run["trainable"]
        and all(p.dtype == torch.float32 for p in params),
        "Mismatched training replay",
    )
    optimizer = torch.optim.AdamW(params, lr=train.LR, weight_decay=train.DECAY, fused=True)
    scheduler = transformers.get_cosine_schedule_with_warmup(
        optimizer, max(1, round(len(batches) * 0.06)), len(batches)
    )
    model.train()
    transformers.set_seed(seed)
    new, ledger, different, seen = [], [], [], 0
    begin = perf_counter()
    for i, (indices, anchors) in enumerate(batches, 1):
        stats, note = observe(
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
        row = dict(i=i, seen=seen, **stats)
        if row != ref[i - 1]:
            different.append(i)
        new.append(row)
        ledger.append(note)
        if i == 1 or i % 20 == 0 or i >= 118:
            print(
                name,
                i,
                "mismatch",
                len(different),
                "projected",
                note["projected"],
                "written",
                note["stored"],
                "shadow",
                note["shadow"]["dot"],
                "seconds",
                round(perf_counter() - begin, 2),
                flush=True,
            )
    torch.cuda.synchronize()
    duration = perf_counter() - begin
    tensors = compare_final(model, adapter)
    return dict(
        original=run["curve"],
        adapter=run["adapter"],
        observed=fingerprint(new),
        different=different,
        tensors=tensors,
        diagnostics=ledger,
        seconds=duration,
    )


def run(root, dest):
    require(not dest.exists(), "Refuse to replace a diagnostic")
    runs, cache = {}, []
    for seed in data.SEEDS:
        path = dest.with_name(dest.name + f".{seed}.json.gz")
        require(not path.exists(), "Choose a fresh output prefix")
        record = trial(root, seed, cache)
        write(path, record)
        runs[f"step-{seed}"] = record
        print("Checked tensors", record["tensors"], flush=True)
        gc.collect()
        torch.cuda.empty_cache()
    write(
        dest,
        dict(
            versions=dict(torch=torch.__version__, device=torch.cuda.get_device_name()),
            sources={
                k: digest(Path(__file__).with_name(k + ".py"))
                for k in ("discrete_step", "update_replay")
            },
            training=train.source_proof(),
            runs=runs,
        ),
    )
    print("Unlabeled update replay", digest(dest), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    run(a.root, a.output)
