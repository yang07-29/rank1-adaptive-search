"""A second factor in the loss study. Matched input shapes, no new relevance labels."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from .io import GROUPS, OUT, digest, fingerprint, read, require, write

ARMS = tuple(f"{k}-{s}" for s in (42, 137, 2026) for k in ("point", "masked"))
MATCH = (
    "kind",
    "seed",
    "groups",
    "steps",
    "pairs",
    "training_sha256",
    "sequences_sha256",
    "order_sha256",
    "tokens",
    "slots",
    "trainable",
    "layers",
    "epochs",
    "rank",
    "alpha",
    "dropout",
    "effective_groups",
    "learning_rate",
    "torch",
    "peft",
    "transformers",
)
CHARGES = ("pairs", "tokens", "slots", "batches", "union_sha256")


def singular_values(a, b, scale):
    """Nonzero spectrum of scale * B @ A via a rank-by-rank core, in float64."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    require(
        a.ndim == b.ndim == 2
        and a.shape[0] == b.shape[1]
        and 0 < a.shape[0] <= min(a.shape[1], b.shape[0])
        and np.isfinite(a).all()
        and np.isfinite(b).all()
        and 0 < scale < np.inf,
        "Bad LoRA factors",
    )
    rb = np.linalg.qr(b, mode="r")
    ra = np.linalg.qr(a.T, mode="r")
    return np.linalg.svd(scale * rb @ ra.T, compute_uv=False)


def energy(values):
    s = np.asarray(values, dtype=float)
    require(
        s.ndim == 1 and len(s) and np.all(s >= 0) and np.all(np.diff(s) <= 0) and np.isfinite(s).all(),
        "Expected nonnegative sorted singular values",
    )
    mass = np.cumsum(s * s)
    if not mass[-1]:
        return {"norm": 0.0, "first": 0.0, "rank90": 0}
    return {
        "norm": float(np.sqrt(mass[-1])),
        "first": float(mass[0] / mass[-1]),
        "rank90": int(np.searchsorted(mass, 0.9 * mass[-1]) + 1),
    }


def spectrum(folder):
    from safetensors.numpy import load_file

    cfg = read(folder / "run.json")
    file = folder / "adapter_model.safetensors"
    require(digest(file) == cfg["adapter_sha256"], "Weights changed")
    weights = load_file(str(file))
    rows = {}
    for name, a in weights.items():
        if not name.endswith(".lora_A.weight"):
            continue
        b = weights[name.replace(".lora_A.", ".lora_B.")]
        short = name.split(".layers.")[1].split(".lora_A.")[0]
        require(short not in rows and a.shape[0] == cfg["rank"], "Unexpected rank or layer")
        rows[short] = singular_values(a, b, cfg["alpha"] / cfg["rank"]).tolist()
    require(len(weights) == 2 * len(rows) == 2 * 28 * len(cfg["layers"]), "Missing projections")
    return rows


def check_pair(original, counter, before, after):
    require(all(original[k] == counter[k] for k in MATCH), "Training controls have drifted")
    require(
        counter["clip_norm"] is None and "clip_norm" not in original, "Expected a clipping ablation"
    )
    require(len(before) == len(after) == original["steps"], "Wrong trajectory length")
    for i, (u, v) in enumerate(zip(before, after, strict=True), 1):
        require(
            u["step"] == v["step"] == i
            and u["seen"] == v["seen"]
            and u["learning_rate"] == v["learning_rate"],
            "Different schedule",
        )
        require(all(0 <= row[k] < np.inf for row in (u, v) for k in ("loss", "grad_norm")), "Diverged")
    require(before[-1]["seen"] == original["groups"], "Wrong final group count")
    return dict(
        first_loss_gap=abs(before[0]["loss"] - after[0]["loss"]),
        first_norm_gap=abs(before[0]["grad_norm"] - after[0]["grad_norm"]),
        above_one=[sum(s["grad_norm"] > 1 for s in seq) for seq in (before, after)],
    )


def load_adapter(root, artifact):
    from peft import PeftModel
    from .decoder import answer_rows, checkpoint, load

    require(
        digest(artifact / "adapter_model.safetensors") == read(artifact / "run.json")["adapter_sha256"],
        "Unmatched weights",
    )
    tok, base = load(checkpoint(root), "cuda")
    wrapped = PeftModel.from_pretrained(
        base, artifact, is_trainable=False, local_files_only=True
    ).eval()
    base = wrapped.get_base_model()
    return tok, base, answer_rows(base)


def predict(root, key, *, rank_study=False):
    import torch
    from .decoder import score
    from .predict import plan
    from .shared import align, aligned_tokens

    folder = root / OUT
    target = folder / ("rank-control" if rank_study else "clip-control")
    out = target / "scores" / key
    if (out / "run.json").exists():
        return
    started = perf_counter()
    tok, base, head = load_adapter(root, target / "models" / key)
    pools = ["pool", "joint"] if key.endswith("-42") else ["pool"]
    reference = key
    if rank_study:
        from .rank_trial import check_loaded
        from .manual import manual_scores

        check_loaded(base, target / "models" / key)
        manual_scores(root, "budget-" + key, "title", tok, base, head)
        reference = "masked-" + key.split("-")[-1]
    old = read(folder / "cost" / ("+".join(pools) + "-title-" + reference + ".json"))
    torch.cuda.reset_peak_memory_stats()
    runs = {}
    for g in GROUPS:
        plans = {p: plan(root, g, p) for p in pools}
        keys, mapping = align(plans)
        rows, _ = aligned_tokens(folder, g, "title", plans, mapping, len(keys))
        logits, bill = score(base, head, rows, tok.pad_token_id)
        bill["union_sha256"] = fingerprint(keys)
        require(all(bill[k] == old["forums"][g][k] for k in CHARGES), "Changed scoring layout")
        require(len(logits) == len(keys) and np.isfinite(logits).all(), "Invalid logits")
        table = {}
        for j, (q, docs) in enumerate(plans["pool"].items()):
            idx = mapping["pool"][10 * j : 10 * (j + 1)]
            table[q] = {
                "docs": docs,
                "scores": [logits[i] for i in idx],
                "tokens": [len(rows[i]) for i in idx],
            }
        dest = out / (g + ".json.gz")
        write(dest, table)
        runs[g] = dict(**bill, scores_sha256=digest(dest))
        print(key, g, len(logits), bill["seconds"], flush=True)
    write(
        out / "run.json",
        dict(
            arm=key,
            device=torch.cuda.get_device_name(),
            peak_bytes=torch.cuda.max_memory_allocated(),
            forums=runs,
            elapsed=perf_counter() - started,
        ),
    )


def launch(root):
    import gc
    import torch
    from .train import train

    folder = root / OUT
    for key in ARMS:
        artifact = folder / "clip-control" / "models" / key
        original = folder / "models" / key
        if not (artifact / "run.json").exists():
            kind, seed = key.split("-")
            train(root, kind, int(seed), unclipped=True)
            gc.collect()
            torch.cuda.empty_cache()
        stats = check_pair(
            read(original / "run.json"),
            read(artifact / "run.json"),
            read(original / "curve.json"),
            read(artifact / "curve.json"),
        )
        print(key, stats, flush=True)
        predict(root, key)
        gc.collect()
        torch.cuda.empty_cache()


def sources():
    return {
        name: digest(Path(__file__).with_name(name + ".py"))
        for name in ("clip_trial", "train", "objectives", "shared", "decoder", "predict", "policy")
    }


def freeze(root):
    from .policy import mix

    folder = root / OUT
    results = folder / "release"
    target = folder / "clip-control"
    require(not (results / "clip-frozen.json").exists(), "The trial is already frozen")
    original = read(results / "training.json")
    before = read(results / "curves.json.gz")
    meta = {}
    curves = {}
    factors = {}
    for key in ARMS:
        artifact = target / "models" / key
        model = read(artifact / "run.json")
        curves[key] = read(artifact / "curve.json")
        cost = read(target / "scores" / key / "run.json")
        paired = check_pair(original[key], model, before[key], curves[key])
        meta[key] = dict(training=model, inference=cost, diagnostics=paired)
        factors[key] = {"on": spectrum(folder / "models" / key), "off": spectrum(artifact)}
    split = read(results / "split.json")["groups"]
    details = {}
    order_keys = {}
    for g in GROUPS:
        evidence = read(results / "evidence" / (g + ".json.gz"))
        calls = split[g]["test"]
        details[g] = {}
        order_keys[g] = {}
        for key in ARMS:
            source = target / "scores" / key / (g + ".json.gz")
            require(
                digest(source) == meta[key]["inference"]["forums"][g]["scores_sha256"],
                "New evidence changed",
            )
            table = read(source)
            require(table.keys() == evidence.keys(), "Missing questions")
            for q, r in table.items():
                require(
                    r["docs"] == evidence[q]["orders"]["pool"][:10]
                    and r["tokens"] == evidence[q]["tokens"]["pool-title-qwen"],
                    "Different token lengths or order",
                )
            values = [table[q]["scores"] for q in calls]
            details[g][key] = values
            order_keys[g][key] = fingerprint(
                [mix(evidence[q]["orders"]["pool"], v, 1.0) for q, v in zip(calls, values, strict=True)]
            )
        print(g, len(calls), flush=True)
    files = {
        "clip-training.json": meta,
        "clip-curves.json.gz": curves,
        "clip-spectrum.json.gz": factors,
        "clip-scores.json.gz": details,
    }
    for f, x in files.items():
        write(results / f, x)
    pin = results / "clip-frozen.json"
    write(
        pin,
        dict(
            main=digest(results / "frozen.json"),
            sources=sources(),
            order_sha256=order_keys,
            files={f: digest(results / f) for f in files},
        ),
    )
    print("Frozen", digest(pin), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("run", "freeze"))
    p.add_argument("--root", type=Path, default=Path("."))
    a = p.parse_args()
    (launch if a.action == "run" else freeze)(a.root)
