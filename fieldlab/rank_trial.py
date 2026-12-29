"""Physically compress adapters, reload PEFT, and score without reading judgments."""

import argparse
import gc
from pathlib import Path
from time import perf_counter

import numpy as np

from .clip_trial import CHARGES, MATCH, load_adapter, predict
from .io import GROUPS, OUT, digest, fingerprint, read, require, write
from .rank_math import METHODS, MODES, PARAMETERS, SEEDS, make_plan, select_rows, split, stats

BASE = "base_model.model."


def modules(base):
    result = {n: m for n, m in base.named_modules() if hasattr(m, "lora_A") and "default" in m.lora_A}
    require(len(result) == 196, "Expected seven LoRA updates on each of 28 layers")
    return result


def check_loaded(base, artifact, expected=PARAMETERS):
    from safetensors.torch import load_file

    stored = load_file(str(artifact / "adapter_model.safetensors"))
    size = 0
    for name, module in modules(base).items():
        r = module.r["default"]
        require(
            module.scaling["default"] == 2.0 and 1 <= r <= 8, "Incorrect rank or scale after loading"
        )
        for letter, layer in (("A", module.lora_A), ("B", module.lora_B)):
            key = BASE + name + ".lora_" + letter + ".weight"
            x = stored.pop(key)
            actual = layer["default"].weight.detach().cpu()
            require(
                x.shape[0 if letter == "A" else 1] == r
                and x.equal(actual)
                and str(actual.dtype) == str(x.dtype) == "torch.float32",
                "Reloaded LoRA factors changed at " + key,
            )
            size += x.numel()
    require(not stored and size == expected, "Incorrect adapter parameter budget")


def moments(base, rows, pad):
    """Stream valid-token second moments of z=A x. No text, labels or full hidden states saved."""
    import torch
    from .decoder import batches, collate

    sums = {}
    calls = {}
    hooks = []
    current = None

    def record(name):
        def accumulate(module, inputs, output):
            require(
                output.shape[:2] == current.shape and output.shape[-1] == 8,
                "Unexpected LoRA activation",
            )
            x = (output.detach().double() * current.unsqueeze(-1)).reshape(-1, 8)
            sums[name].addmm_(x.T, x)
            calls[name] += 1

        return accumulate

    valid = sum(map(len, rows))
    nsteps = 0
    with torch.inference_mode():
        try:
            for name, m in modules(base).items():
                sums[name] = torch.zeros((8, 8), dtype=torch.float64, device=base.device)
                calls[name] = 0
                hooks.append(m.lora_A["default"].register_forward_hook(record(name)))
            for idx in batches(rows, token_cap=4096, max_pairs=64):
                ids, last = collate([rows[i] for i in idx], pad, base.device)
                current = torch.arange(ids.shape[1], device=base.device)[None, :] <= last[:, None]
                base.model(input_ids=ids, use_cache=False)
                nsteps += 1
            require(nsteps > 0 and set(calls.values()) == {nsteps}, "Layer missed a calibration batch")
        finally:
            for h in hooks:
                h.remove()
        return {name: (x / valid).cpu().numpy() for name, x in sums.items()}


def serialize(artifact, src, info, weights, ranks):
    import torch
    from safetensors.torch import save_file

    artifact.mkdir(exist_ok=True, parents=True)
    conf = read(src / "adapter_config.json")
    require(
        conf["r"] == 8 and conf["lora_alpha"] == 16 and conf.get("use_rslora", False) is False,
        "Unexpected adapter scaling",
    )
    pattern = {k.removeprefix("model."): v for k, v in ranks.items() if v != 4}
    conf.update(
        r=4, lora_alpha=8, rank_pattern=pattern, alpha_pattern={k: 2 * r for k, r in pattern.items()}
    )
    write(artifact / "adapter_config.json", conf)
    tensors = {}
    for name, (a, b) in weights.items():
        r = ranks[name]
        for letter, x in [("A", a[:r]), ("B", b[:, :r])]:
            key = BASE + name + ".lora_" + letter + ".weight"
            tensors[key] = torch.from_numpy(np.asarray(x, dtype=np.float32, order="C"))
    size = sum(x.numel() for x in tensors.values())
    require(size == PARAMETERS and len(tensors) == 392, "Not a half-size adapter")
    path = artifact / "adapter_model.safetensors"
    save_file(tensors, str(path), metadata={"format": "pt"})
    write(
        artifact / "run.json",
        dict(
            **info,
            parameters=size,
            ranks=ranks,
            bytes=path.stat().st_size,
            adapter_sha256=digest(path),
            config_sha256=digest(artifact / "adapter_config.json"),
        ),
    )


def compress(root, seed):
    import torch
    from safetensors.numpy import load_file
    from .decoder import tokenize
    from .train import dataset

    start = perf_counter()
    name = f"masked-{seed}"
    src = root / OUT / "models" / name
    target = root / OUT / "rank-control"
    control = target / f"calibration-{seed}.json.gz"
    if control.is_file():
        return
    tok, base, _ = load_adapter(root, src)
    check_loaded(base, src, 2 * PARAMETERS)
    groups, _ = dataset(root)
    pairs = select_rows(groups)
    rows, clipped = tokenize(tok, pairs, 256, source=True)
    torch.cuda.reset_peak_memory_stats()
    trained = moments(base, rows[:512], tok.pad_token_id)
    held = moments(base, rows[512:], tok.pad_token_id)
    peak = torch.cuda.max_memory_allocated()
    calibration = perf_counter() - start
    del base
    gc.collect()
    torch.cuda.empty_cache()
    matrices = load_file(str(src / "adapter_model.safetensors"))
    factors, records = {}, {}
    size = {}
    for key in sorted(trained):
        a = matrices[BASE + key + ".lora_A.weight"]
        b = matrices[BASE + key + ".lora_B.weight"]
        factors[key], records[key] = split(a, b, trained[key], held[key])
        size[key] = a.shape[1] + b.shape[0]
    for mode in MODES:
        label = f"{mode}-{seed}"
        plan = make_plan(records, mode)
        summary = stats(records, mode, plan)
        require(sum(v * size[k] for k, v in plan.items()) == PARAMETERS, "Parameter mismatch")
        weights = {k: v[mode.removesuffix("alloc")] for k, v in factors.items()}
        info = dict(
            parent=name,
            parent_sha256=read(src / "run.json")["adapter_sha256"],
            seed=seed,
            mode=mode,
            summary=summary,
        )
        serialize(target / "models" / label, src, info, weights, plan)
        print(label, summary, flush=True)
    write(
        control,
        dict(
            seed=seed,
            selection=fingerprint(pairs),
            sequences=fingerprint(rows),
            clipped=clipped,
            calibration_prompts=512,
            diagnostic_prompts=128,
            calibration_tokens=sum(map(len, rows[:512])),
            diagnostic_tokens=sum(map(len, rows[512:])),
            peak_bytes=peak,
            calibration_seconds=calibration,
            total_seconds=perf_counter() - start,
            dimensions=size,
            evidence=records,
        ),
    )


def reload_check(root, seed):
    import torch

    for mode in MODES:
        artifact = root / OUT / "rank-control" / "models" / f"{mode}-{seed}"
        _, base, head = load_adapter(root, artifact)
        check_loaded(base, artifact)
        del base, head
        gc.collect()
        torch.cuda.empty_cache()
        print("Reloaded", mode, seed, flush=True)


def launch(root):
    import torch
    from .train import train

    folder = root / OUT / "rank-control"
    for seed in SEEDS:
        compress(root, seed)
        if not (folder / "models" / f"fit-{seed}" / "run.json").is_file():
            train(root, "masked", seed, rank=4)
        for mode in METHODS:
            gc.collect()
            torch.cuda.empty_cache()
            predict(root, f"{mode}-{seed}", rank_study=True)


def sources():
    return {
        name: digest(Path(__file__).with_name(name + ".py"))
        for name in (
            "rank_math",
            "rank_trial",
            "clip_trial",
            "train",
            "shared",
            "predict",
            "manual",
            "decoder",
            "policy",
        )
    }


def freeze(root):
    from .policy import mix

    folder = root / OUT
    target = folder / "rank-control"
    results = folder / "release"
    pin = results / "rank-frozen.json"
    require(not pin.exists(), "Compression study was already frozen")
    training = read(results / "training.json")
    work = read(results / "cost.json")["inference"]
    split_info = read(results / "split.json")["groups"]
    panels = read(results / "manual.json.gz")["panels"]
    metadata, calibration, trajectories, manual = {}, {}, {}, {}
    arms = []
    for seed in SEEDS:
        key = f"masked-{seed}"
        source = training[key]
        original = folder / "models" / key / "adapter_model.safetensors"
        require(digest(original) == source["adapter_sha256"], "Rank-eight source changed")
        cal = read(target / f"calibration-{seed}.json.gz")
        cal["original_bytes"] = original.stat().st_size
        calibration[str(seed)] = cal
        for mode in METHODS:
            arm = f"{mode}-{seed}"
            arms.append(arm)
            path = target / "models" / arm
            record = read(path / "run.json")
            weights = path / "adapter_model.safetensors"
            require(digest(weights) == record["adapter_sha256"], "Weights changed")
            if mode == "fit":
                require(
                    all(
                        record[k] == source[k] for k in MATCH if k not in ("alpha", "rank", "trainable")
                    )
                    and record["rank"] == 4
                    and record["alpha"] == 8
                    and record["trainable"] == PARAMETERS,
                    "Unmatched rank-four control",
                )
                record["bytes"] = weights.stat().st_size
                trajectories[arm] = read(path / "curve.json")
            else:
                require(
                    record["parent_sha256"] == source["adapter_sha256"]
                    and record["parameters"] == PARAMETERS
                    and record["config_sha256"] == digest(path / "adapter_config.json"),
                    "Wrong adapter",
                )
            cost = read(target / "scores" / arm / "run.json")
            reference = ("pool+joint" if seed == 42 else "pool") + "-title-" + key
            for g in GROUPS:
                require(
                    all(cost["forums"][g][k] == work[reference]["forums"][g][k] for k in CHARGES),
                    "Changed scoring work",
                )
            prefix = "title-budget-" + arm
            panel_cost = read(folder / "ask" / "cost" / (prefix + ".json"))
            predictions = read(folder / "ask" / "scores" / (prefix + ".json.gz"))
            require(
                panel_cost["scores_sha256"] == fingerprint(predictions)
                and list(predictions) == list(panels),
                "Incorrect external panel",
            )
            metadata[arm] = dict(adapter=record, inference=cost, manual=panel_cost)
            manual[arm] = predictions
    require(len({v["sequences"] for v in calibration.values()}) == 1, "Different calibration inputs")
    details, hashes = {}, {}
    for g in GROUPS:
        evidence = read(results / "evidence" / (g + ".json.gz"))
        qs = split_info[g]["test"]
        details[g], hashes[g] = {}, {}
        for arm in arms:
            path = target / "scores" / arm / (g + ".json.gz")
            require(
                digest(path) == metadata[arm]["inference"]["forums"][g]["scores_sha256"],
                "Altered logits",
            )
            table = read(path)
            require(list(table) == list(evidence), "Missing question")
            require(
                all(
                    r["docs"] == evidence[q]["orders"]["pool"][:10]
                    and r["tokens"] == evidence[q]["tokens"]["pool-title-qwen"]
                    for q, r in table.items()
                ),
                "Token lengths or list changed",
            )
            details[g][arm] = [table[q]["scores"] for q in qs]
            hashes[g][arm] = fingerprint(
                [mix(evidence[q]["orders"]["pool"], table[q]["scores"], 1.0) for q in qs]
            )
        print(g, len(qs), flush=True)
    files = {
        "rank-models.json.gz": metadata,
        "rank-calibration.json.gz": calibration,
        "rank-curves.json.gz": trajectories,
        "rank-scores.json.gz": details,
        "rank-panels.json.gz": manual,
    }
    for name, value in files.items():
        write(results / name, value)
    write(
        pin,
        dict(
            main=digest(results / "frozen.json"),
            sources=sources(),
            order_sha256=hashes,
            files={f: digest(results / f) for f in files},
        ),
    )
    print("Frozen", digest(pin), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "run", "freeze"))
    p.add_argument("--root", type=Path, default=Path("."))
    a = p.parse_args()
    if a.action == "prepare":
        compress(a.root, 42)
        reload_check(a.root, 42)
    elif a.action == "run":
        launch(a.root)
    else:
        freeze(a.root)
