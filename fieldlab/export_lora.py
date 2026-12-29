"""Turn a local standard Qwen2 LoRA into an equal-cost, variable-rank PEFT checkpoint.

Reads only local safetensors and pre-tokenized, unpadded sequences. Does not save prompts,
activations, the base model, a merged copy, or optimizer state. See docs/export-lora.md.
"""

import argparse
from contextlib import contextmanager
import gc
import json
from math import fsum
from pathlib import Path
import tempfile

import numpy as np
from safetensors.torch import load_file, save_file
import torch

from .across import solve
from .decoder import batches, collate
from .io import digest, fingerprint, read, require, write
from .rank_math import split

CONFIG = "adapter_config.json"
WEIGHTS = "adapter_model.safetensors"
TARGETS = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}


def standard(config, mean_rank):
    r = config.get("r")
    alpha = config.get("lora_alpha")
    require(
        config.get("peft_type") == "LORA"
        and config.get("task_type") == "CAUSAL_LM"
        and config.get("bias") == "none"
        and set(config.get("target_modules") or []) == TARGETS,
        "Expected standard LoRA on all seven Qwen2 projections",
    )
    require(
        type(r) is int
        and 1 < r <= 64
        and type(mean_rank) is int
        and 1 <= mean_rank < r
        and type(alpha) is int
        and alpha > 0
        and alpha % r == 0,
        "Use a uniform source rank 2..64, integer alpha/r, and a smaller positive target",
    )
    for name in (
        "rank_pattern",
        "alpha_pattern",
        "use_dora",
        "use_rslora",
        "use_qalora",
        "lora_bias",
        "target_parameters",
        "layers_to_transform",
        "layer_replication",
        "fan_in_fan_out",
        "modules_to_save",
        "trainable_token_indices",
        "alora_invocation_tokens",
        "exclude_modules",
        "arrow_config",
        "megatron_config",
    ):
        require(not config.get(name), "Unsupported LoRA option " + name)
    return r, alpha // r


def calibration(path, vocab, limit):
    records = []
    with Path(path).open("r", encoding="utf8") as f:
        for i, line in enumerate(f, 1):
            ids = json.loads(line)
            require(
                isinstance(ids, list)
                and 1 <= len(ids) <= limit
                and all(type(v) is int and 0 <= v < vocab for v in ids),
                f"Expected an unpadded token array within length and vocabulary bounds at line {i}",
            )
            records.append(ids)
    require(records, "Need calibration prompts")
    return records


def tensor_key(name, which):
    return f"base_model.model.{name}.lora_{which}.weight"


def inspect(model, path, plan, multiplier):
    stored = load_file(str(path / WEIGHTS))
    modules = {k: m for k, m in model.named_modules() if hasattr(m, "lora_A")}
    required = {
        f"model.layers.{j}.{'self_attn' if k[0] in 'qkvo' else 'mlp'}.{k}"
        for k in TARGETS
        for j in range(model.config.num_hidden_layers)
    }
    require(modules.keys() == required, "Expected all seven projections in every layer")
    if not isinstance(plan, int):
        require(required == plan.keys(), "Wrong projection list")
    for name, m in modules.items():
        rank = plan if isinstance(plan, int) else plan[name]
        require(m.r["default"] == rank and m.scaling["default"] == multiplier, "Rank/alpha drift")
        for i, letter in enumerate("AB"):
            k = tensor_key(name, letter)
            x = stored.pop(k)
            y = getattr(m, "lora_" + letter)["default"].weight.detach().cpu()
            require(
                x.ndim == 2
                and x.shape[i] == rank
                and x.is_floating_point()
                and torch.isfinite(x).all().item()
                and torch.equal(x.float(), y.float()),
                "Loaded factor mismatch " + k,
            )
    require(not stored, "Unexpected tensors outside plain LoRA factors")
    return modules


@contextmanager
def opened(base, adapter, device):
    from peft import PeftModel
    from transformers import Qwen2ForCausalLM

    require(base.is_dir() and adapter.is_dir(), "Use local directories")
    config = read(base / "config.json")
    require(
        config.get("model_type") == "qwen2" and not config.get("quantization_config"),
        "Expected a non-quantized Qwen2 or Qwen2.5 base",
    )
    require((adapter / WEIGHTS).is_file(), "Missing adapter safetensors")
    model = Qwen2ForCausalLM.from_pretrained(
        base,
        local_files_only=True,
        use_safetensors=True,
        attn_implementation="sdpa",
        dtype=torch.bfloat16 if device == "cuda" else torch.float32,
    ).to(device)
    wrapper = PeftModel.from_pretrained(model, adapter, is_trainable=False, local_files_only=True)
    try:
        yield wrapper.get_base_model().eval()
    finally:
        del model, wrapper


@torch.inference_mode()
def moments(model, modules, rows, block):
    """Right padding affects no earlier state of a causal decoder. Mask it out of all moments."""
    pad = model.config.pad_token_id or 0
    require(0 <= pad < model.config.vocab_size, "Bad pad token")
    sums = {}
    hooks = []
    calls = dict.fromkeys(modules, 0)
    valid = None
    count = slots = steps = 0

    def accumulate(key):
        def hook(layer, inputs, out):
            require(out.shape[:2] == valid.shape, "Hook shape drift")
            z = (out.detach().double() * valid[..., None]).flatten(0, 1)
            sums[key].addmm_(z.T, z)
            calls[key] += 1

        return hook

    try:
        for k, m in modules.items():
            n = m.r["default"]
            sums[k] = torch.zeros((n, n), dtype=torch.float64, device=model.device)
            hooks.append(m.lora_A["default"].register_forward_hook(accumulate(k)))
        for idx in batches(rows, block, 64):
            ids, last = collate([rows[i] for i in idx], pad, model.device)
            valid = torch.arange(ids.shape[1], device=model.device)[None, :] <= last[:, None]
            model.model(input_ids=ids, use_cache=False)
            count += sum(len(rows[i]) for i in idx)
            slots += ids.numel()
            steps += 1
    finally:
        for h in hooks:
            h.remove()
    require(count and set(calls.values()) == {steps}, "Missing or repeated hook")
    return {k: (v / count).cpu().numpy() for k, v in sums.items()}, dict(
        rows=len(rows), tokens=count, padded_slots=slots, batches=steps
    )


def project(stored, second, mean_rank, multiplier):
    factors, scores, widths = {}, {}, {}
    for key in sorted(second):
        a, b = [stored[tensor_key(key, c)].double().numpy() for c in "AB"]
        mats, stats = split(a, b, second[key], second[key])
        factors[key] = mats["response"]
        # rank_math.split reports energies at scale 2. All source modules share one scale.
        scores[key] = [v * (multiplier / 2) ** 2 for v in stats["response"]["response"]]
        widths[key] = a.shape[1] + b.shape[0]
    budget = mean_rank * sum(widths.values())
    result = solve(scores, widths, budget)
    ranks = result.pop("ranks")
    total = fsum(map(fsum, scores.values()))
    require(total > 0, "All observed LoRA responses vanish; check inputs and adapter training")

    def error(plan):
        return fsum(fsum(v[plan[k] :]) for k, v in scores.items()) / total

    chosen = error(ranks)
    uniform = error(dict.fromkeys(ranks, mean_rank))
    require(chosen <= uniform + 1e-12, "Worse than the feasible equal-rank allocation")
    tensors = {}
    for name, (a, b) in factors.items():
        d = ranks[name]
        for c, array in (("A", a[:d, :]), ("B", b[:, :d])):
            tensors[tensor_key(name, c)] = torch.from_numpy(
                np.array(array, dtype=np.float32, order="C")
            )
    require(sum(v.numel() for v in tensors.values()) == budget, "Physical budget mismatch")
    return tensors, dict(
        parameters=budget,
        ranks=ranks,
        widths=widths,
        solver=result,
        spectrum=scores,
        calibration_relative_error=chosen,
        equal_rank_relative_error=uniform,
    )


@torch.inference_mode()
def probe(model, row):
    x = torch.tensor([row], dtype=torch.long, device=model.device)
    last = model.model(input_ids=x, use_cache=False).last_hidden_state[:, -1].float().cpu()
    require(torch.isfinite(last).all().item(), "Non-finite probe")
    return last


def release():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def export(base, adapter, tokens, dest, mean_rank, device="cpu", block=4096):
    base, adapter, tokens, dest = map(Path, (base, adapter, tokens, dest))
    require(not dest.exists() and not dest.is_symlink(), "Refuse to replace a directory or link")
    require(
        device in ("cpu", "cuda") and type(block) is int and block > 0, "Invalid device or budget"
    )
    require(
        device == "cpu" or (torch.cuda.is_available() and torch.cuda.is_bf16_supported()),
        "BF16 CUDA device required",
    )
    conf = read(adapter / CONFIG)
    original, ratio = standard(conf, mean_rank)
    source = {k: digest(adapter / k) for k in (CONFIG, WEIGHTS)}
    with opened(base, adapter, device) as model:
        ids = calibration(
            tokens, model.config.vocab_size, min(block, model.config.max_position_embeddings)
        )
        modules = inspect(model, adapter, original, ratio)
        sample = probe(model, ids[0])
        second, usage = moments(model, modules, ids, block)
    del model, modules
    release()
    stored = load_file(str(adapter / WEIGHTS))
    packed, report = project(stored, second, mean_rank, ratio)
    total = sum(v.numel() for v in stored.values())
    require(total * mean_rank == report["parameters"] * original, "Original budget mismatch")
    plan = report["ranks"]
    pattern = {k.removeprefix("model."): v for k, v in plan.items() if v != mean_rank}
    conf.update(
        base_model_name_or_path="local",
        inference_mode=True,
        r=mean_rank,
        lora_alpha=ratio * mean_rank,
        rank_pattern=pattern,
        alpha_pattern={k: ratio * v for k, v in pattern.items()},
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".lora-") as tmp:
        stage = Path(tmp) / "verified"
        stage.mkdir()
        save_file(packed, str(stage / WEIGHTS), metadata={"format": "pt"})
        write(stage / CONFIG, conf)
        # Reload the serialized artifact into a fresh base, independent of the first wrapper.
        with opened(base, stage, device) as new:
            inspect(new, stage, plan, ratio)
            delta = (probe(new, ids[0]) - sample).norm().item()
        del new
        release()
        require(
            all(digest(adapter / k) == v for k, v in source.items()), "Source changed during export"
        )
        report.update(
            source=source,
            source_parameters=total,
            rank=original,
            target=mean_rank,
            source_weight_bytes=(adapter / WEIGHTS).stat().st_size,
            weight_bytes=(stage / WEIGHTS).stat().st_size,
            scale=ratio,
            device=device,
            samples=fingerprint(ids),
            backbone_config=digest(base / "config.json"),
            usage=usage,
            first_hidden_l2_change=delta,
            saved={k: digest(stage / k) for k in (CONFIG, WEIGHTS)},
        )
        write(stage / "compression.json", report)
        require(not dest.exists() and not dest.is_symlink(), "Output exists")
        stage.rename(dest)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("base", "adapter", "tokens", "out"):
        p.add_argument("--" + flag, type=Path, required=True)
    p.add_argument(
        "--target", type=int, required=True, help="Budget of a uniform rank, not a per-layer limit"
    )
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--batch-tokens", type=int, default=4096)
    args = p.parse_args()
    result = export(
        args.base, args.adapter, args.tokens, args.out, args.target, args.device, args.batch_tokens
    )
    print(
        json.dumps(
            {k: v for k, v in result.items() if k not in ("widths", "ranks", "spectrum")}, indent=2
        )
    )
