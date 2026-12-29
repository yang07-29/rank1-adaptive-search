"""Exercise the entire LoRA training, exact allocation and reload path on an offline CPU.

A random tiny Qwen2 and synthetic integer tokens test the implementation, not retrieval quality.
"""

import argparse
import json
from pathlib import Path
import tempfile

import torch

from .decoder import collate
from .export_lora import TARGETS, WEIGHTS, export, opened
from .io import digest, require, write
from .objectives import group_loss


def toy_rows():
    # Two acceptable continuations and two distractors per synthetic group, positives first.
    return [
        [2, q, 3, doc] + [4] * extra + [5]
        for q in range(10, 22)
        for doc, extra in ((q, 0), (q, 1), (q + 1, 0), (q + 2, 1))
    ]


def scores(model, rows):
    ids, last = collate(rows, 0, "cpu")
    values = model(input_ids=ids, use_cache=False).logits[torch.arange(len(rows)), last, :2]
    return values[:, 1] - values[:, 0]


def train(folder, steps):
    from peft import LoraConfig, get_peft_model
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(42)
    config = Qwen2Config(
        vocab_size=32,
        hidden_size=48,
        intermediate_size=104,
        num_hidden_layers=3,
        num_attention_heads=6,
        num_key_value_heads=2,
        max_position_embeddings=64,
        pad_token_id=0,
        bos_token_id=2,
        eos_token_id=3,
        attention_dropout=0.0,
    )
    base = Qwen2ForCausalLM(config)
    base.save_pretrained(folder / "base", safe_serialization=True)
    model = get_peft_model(
        base,
        LoraConfig(
            r=4,
            lora_alpha=8,
            target_modules=sorted(TARGETS),
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
        ),
    ).train()
    params = [p for p in model.parameters() if p.requires_grad]
    require(len(params) == 42, "Expected 21 pairs of LoRA factors")
    optimizer = torch.optim.AdamW(params, lr=0.005)
    rows = toy_rows()
    loss = []
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        value = group_loss(scores(model, rows), [4] * 12, [2] * 12, "masked").mean()
        value.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        loss.append(value.detach().item())
    require(
        all(torch.isfinite(torch.tensor(loss))) and loss[-1] < loss[0], "Training did not improve"
    )
    model.save_pretrained(folder / "source", safe_serialization=True, save_embedding_layers=False)
    path = folder / "tokens.jsonl"
    with path.open("x", encoding="utf8", newline="\n") as file:
        for row in rows:
            file.write(json.dumps(row) + "\n")
    with torch.no_grad():
        predicted = scores(model.eval(), rows).detach().clone()
    return loss, predicted


def run(folder, steps=16):
    require(not any(folder.iterdir()) and steps >= 2, "Need a new directory and at least two steps")
    torch.set_num_threads(1)
    loss, margins = train(folder, steps)
    before = digest(folder / "source" / WEIGHTS)
    report = export(
        folder / "base",
        folder / "source",
        folder / "tokens.jsonl",
        folder / "compressed",
        2,
        block=83,
    )
    require(before == digest(folder / "source" / WEIGHTS), "Source file was changed")
    with torch.inference_mode(), opened(folder / "base", folder / "source", "cpu") as original:
        reference = scores(original, toy_rows())
        torch.testing.assert_close(reference, margins, atol=1e-5, rtol=1e-5)
    with torch.inference_mode(), opened(folder / "base", folder / "compressed", "cpu") as final:
        changed = scores(final, toy_rows())
        require(torch.isfinite(changed).all().item(), "Non-finite reloaded scores")
    require(
        report["source_parameters"] == 9312 and report["parameters"] == 4656,
        "Wrong physical budget",
    )
    summary = dict(
        purpose="Offline mechanical check only. Random tiny Qwen2, synthetic inputs.",
        steps=steps,
        initial_loss=loss[0],
        last_training_loss=loss[-1],
        usage=report["usage"],
        before=report["source_parameters"],
        after=report["parameters"],
        ranks=sorted(set(report["ranks"].values())),
        equal_rank_relative_error=report["equal_rank_relative_error"],
        allocated_relative_error=report["calibration_relative_error"],
        maximum_margin_change=float((reference - changed).abs().max()),
    )
    write(folder / "smoke.json", summary)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--keep",
        type=Path,
        help="Save local base, source, compressed weights and reports in a NEW folder",
    )
    args = p.parse_args()
    if args.keep:
        args.keep.mkdir(parents=True, exist_ok=False)
        stats = run(args.keep)
    else:
        with tempfile.TemporaryDirectory() as directory:
            stats = run(Path(directory))
    print(json.dumps(stats, indent=2))
