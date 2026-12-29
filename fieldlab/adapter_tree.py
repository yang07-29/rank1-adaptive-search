"""Exact eight-switch LoRA interventions using a depth-first Qwen prefix tree.

This offline tool owns its decoder. Do not switch adapters on an instance that
is servicing other requests. It never opens benchmark labels or post titles
from the sample viewer. Input hashes are checked against the recorded session.
"""

import argparse
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

from .examples import FILE
from .io import OUT, corpus, digest, fingerprint, read, require, write
from .portable import MANIFEST, verify as verify_export

ATTN = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP = ("gate_proj", "up_proj", "down_proj")
CHECKS = (0, 255, 85, 170, 39, 201)
BAND = 7
LEVELS = 4


def tree(root, advance, emit, masks=None):
    """Branches share a parent hidden state. The callback must not mutate its input."""
    selected = range(256) if masks is None else tuple(masks)
    require(
        selected
        and len(set(selected)) == len(selected)
        and all(type(k) is int and 0 <= k <= 255 for k in selected),
        "Invalid mask set",
    )
    # Each low-order prefix names a concrete state, independent of deeper bits.
    keep = [{k % 4 ** (i + 1) for k in selected} for i in range(LEVELS)]
    counts = [0] * LEVELS

    def visit(hidden, level, prefix):
        for choice in range(4):
            key = prefix + (choice << (2 * level))
            if key not in keep[level]:
                continue
            nxt = advance(hidden, level, choice)
            counts[level] += 1
            if level + 1 == LEVELS:
                emit(key, nxt)
            else:
                visit(nxt, level + 1, key)
            del nxt

    visit(root, 0, 0)
    require(counts == [len(level) for level in keep], "Missed a tree branch")
    return counts


def partition(base):
    layers = base.model.layers
    require(
        not base.training
        and len(layers) == BAND * LEVELS
        and base.config.model_type == "qwen2"
        and not base.model.has_sliding_layers,
        "Expected a 28-layer full-attention Qwen2 in evaluation mode",
    )
    groups = [[] for _ in range(LEVELS * 2)]
    for i, layer in enumerate(layers):
        for side, (module, names) in enumerate(((layer.self_attn, ATTN), (layer.mlp, MLP))):
            for name in names:
                branch = getattr(module, name)
                require(
                    not branch.merged
                    and not branch.disable_adapters
                    and list(branch.active_adapters) == ["default"]
                    and not branch.training
                    and branch.r == {"default": 8}
                    and branch.scaling == {"default": 2.0},
                    "Wrong adapter or projection layout",
                )
                groups[2 * (i // BAND) + side].append(branch)
    expected = {id(m) for m in base.modules() if hasattr(m, "lora_A")}
    require(
        len(expected) == 196 and {id(m) for g in groups for m in g} == expected,
        "Unaccounted adapter projections",
    )
    return groups


@contextmanager
def switches(groups):
    """Toggle only the LoRA branches, restoring both flags and trainability on exit."""
    original = [(m, not m.disable_adapters) for members in groups for m in members]
    flags = [
        (p, p.requires_grad)
        for m, _ in original
        for bank in (m.lora_A, m.lora_B)
        for p in bank.parameters()
    ]

    def select(level, state):
        require(level in range(LEVELS) and state in range(4), "Invalid band or state")
        for side in (0, 1):
            enabled = bool(state & (1 << side))
            for m in groups[2 * level + side]:
                if enabled == m.disable_adapters:
                    m.enable_adapters(enabled)

    try:
        yield select
    finally:
        for m, enabled in original:
            if enabled == m.disable_adapters:
                m.enable_adapters(enabled)
        for p, active in flags:
            if p.requires_grad != active:
                p.requires_grad_(active)


def load(root):
    import peft
    import torch
    import transformers

    from .decoder import answer_rows, load as load_base

    release = FILE.parents[1] / "25-fields"
    session = read(FILE.with_name("session.json"))
    model_dir = root / OUT / "models/screened-42"
    weights = digest(model_dir / "adapter_model.safetensors")
    require(
        session["adapter"]
        == weights
        == read(release / "training.json")["screened-42"]["adapter_sha256"],
        "Wrong adapter weights",
    )
    require(torch.cuda.is_bf16_supported(), "The stored endpoints require a BF16 GPU")
    tok, base = load_base(verify_export(root, release), "cuda")
    wrapped = peft.PeftModel.from_pretrained(
        base, model_dir, is_trainable=False, local_files_only=True
    ).eval()
    base = wrapped.get_base_model()
    groups = partition(base)
    meta = dict(
        adapter=weights,
        adapter_configuration=digest(model_dir / "adapter_config.json"),
        portable=digest(release / MANIFEST),
        session=digest(FILE.with_name("session.json")),
        group_sizes=list(map(len, groups)),
        code=digest(Path(__file__)),
        torch=torch.__version__,
        peft=peft.__version__,
        transformers=transformers.__version__,
        device=torch.cuda.get_device_name(),
    )
    return session, meta, tok, base, answer_rows(base), groups


def run_one(record, full, tok, base, head, groups, smoke=False):
    import torch
    import torch.nn.functional as fn
    from transformers.masking_utils import create_causal_mask
    from .decoder import batches, collate, margins, tokenize

    forward = record["forward_ids"]
    seqs, _ = tokenize(tok, [(record["query"], full[d]) for d in forward], 4096)
    require(fingerprint(list(zip(forward, seqs, strict=True))) == record["sha256"], "Prompt drift")
    (batch,) = list(batches(seqs, 12288))
    ids, last = collate([seqs[i] for i in batch], tok.pad_token_id, head.device)
    back = [batch.index(forward.index(d)) for d in record["ids"]]
    n = ids.size(0)
    require(n == len(back) == 10, "Expected the recorded ten-way batch")
    layer = base.model
    cache_position = torch.arange(ids.size(1), device=ids.device)
    positions = cache_position.unsqueeze(0)
    head_rows = torch.arange(n, device=ids.device)
    extra = {}
    scores = {}
    torch.cuda.reset_peak_memory_stats()
    tick = perf_counter()

    with switches(groups) as choose, torch.inference_mode():
        for k in CHECKS:
            for i in range(LEVELS):
                choose(i, (k >> (2 * i)) & 3)
            extra[str(k)] = margins(base, head, ids, last)[back].cpu().tolist()
            if k in (0, 255):
                require(
                    extra[str(k)] == record["base" if k == 0 else "lora"],
                    "The same-device scores did not reproduce the published endpoint",
                )
        check_ms = (perf_counter() - tick) * 1000
        start = perf_counter()
        embedded = layer.embed_tokens(ids)
        mask = create_causal_mask(
            config=layer.config,
            input_embeds=embedded,
            attention_mask=None,
            cache_position=cache_position,
            past_key_values=None,
            position_ids=positions,
        )
        rope = layer.rotary_emb(embedded, positions)

        def advance(hidden, level, state):
            choose(level, state)
            for j in range(level * BAND, (level + 1) * BAND):
                hidden = layer.layers[j](
                    hidden,
                    attention_mask=mask,
                    position_ids=positions,
                    past_key_values=None,
                    use_cache=False,
                    cache_position=cache_position,
                    position_embeddings=rope,
                )
            return hidden

        def capture(k, hidden):
            # Same normalized rows, projection width and batch shape as the original decoder.
            x = layer.norm(hidden)[head_rows, last]
            logits = fn.linear(x.float(), head)
            scores[k] = (logits[:, 1] - logits[:, 0])[back]

        counts = tree(embedded, advance, capture, CHECKS if smoke else None)
        ordered = sorted(scores)
        table = torch.stack([scores[k] for k in ordered]).cpu().tolist()
        ms = (perf_counter() - start) * 1000
        require(
            all(extra[str(k)] == table[ordered.index(k)] for k in CHECKS),
            "Independent full-depth check differs from prefix reuse",
        )
    require(not any(m.disable_adapters for g in groups for m in g), "Adapter state leaked")
    return dict(
        inputs=record["sha256"],
        scores=table,
        checks=extra,
        segments=counts,
        padded_positions=ids.numel(),
        setup_and_reference_ms=check_ms,
        traversal_ms=ms,
        peak_bytes=torch.cuda.max_memory_allocated(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Original portable workspace")
    parser.add_argument("--output", type=Path, help="New private output ending in .json.gz")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if not args.smoke and (
        not args.output or not args.output.name.endswith(".json.gz") or args.output.exists()
    ):
        parser.error("Supply a new --output ending in .json.gz")
    session, meta, tok, base, head, groups = load(args.root)
    print(meta, flush=True)
    _, full = corpus(args.root, session["site"])
    if args.smoke:
        for idx in (0, 8):
            row = run_one(session["queries"][idx], full, tok, base, head, groups, True)
            print("Exact endpoint and internal checks", idx + 1, row["segments"], flush=True)
        return
    partials = args.output.with_name(args.output.name + ".work")
    rows = []
    for i, record in enumerate(session["queries"], 1):
        path = partials / f"case-{i:02d}.json.gz"
        if not path.exists():
            result = run_one(record, full, tok, base, head, groups)
            write(path, dict(meta=meta, query=i, result=result))
        obj = read(path)
        row = obj["result"]
        require(
            obj["meta"] == meta
            and obj["query"] == i
            and row["inputs"] == record["sha256"]
            and row["segments"] == [4, 16, 64, 256]
            and len(row["scores"]) == 256,
            "Stale partial run",
        )
        rows.append(row)
        print(i, "of 12", round(row["traversal_ms"]), "ms", row["peak_bytes"], "bytes", flush=True)
    write(args.output, dict(meta=meta, rows=rows))
    print("Complete", digest(args.output), flush=True)


if __name__ == "__main__":
    main()
