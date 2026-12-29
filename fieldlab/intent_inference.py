"""Return to the two original Unix posts after continued training.

Own the only instance of the decoder. Only load private safetensors into the
existing LoRA layers. Never unpickle checkpoints. The parent is restored on exit.
"""

import argparse
from pathlib import Path

from . import intent
from .adapter_tree import load, switches
from .io import OUT, corpus, digest, fingerprint, read, require, write

FILENAME = "adapter_model.safetensors"


def lora_slots(base):
    import torch

    result = {}
    for name, tensor in base.named_parameters():
        if ".lora_" not in name:
            continue
        require(
            name.endswith((".lora_A.default.weight", ".lora_B.default.weight"))
            and tensor.dtype == torch.float32
            and not tensor.requires_grad,
            "Expected only frozen FP32 default-adapter A and B weights",
        )
        key = "base_model.model." + name.replace(".default.weight", ".weight")
        require(key not in result, "Ambiguous tensor name")
        result[key] = tensor
    require(
        len(result) == 392 and sum(t.numel() for t in result.values()) == 9_232_384,
        "Expected 196 pairs of rank-8 matrices",
    )
    return result


def restore(slots, path, expected, verify_only=False):
    import torch
    from safetensors.torch import load_file

    require(digest(path) == expected, "Wrong adapter")
    state = load_file(path, device="cpu")
    require(state.keys() == slots.keys(), "Incomplete adapter")
    for key, src in state.items():
        dest = slots[key]
        require(
            src.dtype == dest.dtype
            and src.shape == dest.shape
            and torch.isfinite(src).all().item(),
            "Bad LoRA tensor",
        )
    with torch.no_grad():
        for key, dest in slots.items():
            if not verify_only:
                dest.copy_(state[key])
            require(torch.equal(dest.cpu(), state[key]), "Wrong LoRA value")


def prepare(root, session, tok):
    from .decoder import tokenize

    record = session["queries"][intent.INDEX]
    _, full = corpus(root, session["site"])
    order, ids = record["forward_ids"], record["ids"]
    require(len(order) == len(set(order)) == len(ids) == 10 and set(ids) == set(order), "Bad slate")
    rows, signatures = [], []
    for pair in intent.QUESTIONS:
        for question in pair:
            texts = [(question, full[doc]) for doc in order]
            seqs, clipped = tokenize(tok, texts, 4096)
            require(not clipped, "Unexpected truncation")
            rows.append(seqs)
            signatures.append(
                dict(
                    ids=fingerprint(list(zip(order, seqs, strict=True))),
                    bag=fingerprint([[d, sorted(seq)] for d, seq in zip(order, seqs, strict=True)]),
                    lengths=[len(seqs[order.index(d)]) for d in ids],
                )
            )
    intent.inputs(signatures, record)
    return record, rows, signatures


def score_rows(seqs, order, ids, width, tok, base, head):
    import torch
    from .decoder import batches, collate, margins

    parts = list(batches(seqs, 12288, max_pairs=width))
    require(all(len(x) == width for x in parts), "Unexpected batch composition")
    ordered = [order[i] for part in parts for i in part]
    with torch.inference_mode():
        scores = torch.cat(
            [
                margins(
                    base, head, *collate([seqs[i] for i in part], tok.pad_token_id, head.device)
                )
                for part in parts
            ]
        )
        return scores[[ordered.index(k) for k in ids]].cpu().tolist()


def run(root, models, output, anchors_only):
    require(not output.exists(), "Choose a new path for this run")
    session, meta, tok, base, head, groups = load(root)
    require(
        meta == read(intent.DEFAULT / "subsets.json.gz")["meta"],
        "Expected the original reader environment",
    )
    slots = lora_slots(base)
    parent = root / OUT / "models/screened-42" / FILENAME
    restore(slots, parent, meta["adapter"], verify_only=True)
    record, rows, evidence = prepare(root, session, tok)
    weights = dict(base=None, parent=meta["adapter"])
    reference = read(intent.DEFAULT / "shapes.json.gz")["rows"]
    scores = {}
    names = intent.MODELS[:2] if anchors_only else intent.MODELS
    try:
        for key in names:
            if key not in weights:
                training = read(models / key / "run.json")
                require(
                    key == f"{training['arm']}-{training['seed']}"
                    and training["parent"] == meta["adapter"],
                    "Wrong continuation experiment",
                )
                weights[key] = training["adapter"]
                restore(slots, models / key / FILENAME, weights[key])
            with switches(groups) as choose:
                for level in range(4):
                    choose(level, 0 if key == "base" else 3)
                scores[key] = {
                    str(width): [
                        score_rows(
                            seqs, record["forward_ids"], record["ids"], width, tok, base, head
                        )
                        for seqs in rows
                    ]
                    for width in intent.SHAPES
                }
            if key == "parent":
                intent.check_endpoints(scores, reference)
            outcomes = intent.outcomes(record["ids"], scores[key])
            print(key, intent.counts(outcomes), flush=True)
    finally:
        restore(slots, parent, meta["adapter"])
    require(
        score_rows(rows[0], record["forward_ids"], record["ids"], 10, tok, base, head)
        == record["lora"],
        "Parent reader not restored",
    )
    write(
        output,
        dict(
            meta=meta,
            sources=intent.sources(),
            questions=fingerprint(intent.QUESTIONS),
            weights=weights,
            ids=record["ids"],
            inputs=evidence,
            scores=scores,
        ),
    )
    print("Recorded", len(scores), "reader conditions", digest(output))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--models", type=Path, help="Private results/27-contrast/models")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--anchors-only", action="store_true")
    a = p.parse_args()
    if not (a.models or a.anchors_only):
        p.error("--models required for the complete study")
    run(a.root, a.models, a.output, a.anchors_only)
