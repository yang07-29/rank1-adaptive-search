"""The model inventory used by scoring, validation and public provenance checks."""

import argparse
from pathlib import Path
from .io import OUT, require

# Each row means one physical scoring pass over the union of its listed call plans.
MATRIX = [
    ("quora", "title", ["pool", "joint"]),
    ("bge", "title", ["pool", "joint"]),
    ("bge", "full", ["joint"]),
    ("base", "title", ["old", "pool", "joint"]),
    ("masked-42", "title", ["pool", "joint"]),
    ("point-42", "title", ["pool", "joint"]),
    ("softmax-42", "title", ["pool"]),
    ("masked-137", "title", ["pool"]),
    ("point-137", "title", ["pool"]),
    ("masked-2026", "title", ["pool"]),
    ("point-2026", "title", ["pool"]),
    ("base", "full", ["old", "joint"]),
    ("masked-42", "full", ["joint"]),
    ("random-42", "full", ["joint"]),
    ("mined-42", "full", ["joint"]),
    ("screened-42", "full", ["joint"]),
    ("matched-42", "full", ["joint"]),
]
EVIDENCE = {f"{p}-{v}-{k}": (k, v, p) for k, v, pools in MATRIX for p in pools}


def resume(root):
    import gc
    import torch
    from .shared import run

    for kind, view, pools in MATRIX:
        dest = [root / OUT / "scores" / f"{p}-{view}-{kind}" / "run.json" for p in pools]
        if all(p.is_file() for p in dest):
            print("Already scored", kind, view, flush=True)
            continue
        print("Scoring", kind, view, pools, flush=True)
        run(root, kind, view, pools)
        gc.collect()
        torch.cuda.empty_cache()


def smoke(root):
    """Run a small, synthetic, unequal-length pair batch before committing compute."""
    from .decoder import score, tokenize
    from .predict import load_ce, qwen, score_ce

    pairs = [
        ("How do I disable sound?", "Turn off sound when starting the system"),
        ("How do I disable sound?", "Where do I put my downloaded wallpapers?"),
    ]
    for k in ("quora", "bge"):
        tok, model = load_ce(root, k, "cpu")
        logits, rows, info = score_ce(tok, model, pairs)
        print(k, logits, info, flush=True)
        require(logits[0] > logits[1], "Cross-encoder smoke test failed")
        del model
    tok, base, head = qwen(root, "masked-42", "cpu")
    rows, _ = tokenize(tok, pairs, 256)
    values, info = score(base, head, rows, tok.pad_token_id)
    print("masked-42", values, info, flush=True)
    require(values[0] > values[1], "Qwen smoke test failed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    (smoke if a.smoke else resume)(a.root)
