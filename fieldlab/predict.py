"""Separate model evidence from fusion. No relevance judgments are imported or read."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch
from .decoder import answer_rows, batches, checkpoint, load, tokenize
from .io import GROUPS, OUT, corpus, digest, fingerprint, questions, read, require, selected, write

CE = Path(__file__).with_name("cross-encoders.json")


def plan(root, group, pool):
    order = read(root / OUT / pool / f"{group}.json.gz")
    split = selected(root)[group]
    require(list(order) == split["dev"] + split["test"], "Missing questions")
    calls = {q: row["order"][:10] for q, row in order.items()}
    require(all(len(set(v)) == 10 and q not in v for q, v in calls.items()), "Invalid call plan")
    return calls


def records(root, g, calls, view):
    texts = questions(root, g)
    titles, full = corpus(root, g)
    docs = titles if view == "title" else full
    return [(texts[q], docs[d]) for q, ids in calls.items() for d in ids]


def cache(root, pool, view):
    """Flatten token lists into non-executable NumPy arrays for reuse across seven LoRA runs."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(checkpoint(root), local_files_only=True)
    folder = root / OUT / "tokens" / f"{pool}-{view}"
    folder.mkdir(parents=True, exist_ok=True)
    for g in GROUPS:
        calls = plan(root, g, pool)
        pairs = records(root, g, calls, view)
        start = time.perf_counter()
        rows, clipped = [], 0
        for i in range(0, len(pairs), 2048):
            block, c = tokenize(tok, pairs[i : i + 2048], 4096 if view == "full" else 256)
            rows.extend(block)
            clipped += c
        lengths = np.array(list(map(len, rows)), dtype=np.int32)
        data = np.concatenate([np.asarray(x, dtype=np.int32) for x in rows])
        path = folder / f"{g}.npz"
        np.savez(path, ids=data, lengths=lengths)
        meta = dict(
            calls=fingerprint(calls),
            pairs=len(pairs),
            tokens=int(lengths.sum()),
            longest=int(lengths.max()),
            clipped=clipped,
            cache_sha256=digest(path),
            seconds=time.perf_counter() - start,
        )
        write(path.with_suffix(".json"), meta)
        print(g, len(rows), meta["tokens"], meta["longest"], clipped, flush=True)


def cached(folder, g, calls):
    path = folder / f"{g}.npz"
    meta = read(path.with_suffix(".json"))
    require(
        meta["cache_sha256"] == digest(path) and meta["calls"] == fingerprint(calls),
        "Token cache drift",
    )
    with np.load(path, allow_pickle=False) as data:
        ids, lengths = data["ids"], data["lengths"]
        require(
            len(ids) == lengths.sum() and (lengths > 0).all() and len(lengths) == 10 * len(calls),
            "Invalid ragged token table",
        )
        rows = [x.tolist() for x in np.split(ids, np.cumsum(lengths)[:-1])]
    return rows, meta["clipped"]


def load_ce(root, which, device="cuda"):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    asset = read(CE)[which]
    path = root / "models" / asset["model"].split("/")[-1]
    for f in asset["files"]:
        require(digest(path / f["name"]) == f["sha256"], "Changed cross-encoder files")
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = (
        AutoModelForSequenceClassification.from_pretrained(
            path, local_files_only=True, dtype=torch.float32, attn_implementation="sdpa"
        )
        .to(device)
        .eval()
    )
    require(model.config.num_labels == 1 and tok.padding_side == "right", "Wrong CE config")
    return tok, model


@torch.inference_mode()
def score_ce(tok, model, pairs, token_cap=8192):
    queries, docs = zip(*pairs, strict=True)
    encoded = tok(
        list(queries), list(docs), truncation=True, max_length=512, return_attention_mask=False
    )
    rows = encoded.input_ids
    indices = list(batches(rows, token_cap))
    values = [None] * len(rows)
    slots = 0
    start = time.perf_counter()
    for batch in indices:
        width = max(len(rows[i]) for i in batch)
        slots += width * len(batch)
        ids = torch.tensor(
            [rows[i] + [tok.pad_token_id] * (width - len(rows[i])) for i in batch], device=model.device
        )
        mask = (
            torch.arange(width, device=ids.device)
            < torch.tensor([len(rows[i]) for i in batch], device=ids.device)[:, None]
        )
        scores = model(input_ids=ids, attention_mask=mask.long()).logits[:, 0].float().cpu().tolist()
        for i, s in zip(batch, scores, strict=True):
            values[i] = s
    return (
        values,
        rows,
        dict(
            pairs=len(rows),
            tokens=sum(map(len, rows)),
            slots=slots,
            batches=len(indices),
            seconds=time.perf_counter() - start,
            at_cap=sum(len(r) == 512 for r in rows),
        ),
    )


def qwen(root, kind, device="cuda"):
    tok, base = load(checkpoint(root), device)
    if kind != "base":
        from peft import PeftModel

        path = root / OUT / "models" / kind
        require(
            read(path / "run.json")["adapter_sha256"] == digest(path / "adapter_model.safetensors"),
            "Adapter drift",
        )
        wrapped = PeftModel.from_pretrained(
            base, path, is_trainable=False, local_files_only=True
        ).eval()
        # Exactly the same adapter path as in training. Avoid merging and requantizing the weights.
        base = wrapped.get_base_model()
    return tok, base, answer_rows(base)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=["cache"])
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--pool", choices=["pool", "old", "joint"], default="pool")
    p.add_argument("--view", choices=["full", "title"], default="title")
    a = p.parse_args()
    cache(a.root, a.pool, a.view)
