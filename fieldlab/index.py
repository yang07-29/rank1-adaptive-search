"""Exact field-level retrieval. The GPU and lexical stages can run independently."""

import argparse
from pathlib import Path
from time import monotonic

from .io import (
    GROUPS,
    OUT,
    REPO,
    corpus,
    digest,
    fingerprint,
    questions,
    read,
    require,
    selected,
    write,
)
from hybrid import encode, exact_search
from live_index import BM25, DEPTH, MODEL


def strip_self(qid, scores, depth=DEPTH):
    return dict([(d, s) for d, s in scores.items() if d != qid][:depth])


def dense_model(root):
    import torch
    from transformers import AutoModel, AutoTokenizer

    config = read(REPO / "reports/02-fiqa-hybrid/config.json")
    for name, checksum in config["model_sha256"].items():
        require(digest(root / MODEL / name) == checksum, f"BGE file changed: {name}")
    tok = AutoTokenizer.from_pretrained(root / MODEL, local_files_only=True)
    model = (
        AutoModel.from_pretrained(
            root / MODEL, local_files_only=True, dtype=torch.float32, attn_implementation="sdpa"
        )
        .cuda()
        .eval()
    )
    return tok, model


def retrieve(root, g, backend, model=None):
    split = selected(root)[g]
    qids = split["dev"] + split["test"]
    queries = questions(root, g)
    titles, docs = corpus(root, g)
    ids = list(docs)
    out = root / OUT / "index" / g
    out.mkdir(parents=True, exist_ok=True)
    views = [("title", titles), ("full", docs)] if backend in ("bm25", "bge") else [("title", titles)]
    for name, field in views:
        path = out / f"{backend}-{name}.json.gz"
        start = monotonic()
        if backend != "bm25":
            import torch

            opts = dict(batch_size=96, max_length=512, device="cuda")
            vectors = encode(list(field.values()), *model, **opts)
            q = encode([queries[k] for k in qids], *model, query=name == "full", **opts)
            runs = exact_search(
                qids,
                q.cuda(),
                ids,
                vectors.cuda(),
                depth=DEPTH + 1,
                block_size=len(ids),
                query_block=128,
            )
            # Persist normalized embeddings for new, non-benchmark questions.
            import numpy as np

            np.save(out / f"{backend}-{name}.npy", vectors.numpy(), allow_pickle=False)
            torch.cuda.synchronize()
        else:
            index = BM25.build(field.values())
            index.save(out / f"bm25-{name}.npz")
            runs = {k: index.search(ids, queries[k], DEPTH + 1) for k in qids}
            del index
        rows = {k: strip_self(k, runs[k]) for k in qids}
        require(
            all(k not in v and (backend == "bm25" or len(v) == DEPTH) for k, v in rows.items()),
            "Invalid candidate list",
        )
        meta = dict(
            group=g,
            backend=backend,
            view=name,
            documents=len(ids),
            ids_sha256=fingerprint(ids),
            queries=len(qids),
            empty_titles=sum(not t.strip() for t in titles.values()),
            seconds=round(monotonic() - start, 3),
        )
        write(path, rows)
        write(out / f"{backend}-{name}.json", dict(**meta, runs_sha256=digest(path)))
        print(meta, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("backend", choices=["bm25", "bge"])
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--group", choices=GROUPS, nargs="+", default=GROUPS)
    args = p.parse_args()
    model = dense_model(args.root) if args.backend == "bge" else None
    for group in args.group:
        retrieve(args.root, group, args.backend, model)
