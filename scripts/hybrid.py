"""Run offline BGE retrieval and reciprocal rank fusion on a Rank1 query set."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

PREFIX = "Represent this sentence for searching relevant passages: "


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_texts(path, *, passages):
    result = {}
    with path.open(encoding="utf-8-sig") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            data = json.loads(line)
            key = str(data["_id"])
            if key in result:
                raise ValueError(f"{path.name}:{lineno} duplicate ID {key!r}")
            title = data.get("title", "") or ""
            result[key] = title + " " + data["text"] if passages else data["text"]
    if not result:
        raise ValueError(f"Empty input: {path}")
    return result


def read_inputs(data_dir, run, depth, limit=None):
    """Use only the official run for query selection. No relevance labels needed."""
    corpus = read_texts(data_dir / "corpus.jsonl", passages=True)
    queries = read_texts(data_dir / "queries.jsonl", passages=False)
    sparse = json.loads(run.read_text(encoding="utf-8-sig"))
    if not isinstance(sparse, dict) or not sparse:
        raise ValueError("Expected a nonempty qid -> docid -> score run")
    chosen = list(sparse)[:limit]
    top = {}
    for qid in chosen:
        if qid not in queries:
            raise ValueError(f"Query {qid} absent from queries.jsonl")
        scores = sparse[qid]
        if not isinstance(scores, dict) or len(scores) < depth:
            raise ValueError(f"Query {qid} needs at least {depth} candidates")
        if not all(isinstance(s, (int, float)) and math.isfinite(s) for s in scores.values()):
            raise ValueError(f"Invalid BM25 score for query {qid}")
        # Preserve Rank1's original order at ties when cutting the source list.
        ids = sorted(scores, key=scores.get, reverse=True)[:depth]
        absent = [did for did in ids if did not in corpus]
        if absent:
            raise ValueError(f"Unknown corpus ID {absent[0]} for query {qid}")
        top[qid] = ids
    return corpus, {q: queries[q] for q in chosen}, top


def encode(texts, tokenizer, model, *, batch_size, device, max_length, query=False):
    """Return CPU float32 CLS vectors in input order, one per text."""
    import torch
    import torch.nn.functional as F

    batches = []
    # Keep padding small on heavy-tailed corpora. Restore input order before search.
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch = [texts[i] for i in order[start:start + batch_size]]
            if query:
                batch = [PREFIX + s for s in batch]
            inputs = tokenizer(batch, padding=True, truncation=True, max_length=max_length,
                               return_tensors="pt")
            out = model(**{key: val.to(device) for key, val in inputs.items()})
            cls = out.last_hidden_state[:, 0, :].float()
            batches.append(F.normalize(cls, p=2, dim=1).cpu())
            if len(batches) % 50 == 0:
                print(f"Encoded {start + len(batch)}/{len(texts)}", flush=True)
    embeddings = torch.cat(batches)[torch.argsort(torch.tensor(order))]
    if not torch.isfinite(embeddings).all() or (embeddings.norm(dim=1) < 0.999).any():
        raise ValueError("Non-finite or zero-length embedding")
    return embeddings


def exact_search(qids, queries, docids, docs, *, depth, block_size, query_block=128):
    """Exact blocked dot product with descending string IDs as the secondary key.

    Each merge keeps only k items. New blocks are visited in descending ID order,
    so a stable score sort handles ties even across block boundaries.
    """
    import torch

    if not 1 <= depth <= len(docids) or min(block_size, query_block) <= 0:
        raise ValueError("Invalid top-k or block size")
    if len(qids) != len(queries) or len(docids) != len(docs):
        raise ValueError("Embedding rows and ID counts must match")
    order = sorted(range(len(docids)), key=docids.__getitem__, reverse=True)
    docs = docs[order]
    ordered_ids = [docids[i] for i in order]
    runs = {}
    for start in range(0, len(qids), query_block):
        batch = queries[start:start + query_block]
        keep = batch.new_empty((len(batch), 0))
        ids = torch.empty((len(batch), 0), dtype=torch.long, device=batch.device)
        for j in range(0, len(docs), block_size):
            block = docs[j:j + block_size]
            scores = torch.cat([keep, batch @ block.T], dim=1)
            indices = torch.arange(j, j + len(block), device=batch.device)
            ids = torch.cat([ids, indices.expand(len(batch), -1)], dim=1)
            selected = torch.argsort(scores, descending=True, stable=True, dim=1)[:, :depth]
            keep = scores.gather(1, selected)
            ids = ids.gather(1, selected)
        for i, (row, values) in enumerate(zip(ids.tolist(), keep.tolist())):
            runs[qids[start + i]] = {ordered_ids[idx]: s for idx, s in zip(row, values)}
    return runs


def fuse(sparse_ids, dense_ids, rrf_k=60):
    """Each supplied list is pre-truncated and in rank order."""
    if rrf_k < 0:
        raise ValueError("RRF constant must be nonnegative")
    scores = {}
    for ranking in (sparse_ids, dense_ids):
        for rank, did in enumerate(dict.fromkeys(ranking), start=1):
            scores[did] = scores.get(did, 0.0) + 1.0 / (rrf_k + rank)
    ordered = sorted(scores, key=lambda d: (scores[d], d), reverse=True)
    return {d: scores[d] for d in ordered}


def write_json(path, data, *, pretty=False):
    tmp = path.with_suffix(".json.part")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, allow_nan=False, ensure_ascii=False, indent=2 if pretty else None)
        f.write("\n")
    tmp.replace(path)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--data-dir", type=Path)
    p.add_argument("--run", type=Path, help="Official BM25 candidate JSON")
    p.add_argument("--model-dir", type=Path)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--block-size", type=int, default=2048, help="Corpus rows per similarity block")
    p.add_argument("--top-k", type=int, default=100, help="Depth per source and after fusion")
    p.add_argument("--rrf-k", type=int, default=60, help="Reciprocal rank constant")
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--limit", type=int, help="First N queries in the run, for diagnostics")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--save-union", action="store_true")
    a = p.parse_args(argv)
    if min(a.batch_size, a.block_size, a.top_k) <= 0 or a.rrf_k < 0:
        p.error("Invalid batch size, block size, top-k or RRF constant")
    if not 2 <= a.max_length <= 512 or (a.limit is not None and a.limit < 1):
        p.error("Use a length of 2 to 512 and a positive query limit")
    a.data_dir = a.data_dir or a.root / "data/scifact"
    a.run = a.run or a.root / "data/runs/SciFact_default_predictions.json"
    a.model_dir = a.model_dir or a.root / "models/bge-small-en-v1.5"
    return a


def main(argv=None):
    a = parse_args(argv)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    import transformers

    if a.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    if not a.model_dir.is_dir():
        raise FileNotFoundError(f"Expected a local BGE directory at {a.model_dir}")

    corpus, queries, sparse = read_inputs(a.data_dir, a.run, a.top_k, a.limit)
    print(f"Retrieving {len(queries)} queries over {len(corpus)} documents", flush=True)
    tokenizer = transformers.AutoTokenizer.from_pretrained(a.model_dir, local_files_only=True)
    model = transformers.AutoModel.from_pretrained(
        a.model_dir, local_files_only=True, use_safetensors=True, attn_implementation="eager"
    ).float().to(a.device).eval()
    opts = dict(tokenizer=tokenizer, model=model, batch_size=a.batch_size,
                device=a.device, max_length=a.max_length)
    doc_vectors = encode(list(corpus.values()), **opts)
    query_vectors = encode(list(queries.values()), query=True, **opts)
    dense = exact_search(list(queries), query_vectors, list(corpus), doc_vectors,
                         depth=a.top_k, block_size=a.block_size)
    union = {q: fuse(sparse[q], dense[q], a.rrf_k) for q in queries}
    fused = {q: dict(list(scores.items())[:a.top_k]) for q, scores in union.items()}
    a.out_dir.mkdir(parents=True, exist_ok=True)
    outputs = {"dense.json": dense, "rrf.json": fused}
    if a.save_union:
        outputs["rrf_union.json"] = union
    for name, records in outputs.items():
        write_json(a.out_dir / name, records)
    report = {
        "queries": len(queries), "documents": len(corpus), "limit": a.limit,
        "top_k": a.top_k, "rrf_k": a.rrf_k, "max_length": a.max_length,
        "batch_size": a.batch_size, "block_size": a.block_size, "seed": 42,
        "prefix": PREFIX, "pooling": "CLS L2", "similarity": "cosine on CPU fp32",
        "embedding_dim": int(doc_vectors.shape[1]), "encoder_device": a.device,
        "encoder_dtype": "float32", "attention": "eager", "batch_order": "stable by character count",
        "device_name": torch.cuda.get_device_name() if a.device == "cuda" else "CPU",
        "torch": torch.__version__, "transformers": transformers.__version__,
        "source_ties": "run order for BM25, descending string ID for dense and RRF",
        "distinct_union_pairs": sum(map(len, union.values())),
        "model_sha256": {p.name: digest(p) for p in sorted(a.model_dir.iterdir())
                         if p.suffix in {".safetensors", ".txt", ".json"} and p.is_file()},
        "input_sha256": {p.name: digest(p) for p in
                         (a.data_dir / "corpus.jsonl", a.data_dir / "queries.jsonl", a.run)},
        "output_sha256": {name: digest(a.out_dir / name) for name in outputs},
    }
    write_json(a.out_dir / "config.json", report, pretty=True)
    print(f"Wrote {', '.join(outputs)} and config.json to {a.out_dir}", flush=True)


if __name__ == "__main__":
    main()
