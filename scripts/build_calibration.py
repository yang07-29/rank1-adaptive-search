"""Private FiQA train/dev features from the live retriever. Never read test qrels."""
import argparse
import csv
from hashlib import sha256
import multiprocessing as mp
from pathlib import Path
import unicodedata

from live_index import (BATCH, DEPTH, MAX_LENGTH, OUT, BM25, LiveIndex, candidates,
                        digest, encode, exact_search, read, read_texts, require, write_json)


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def positive_labels(path):
    labels = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        require(reader.fieldnames == ["query-id", "corpus-id", "score"], "Unexpected qrels schema")
        for row in reader:
            if float(row["score"]) > 0:
                labels.setdefault(row["query-id"], set()).add(row["corpus-id"])
    require(labels, "Empty split")
    return labels


def select(queries, test_ids, train, dev, cap):
    """Higher-priority sets block all matching IDs and normalized texts."""
    held = set(test_ids)
    texts = {normalized(queries[q]) for q in held}
    result, stats = {}, {}
    for name, split in [("dev", dev), ("train", train)]:
        ids, overlap_id, overlap_text = [], 0, 0
        for q in sorted(split):
            if q in held:
                overlap_id += 1
            elif normalized(queries[q]) in texts:
                overlap_text += 1
            else:
                ids.append(q)
        if name == "train":
            ids.sort(key=lambda q: sha256(("fiqa-calibration-v1:"+q).encode()).digest())
        result[name] = ids[:cap] if name == "train" else ids
        stats[name] = dict(input=len(split), removed_id=overlap_id, removed_text=overlap_text,
                           available=len(ids), selected=len(result[name]))
        held.update(split)
        texts.update(normalized(queries[q]) for q in split)
    return result, stats


def sparse_run(task):
    qid, text = task
    return qid, _sparse.search(_ids, text)


def retrieve_sparse(root, qids, texts, workers):
    # Fork read-only posting lists before loading PyTorch. Use a serial fallback
    # where fork is unavailable. Both paths call the exact same BM25.search.
    global _ids, _sparse
    folder = root/OUT
    manifest = read(folder/"manifest.json")
    for name in ("bm25.npz", "ids.json"):
        require(digest(folder/name) == manifest["files"][name], "Index hash mismatch")
    _ids, _sparse = read(folder/"ids.json"), BM25.load(folder/"bm25.npz")
    tasks = zip(qids, texts, strict=True)
    try:
        if workers > 1 and "fork" in mp.get_all_start_methods():
            with mp.get_context("fork").Pool(workers) as pool:
                return dict(pool.imap(sparse_run, tasks, chunksize=16))
        return dict(map(sparse_run, tasks))
    finally:
        del _sparse, _ids


def build(root, cap, workers):
    require(0 < cap <= 2400 and 1 <= workers <= 16, "Bad sample cap or worker count")
    folder = root/"results/22-calibration"
    folder.mkdir(exist_ok=True, parents=True)
    data = root/"data/fiqa"
    paths = {"train": data/"qrels/train.tsv", "dev": data/"qrels/dev.tsv",
             "queries": data/"queries.jsonl", "index": root/OUT/"manifest.json",
             "test_candidates": root/"repo/reports/11-pairwise/fiqa/positions.json"}
    queries = read_texts(paths["queries"], passages=False)
    test = set(read(paths["test_candidates"]))
    require(len(test) == 648, "Wrong test query count")
    labels = {k: positive_labels(paths[k]) for k in ("train", "dev")}
    sets, stats = select(queries, test, labels["train"], labels["dev"], cap)
    qids = sets["dev"]+sets["train"]
    require(len(set(qids)) == len(qids) and all(sets.values()), "Empty or overlapping splits")
    texts = [queries[q].strip() for q in qids]
    print("Selected", stats, flush=True)
    sparse = retrieve_sparse(root, qids, texts, workers)
    print("Lexical runs ready", len(sparse), flush=True)
    index = LiveIndex(root)
    vectors = encode(texts, index.tok, index.model, batch_size=BATCH, device="cpu",
                     max_length=MAX_LENGTH, query=True)
    dense = exact_search(qids, vectors, index.ids, index.vectors, depth=DEPTH, block_size=2048)
    outputs = {}
    for split, ids in sets.items():
        records = {}
        for q in ids:
            positions, evidence = candidates(sparse[q], dense[q])
            records[q] = dict(positions=positions, evidence=evidence, positive=sorted(labels[split][q]))
        stats[split]["hit20"] = sum(bool(set(r["positions"]).intersection(r["positive"]))
                                    for r in records.values())
        path = folder/(split+".json")
        write_json(path, records)
        outputs[split] = digest(path)
    write_json(folder/"meta.json", dict(
        script_sha256=digest(Path(__file__)), test_count=len(test), splits=stats, train_cap=cap,
        inputs={k: digest(path) for k, path in paths.items()}, outputs=outputs,
        sampling="ascending SHA256 of UTF-8 fiqa-calibration-v1:<qid>, train only",
        exclusion="test > dev > train; exact ID first, else NFKC + casefold + whitespace collapse",
        retrieval="LiveIndex BM25 and BGE, batch 32 queries, source top 100, RRF60 top 20",
        labels="Positive documents include those outside the 20 candidates."), pretty=True)
    print("Saved", stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--train-cap", type=int, default=2400)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    build(args.root, args.train_cap, args.workers)
