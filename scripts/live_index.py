"""Build and query a private CPU FiQA index. Inputs are raw English text, never qrels."""
import argparse
from array import array
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
import time

import numpy as np

from hybrid import PREFIX, digest, encode, exact_search, fuse, read_texts, write_json


OUT = "results/18-live-index"
MODEL = "models/bge-small-en-v1.5"
CORPUS = "data/fiqa/corpus.jsonl"
CONFIG = Path(__file__).resolve().parents[1] / "reports/02-fiqa-hybrid/config.json"
DOCS, DIM, MAX_LENGTH, BATCH = 57638, 384, 512, 32
DEPTH, K, RRF_K = 100, 20, 60
K1, B = 1.2, 0.75
WORD = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)?")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def checked_corpus(root, config):
    cfg = read(config)
    require(cfg["documents"] == DOCS and cfg["prefix"] == PREFIX and cfg["max_length"] == MAX_LENGTH
            and cfg["embedding_dim"] == DIM and cfg["batch_size"] == BATCH, "Unexpected BGE protocol")
    require(digest(root / CORPUS) == cfg["input_sha256"]["corpus.jsonl"], "FiQA corpus mismatch")
    for name, sha in cfg["model_sha256"].items():
        require(digest(root / MODEL / name) == sha, f"BGE file changed: {name}")
    corpus = read_texts(root / CORPUS, passages=True)
    require(len(corpus) == DOCS, "Incomplete corpus")
    return corpus, cfg


def load_encoder(root):
    import torch
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(root / MODEL, local_files_only=True)
    model = AutoModel.from_pretrained(root / MODEL, local_files_only=True, use_safetensors=True,
                                     attn_implementation="eager").float().cpu().eval()
    return tok, model


def shard_file(folder, index, parts):
    return folder / "parts" / f"vectors-{index}-of-{parts}.npz"


def build_shard(root, config, index, parts):
    require(0 <= index < parts <= DOCS, "Invalid shard")
    start = time.perf_counter()
    corpus, _ = checked_corpus(root, config)
    ids = list(corpus)[index::parts]
    path = shard_file(root / OUT, index, parts)
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Encoding shard {index + 1}/{parts}, {len(ids)} documents", flush=True)
    tok, model = load_encoder(root)
    vectors = encode([corpus[d] for d in ids], tok, model, batch_size=BATCH,
                     device="cpu", max_length=MAX_LENGTH).numpy()
    require(vectors.shape == (len(ids), DIM) and vectors.dtype == np.float32, "Invalid BGE shape")
    tmp = path.with_suffix(".part")
    with tmp.open("wb") as stream:
        np.savez(stream, ids=ids, vectors=vectors, config_sha256=digest(config))
    tmp.replace(path)
    print(f"Shard {index + 1} written in {time.perf_counter() - start:.2f}s", flush=True)


def tokenize(text):
    return WORD.findall(text.lower())


class BM25:
    """English lexical index with one posting (row, term frequency) per matching document."""

    def __init__(self, vocab, lengths, offsets, postings):
        n = len(lengths)
        require(n and len(vocab) and len(set(vocab)) == len(vocab), "Empty or duplicated vocabulary")
        require(offsets.shape == (len(vocab) + 1,) and offsets[0] == 0 and offsets[-1] == len(postings)
                and np.all(np.diff(offsets) > 0), "Bad posting offsets")
        require(postings.shape == (len(postings), 2) and postings.min() >= 0
                and postings[:, 0].max() < n and postings[:, 1].min() > 0, "Bad posting")
        require(np.array_equal(np.bincount(postings[:, 0], weights=postings[:, 1], minlength=n), lengths),
                "Term counts do not reproduce document lengths")
        self.terms = {word: i for i, word in enumerate(vocab)}
        self.lengths, self.offsets, self.postings = lengths, offsets, postings
        self.norm = K1 * (1 - B + B * lengths / lengths.mean())

    @classmethod
    def build(cls, texts):
        lists = defaultdict(lambda: array("I"))
        lengths = []
        for i, text in enumerate(texts):
            words = tokenize(text)
            lengths.append(len(words))
            for word, frequency in Counter(words).items():
                lists[word].extend((i, frequency))
        require(lists, "No English terms")
        vocab = list(lists)
        offsets = np.cumsum([0] + [len(v) // 2 for v in lists.values()], dtype=np.int64)
        postings = np.concatenate([np.asarray(v, dtype=np.int32) for v in lists.values()]).reshape(-1, 2)
        return cls(vocab, np.array(lengths, dtype=np.int32), offsets, postings)

    def save(self, path):
        vocab = np.frombuffer(json.dumps(list(self.terms)).encode(), dtype=np.uint8)
        with path.open("wb") as stream:
            np.savez(stream, vocabulary=vocab, lengths=self.lengths, offsets=self.offsets, postings=self.postings)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            return cls(json.loads(data["vocabulary"].tobytes()), data["lengths"], data["offsets"], data["postings"])

    def search(self, ids, query, depth=DEPTH):
        require(len(ids) == len(self.lengths) and depth > 0, "Incompatible document rows or depth")
        scores = np.zeros(len(ids), dtype=np.float64)
        for word in dict.fromkeys(tokenize(query)):
            term = self.terms.get(word)
            if term is None:
                continue
            a, b = self.offsets[term:term + 2]
            rows, tf = self.postings[a:b].T
            df = len(rows)
            idf = math.log1p((len(ids) - df + 0.5) / (df + 0.5))
            scores[rows] += idf * (K1 + 1) * tf / (tf + self.norm[rows])
        # Never promote zero-score documents to fill a short lexical list.
        top = sorted(np.flatnonzero(scores > 0), key=lambda i: (scores[i], ids[i]), reverse=True)[:depth]
        return {ids[i]: float(scores[i]) for i in top}


def candidates(sparse, dense):
    """Align raw scores and one-based ranks after RRF. A missing rank is zero."""
    def ranked(run):
        require(all(isinstance(d, str) and math.isfinite(s) for d, s in run.items()), "Bad retrieval run")
        return {d: i for i, d in enumerate(sorted(run, key=lambda d: (run[d], d), reverse=True)[:DEPTH], 1)}
    left, right = ranked(sparse), ranked(dense)
    top = list(fuse(left, right, RRF_K))[:K]
    require(len(top) == K, "Need 20 candidates")
    positions = {d: [left.get(d, 0), right.get(d, 0)] for d in top}
    evidence = {d: [sparse[d] if d in left else None, dense[d] if d in right else None] for d in top}
    return positions, evidence


def check_vectors(vectors, n):
    require(vectors.shape == (n, DIM) and vectors.dtype == np.float32
            and np.allclose(np.linalg.norm(vectors, axis=1), 1, rtol=0, atol=1e-5), "Invalid CLS vectors")


def merge_vectors(folder, ids, parts, config_sha):
    require(1 <= parts <= len(ids), "Invalid number of shards")
    vectors = np.empty((len(ids), DIM), dtype=np.float32)
    for index in range(parts):
        with np.load(shard_file(folder, index, parts), allow_pickle=False) as data:
            expected = ids[index::parts]
            require(data["config_sha256"].item() == config_sha and data["ids"].tolist() == expected,
                    f"Wrong config or document order in shard {index}")
            block = data["vectors"]
            check_vectors(block, len(expected))
            vectors[index::parts] = block
    return vectors


FILES = ("ids.json", "dense.npy", "bm25.npz")
RULES = dict(pattern=WORD.pattern, lowercase=True, distinct_query_terms=True, k1=K1, b=B,
             ties="descending string document ID", dense_prefix=PREFIX, max_length=MAX_LENGTH,
             source_depth=DEPTH, candidates=K, rrf_k=RRF_K)


def merge(root, config, parts):
    corpus, cfg = checked_corpus(root, config)
    folder, ids = root / OUT, list(corpus)
    vectors = merge_vectors(folder, ids, parts, digest(config))
    print("Building BM25 from the same ordered FiQA documents", flush=True)
    sparse = BM25.build(corpus.values())
    write_json(folder / "ids.json", ids)
    with (folder / "dense.npy.part").open("wb") as stream:
        np.save(stream, vectors, allow_pickle=False)
    (folder / "dense.npy.part").replace(folder / "dense.npy")
    sparse.save(folder / "bm25.npz.part")
    (folder / "bm25.npz.part").replace(folder / "bm25.npz")
    manifest = dict(documents=len(ids), dimension=DIM, dtype="float32", vocabulary=len(sparse.terms),
                    postings=len(sparse.postings), rules=RULES, config_sha256=digest(config),
                    corpus_sha256=cfg["input_sha256"]["corpus.jsonl"], model_sha256=cfg["model_sha256"],
                    files={name: digest(folder / name) for name in FILES})
    write_json(folder / "manifest.json", manifest, pretty=True)
    print(f"Indexed {len(ids)} documents, {len(sparse.terms)} terms, {len(sparse.postings)} postings")


class LiveIndex:
    """Load once per CPU worker. Returns two aligned dictionaries in hybrid top-20 order."""

    def __init__(self, root):
        import torch
        root = Path(root)
        folder = root / OUT
        meta = read(folder / "manifest.json")
        require(meta["documents"] == DOCS and meta["dimension"] == DIM and meta["rules"] == RULES
                and meta["dtype"] == "float32", "Index protocol mismatch")
        require(meta["corpus_sha256"] == digest(root / CORPUS), "FiQA corpus mismatch")
        for name, sha in meta["model_sha256"].items():
            require(digest(root / MODEL / name) == sha, f"BGE file changed: {name}")
        require(meta["files"] == {name: digest(folder / name) for name in FILES}, "Index digest mismatch")
        self.ids = read(folder / "ids.json")
        require(len(self.ids) == len(set(self.ids)) == DOCS, "Bad document IDs")
        self.sparse = BM25.load(folder / "bm25.npz")
        require(len(self.sparse.lengths) == DOCS and len(self.sparse.terms) == meta["vocabulary"]
                and len(self.sparse.postings) == meta["postings"], "Sparse index mismatch")
        vectors = np.load(folder / "dense.npy", allow_pickle=False)
        check_vectors(vectors, DOCS)
        self.vectors = torch.from_numpy(vectors)
        self.tok, self.model = load_encoder(root)

    def retrieve(self, query):
        require(isinstance(query, str) and tokenize(query), "Expected a non-empty English query")
        query = query.strip()
        sparse = self.sparse.search(self.ids, query)
        vec = encode([query], self.tok, self.model, batch_size=1, device="cpu", max_length=MAX_LENGTH, query=True)
        dense = exact_search(["query"], vec, self.ids, self.vectors, depth=DEPTH, block_size=2048)["query"]
        return candidates(sparse, dense)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--config", type=Path, default=CONFIG)
    p.add_argument("--parts", type=int, default=4)
    op = p.add_mutually_exclusive_group(required=True)
    op.add_argument("--shard", type=int)
    op.add_argument("--merge", action="store_true")
    op.add_argument("--query", help="Try one English query against the finished local index")
    a = p.parse_args()
    if a.query is not None:
        pos, evidence = LiveIndex(a.root).retrieve(a.query)
        print(json.dumps({"positions": pos, "evidence": evidence}, indent=2, allow_nan=False))
    elif a.merge:
        merge(a.root, a.config, a.parts)
    else:
        build_shard(a.root, a.config, a.shard, a.parts)
