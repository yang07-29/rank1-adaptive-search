"""Live, batched retrieval. No benchmark query list, relevance labels or cached reader scores."""

from heapq import nlargest
import math
from time import perf_counter

import numpy as np

from .io import OUT, REPO, corpus, fingerprint, read, require
from . import backend as indices
from .learn_pool import features, order
from .policy import allocate_six, allocate_tokens, estimate, mix, probe
from live_index import BM25, K1, tokenize
from hybrid import encode

POLICIES = ("retrieval", "fixed0", "fixed2", "fixed6", "fixed10", "probe6", "token_cap")


def top_scores(ids, scores, exclude=None, limit=100, positive=False):
    """Select by threshold, resolving boundary ties by descending string ID."""
    require(
        0 < limit <= len(ids) and len(ids) == len(scores) and np.isfinite(scores).all(),
        "Invalid retrieval vector",
    )
    k = min(limit + int(exclude is not None), len(ids))
    cutoff = np.partition(scores, len(scores) - k)[len(scores) - k]
    candidates = np.flatnonzero((scores >= cutoff) & (scores > 0 if positive else True))
    best = nlargest(
        limit, (int(i) for i in candidates if ids[i] != exclude), key=lambda i: (scores[i], ids[i])
    )
    return {ids[i]: float(scores[i]) for i in best}


def lexical(index, ids, text, exclude=None):
    """Identical to the archived BM25 reference, with partial top-k selection."""
    scores = np.zeros(len(ids), dtype=np.float64)
    for word in dict.fromkeys(tokenize(text)):
        term = index.terms.get(word)
        if term is None:
            continue
        a, b = index.offsets[term : term + 2]
        rows, tf = index.postings[a:b].T
        n = len(rows)
        idf = math.log1p((len(ids) - n + 0.5) / (n + 0.5))
        scores[rows] += idf * (K1 + 1) * tf / (tf + index.norm[rows])
    return top_scores(ids, scores, exclude, positive=True)


class Corpus:
    def __init__(self, root, g, backend="exact"):
        self.forum = g
        folder = root / OUT / "index" / g
        self.folder = folder
        self.titles, self.full = corpus(root, g)
        self.ids = list(self.full)
        identity = fingerprint(self.ids)
        for kind in ("bge", "bm25"):
            require(read(folder / f"{kind}-full.json")["ids_sha256"] == identity, "Index rows changed")
        self.bm25 = BM25.load(folder / "bm25-full.npz")
        self.embeddings = np.load(folder / "bge-full.npy", allow_pickle=False, mmap_mode="r")
        require(
            self.embeddings.shape == (len(self.ids), 384) and len(self.bm25.lengths) == len(self.ids),
            "Index dimensions changed",
        )

        self.index = indices.load(folder, self.ids, self.embeddings, backend)

    def retrieve(self, texts, vectors, weights, exclude=None):
        result = []
        skip = exclude if exclude is not None else [None] * len(texts)
        if self.index is None:
            similarities = vectors @ self.embeddings.T
            runs = [top_scores(self.ids, sim, q) for sim, q in zip(similarities, skip, strict=True)]
        else:
            runs = indices.search(self.index, self.ids, vectors, skip)
        for text, dense, q in zip(texts, runs, skip, strict=True):
            sparse = lexical(self.bm25, self.ids, text, q)
            ids, x = features([sparse, dense])
            scores = x @ weights
            docs = order(ids, scores)
            both = [[sparse.get(d), dense.get(d)] for d in docs[:10]]
            result.append((docs, both))
        return result


def budgeted_read(inputs, reader, policy, config):
    """inputs contains candidate order, retrieval features, cheap scores and token IDs.

    The callback receives only newly admitted sequences. No speculative reader
    prefill is allowed. This is the same decision boundary used by the replay.
    """
    require(policy in POLICIES and policy != "retrieval" and inputs, "Invalid live request")
    n = len(inputs)
    variable = policy in ("probe6", "token_cap")
    initial = 2 if variable else int(policy[5:])
    known = [{} for _ in inputs]
    counts = [initial] * n
    passes = []

    def expand(targets):
        todo = []
        for i, (item, count) in enumerate(zip(inputs, targets, strict=True)):
            todo.extend((i, d, item["ids"][d]) for d in item["front"][len(known[i]) : count])
        if not todo:
            return
        values = reader([r for _, _, r in todo])
        require(len(values) == len(todo) and np.isfinite(values).all(), "Reader omitted a score")
        for (i, d, _), score in zip(todo, values, strict=True):
            require(d not in known[i], "Duplicate scoring")
            known[i][d] = float(score)
        passes.append(len(todo))

    expand(counts)
    if variable:
        probes = [
            probe(
                x["key"],
                x["front"],
                x["order"],
                x["fields"],
                x["cheap"],
                [len(x["ids"][d]) for d in x["front"][:10]],
                known[i].__getitem__,
            )
            for i, x in enumerate(inputs)
        ]
        values = estimate(probes, config["probe"])
        counts = (allocate_six if policy == "probe6" else allocate_tokens)(probes, values)
        expand(counts)
    output = []
    for item, count, scored in zip(inputs, counts, known, strict=True):
        visible = item["front"][:count]
        require(list(scored) == visible and count <= 10, "Read barrier failed")
        ranking = mix(item["front"], [scored[d] for d in visible], config["weight"])
        output.append(
            dict(
                ids=ranking,
                bill=len(scored),
                observed=scored,
                tokens=sum(len(item["ids"][d]) for d in visible),
            )
        )
    return output, passes


class Search:
    """One warm instance per device. Load one forum at a time to bound host memory."""

    def __init__(self, root, device="cpu", retrieval_only=False, release=None, backend="exact"):
        from .index import dense_model
        from live_index import load_encoder

        self.root, self.device, self.data = root, device, None
        self.backend = backend
        if release is None:
            release = REPO / "reports/25-fields"
        self.release = release
        joint = read(release / "joint-dev.json")
        require(joint["best"] == "linear_full", "Live index requires the chosen full-text model")
        self.weights = joint["final"]["linear_full"]["weights"]
        self.enc = dense_model(root) if device == "cuda" else load_encoder(root)
        self.cfg = None
        if not retrieval_only:
            from .predict import load_ce, qwen

            self.cfg = read(release / "fitted.json")["config"]
            if self.cfg["front"]:
                _, self.front_view, kind = self.cfg["front"].split("-", 2)
                self.ce = load_ce(root, kind, device)
            _, self.view, kind = self.cfg["reader"].split("-", 2)
            self.reranker = qwen(root, kind, device)

    def open(self, forum):
        if not self.data or self.data.forum != forum:
            self.data = Corpus(self.root, forum, self.backend)
        return self

    def retrieve(self, texts, exclude=None):
        vectors = encode(
            texts, *self.enc, batch_size=64, max_length=512, device=self.device, query=True
        )
        return self.data.retrieve(texts, vectors.numpy(), self.weights, exclude)

    def front(self, texts, candidates):
        from .predict import score_ce

        scores = [0.0] * (10 * len(texts))
        bill = {"pairs": 0, "tokens": 0}
        if self.cfg and self.cfg["front"]:
            docs = self.data.titles if self.front_view == "title" else self.data.full
            records = [
                (q, docs[d]) for q, (ids, _) in zip(texts, candidates, strict=True) for d in ids[:10]
            ]
            scores, _, bill = score_ce(*self.ce, records)
        output = []
        for i, (ids, fields) in enumerate(candidates):
            cheap = scores[10 * i : 10 * i + 10]
            front = mix(ids, cheap, self.cfg["front_weight"]) if self.cfg else ids
            output.append(dict(key=str(i).zfill(5), order=ids, fields=fields, front=front, cheap=cheap))
        return output, bill

    def tokenize(self, texts, items):
        from .decoder import tokenize as encode_prompts

        docs = self.data.titles if self.view == "title" else self.data.full
        records = [(q, docs[d]) for q, x in zip(texts, items, strict=True) for d in x["front"][:10]]
        rows, clipped = encode_prompts(self.reranker[0], records, 4096 if self.view == "full" else 256)
        for i, x in enumerate(items):
            x["ids"] = dict(zip(x["front"][:10], rows[i * 10 : i * 10 + 10], strict=True))
        return clipped

    def reader(self, rows):
        from .decoder import score

        tok, base, head = self.reranker
        values, _ = score(base, head, rows, tok.pad_token_id)
        return values

    def rank(self, texts, policy, limit=5):
        require(
            self.data and policy in POLICIES and 1 <= limit <= 10 and 1 <= len(texts) <= 64,
            "Bad request",
        )
        require(all(isinstance(q, str) and 0 < len(q.strip()) <= 300 for q in texts), "Bad query")
        require(policy == "retrieval" or self.cfg, "This instance only supports retrieval")
        start = perf_counter()
        candidates = self.retrieve(texts)
        retrieved = perf_counter()
        if policy == "retrieval":
            outputs = [dict(ids=ids, observed={}, tokens=0, bill=0) for ids, _ in candidates]
            passes = []
            bill = dict(pairs=0, tokens=0)
            prepared = retrieved
        else:
            items, bill = self.front(texts, candidates)
            if policy != "fixed0":
                self.tokenize(texts, items)
            prepared = perf_counter()
            outputs, passes = budgeted_read(items, self.reader, policy, self.cfg)
        done = perf_counter()
        results = []
        for (initial, _), row in zip(candidates, outputs, strict=True):
            hits = [
                dict(
                    id=d,
                    title=self.data.titles[d],
                    rank=i + 1,
                    initial_rank=initial.index(d) + 1,
                    read=d in row["observed"],
                )
                for i, d in enumerate(row["ids"][:limit])
            ]
            results.append(dict(hits=hits, reader_calls=row["bill"], reader_tokens=row["tokens"]))
        return dict(
            forum=self.data.forum,
            policy=policy,
            results=results,
            cost=dict(
                front_pairs=bill["pairs"],
                front_tokens=bill["tokens"],
                passes=passes,
                reader_pairs=sum(passes),
                reader_tokens=sum(x["tokens"] for x in outputs),
            ),
            milliseconds=dict(
                retrieve=1000 * (retrieved - start),
                prepare=1000 * (prepared - retrieved),
                reader=1000 * (done - prepared),
                total=1000 * (done - start),
            ),
        )
