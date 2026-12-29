"""Does an approximate graph help at 17k–68k documents per forum? Development queries only."""

import argparse
from pathlib import Path
import random
from time import perf_counter

import numpy as np

from .io import GROUPS, OUT, REPO, corpus, fingerprint, questions, read, require, selected, write
from .policy import utility
from hybrid import encode
from live_index import load_encoder

SETTINGS = (100, 200, 400)
M, BUILD = 32, 160


def stats(values):
    return dict(
        mean=float(np.mean(values)), p50=float(np.median(values)), p95=float(np.quantile(values, 0.95))
    )


def search(index, q, ids, qid):
    start = perf_counter()
    values, neighbors = index.search(q, 101)
    elapsed = (perf_counter() - start) * 1000
    found = [
        (ids[i], float(v))
        for i, v in zip(neighbors[0], values[0], strict=True)
        if i >= 0 and ids[i] != qid
    ]
    found.sort(key=lambda x: (x[1], x[0]), reverse=True)
    require(len(found) >= 100, "Incomplete graph search")
    return [d for d, _ in found[:100]], elapsed


def measure(root):
    import faiss

    faiss.omp_set_num_threads(1)
    tok, model = load_encoder(root)
    rng = random.Random(42)
    results, meta = {}, {}
    labels = read(REPO / "reports/24-cqa/judgments.json")["positives"]
    splits = selected(root)
    for g in GROUPS:
        folder = root / OUT / "index" / g
        ids = list(corpus(root, g)[0])
        qids = splits[g]["dev"]
        texts = questions(root, g)
        query = encode(
            [texts[q] for q in qids],
            tok,
            model,
            batch_size=32,
            device="cpu",
            max_length=512,
            query=True,
        )
        query = np.ascontiguousarray(query.numpy(), dtype=np.float32)
        require(
            fingerprint(ids) == read(folder / "bge-full.json")["ids_sha256"], "Document row mismatch"
        )
        vectors = np.load(folder / "bge-full.npy", allow_pickle=False)
        dim = vectors.shape[1]
        exact = faiss.IndexFlatIP(dim)
        start = perf_counter()
        exact.add(vectors)
        exact_time = perf_counter() - start
        graph = faiss.IndexHNSWFlat(dim, M, faiss.METRIC_INNER_PRODUCT)
        graph.hnsw.efConstruction = BUILD
        start = perf_counter()
        graph.add(vectors)
        build = perf_counter() - start
        meta[g] = dict(
            documents=len(ids),
            build_seconds=build,
            flat_build_seconds=exact_time,
            graph_bytes=len(faiss.serialize_index(graph)),
            flat_bytes=len(faiss.serialize_index(exact)),
        )
        # One warm-up and five interleaved single-query measurements for each method.
        methods = ["flat"] + [str(v) for v in SETTINGS]
        for method in methods:
            if method != "flat":
                graph.hnsw.efSearch = int(method)
            search(exact if method == "flat" else graph, query[:1], ids, qids[0])
        for i, q in enumerate(qids):
            times = {k: [] for k in methods}
            rankings = {}
            for rep in range(5):
                schedule = methods.copy()
                rng.shuffle(schedule)
                for method in schedule:
                    if method != "flat":
                        graph.hnsw.efSearch = int(method)
                    top, ms = search(exact if method == "flat" else graph, query[i : i + 1], ids, q)
                    if rep:
                        require(top == rankings[method], "Index search not repeatable")
                    rankings[method] = top
                    times[method].append(ms)
            rel = labels[g + "/" + q]
            ref = rankings["flat"]
            results[g + "/" + q] = {
                k: dict(
                    ms=float(np.median(times[k])),
                    overlap100=len(set(v) & set(ref)) / 100,
                    overlap20=len(set(v[:20]) & set(ref[:20])) / 20,
                    recall20=len(set(v[:20]) & set(rel)) / len(rel),
                    ndcg10=utility(v, rel),
                )
                for k, v in rankings.items()
            }
        print(g, meta[g], flush=True)
    summary = {
        m: {k: stats([row[m][k] for row in results.values()]) for k in results[next(iter(results))][m]}
        for m in methods
    }
    require(len(results) == 648, "Unexpected query count")
    out = dict(
        faiss=faiss.__version__,
        threads=1,
        M=M,
        efConstruction=BUILD,
        efSearch=SETTINGS,
        metadata=meta,
        summary=summary,
        queries=results,
    )
    write(root / OUT / "ann.json.gz", out)
    print("FAISS", [(m, d["ms"]["p50"], d["overlap100"]["mean"]) for m, d in summary.items()])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    measure(p.parse_args().root)
