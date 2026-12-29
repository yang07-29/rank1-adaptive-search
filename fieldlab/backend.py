"""Persist only locally built FAISS graphs beside their checked source vectors."""

from time import perf_counter
import numpy as np

from .io import digest, fingerprint, read, require, write

BACKENDS = ("exact", "flat", "hnsw")
M, CONSTRUCTION, EF = 32, 160, 200
GRAPH = "bge-full.hnsw"
META = GRAPH + ".json"


def neighbors(ids, distances, indices, exclude, depth=100):
    """Sort only the visited shortlist. A FAISS -1 must never address the last item."""
    require(len(distances) == len(indices) and depth > 0, "Invalid nearest-neighbor output")
    candidates = {}
    for index, value in zip(indices, distances, strict=True):
        if index == -1:
            continue
        require(0 <= index < len(ids) and np.isfinite(value), "Invalid FAISS row")
        if ids[index] != exclude:
            candidates[ids[index]] = float(value)
    require(len(candidates) >= depth, "Short FAISS candidate list")
    order = sorted(candidates, key=lambda d: (candidates[d], d), reverse=True)
    return {d: candidates[d] for d in order[:depth]}


def faiss_lib():
    import faiss

    faiss.omp_set_num_threads(1)
    return faiss


def source(folder, ids):
    return dict(
        ids=fingerprint(ids),
        vectors=digest(folder / "bge-full.npy"),
        postings=digest(folder / "bm25-full.npz"),
        rows=len(ids),
        M=M,
        efConstruction=CONSTRUCTION,
        efSearch=EF,
    )


def build(folder, ids, vectors):
    faiss = faiss_lib()
    require(vectors.dtype == np.float32 and vectors.shape == (len(ids), 384), "Wrong embeddings")
    require(
        np.isfinite(vectors).all() and np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4),
        "Graph requires unit-normalized vectors",
    )
    src = source(folder, ids)
    index = faiss.IndexHNSWFlat(384, M, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = CONSTRUCTION
    index.hnsw.efSearch = EF
    start = perf_counter()
    index.add(np.ascontiguousarray(vectors))
    seconds = perf_counter() - start
    temporary = folder / (GRAPH + ".part")
    faiss.write_index(index, str(temporary))
    temporary.replace(folder / GRAPH)
    data = dict(
        source=src,
        faiss=faiss.__version__,
        seconds=seconds,
        bytes=(folder / GRAPH).stat().st_size,
        graph=digest(folder / GRAPH),
    )
    write(folder / META, data)
    return data


def verify_local(folder, ids):
    # Consistency checks, not authentication. Never load an untrusted graph or manifest.
    meta = read(folder / META)
    require(meta["source"] == source(folder, ids), "Vector, postings or row identity changed")
    require(digest(folder / GRAPH) == meta["graph"], "Index digest mismatch")
    return meta


def load(folder, ids, vectors, backend):
    require(backend in BACKENDS, "Unknown index")
    if backend == "exact":
        return None
    faiss = faiss_lib()
    if backend == "flat":
        index = faiss.IndexFlatIP(384)
        index.add(np.ascontiguousarray(vectors))
    else:
        meta = verify_local(folder, ids)
        require(meta["faiss"] == faiss.__version__, "FAISS version changed. Rebuild the local index.")
        index = faiss.read_index(str(folder / GRAPH))
        require(isinstance(index, faiss.IndexHNSWFlat), "Invalid graph class")
        index.hnsw.efSearch = EF
    require(
        index.ntotal == len(ids) and index.d == 384 and index.metric_type == faiss.METRIC_INNER_PRODUCT,
        "Unexpected index type or dimensions",
    )
    return index


def search(index, ids, vectors, skip):
    require(len(vectors) == len(skip) > 0, "Inconsistent FAISS request")
    # Uvicorn can run requests on a thread different from the thread that loaded the index.
    faiss_lib()
    scores, indices = index.search(np.ascontiguousarray(vectors, dtype=np.float32), 101)
    return [neighbors(ids, row, idx, q) for row, idx, q in zip(scores, indices, skip, strict=True)]
