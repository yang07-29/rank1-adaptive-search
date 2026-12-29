"""Paired warm CPU timings through the same retrieval path as the API. No qrels access."""

import argparse
from pathlib import Path
import random
from statistics import median
from time import perf_counter

from . import backend
from .io import GROUPS, OUT, digest, fingerprint, read, require, selected, questions, write
from .runtime import Corpus, Search


def sources():
    folder = Path(__file__).parent
    return {
        p: digest(folder / (p + ".py")) for p in ("runtime", "backend", "index_trial", "learn_pool")
    }


def build(root, groups):
    for g in groups:
        data = Corpus(root, g)
        info = backend.build(data.folder, data.ids, data.embeddings)
        print("Built", g, info["bytes"], round(info["seconds"], 1), flush=True)


def paired(engine, indices, text, qid, rng):
    order = ["flat", "hnsw"]
    rng.shuffle(order)
    result = dict(first=order[0])
    for name in order:
        engine.data.index = indices[name]
        start = perf_counter()
        ((docs, _),) = engine.retrieve([text], [qid])
        elapsed = 1000 * (perf_counter() - start)
        require(len(set(docs)) == len(docs) == 20 and qid not in docs, "Bad live retrieval")
        result[name] = dict(ms=elapsed, ids=docs)
    return result


def run(root):
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    faiss = backend.faiss_lib()
    folder = root / OUT
    proof = folder / "release"
    config = read(folder / "joint" / "dev.json")
    if (proof / "joint-dev.json").exists():
        require(read(proof / "joint-dev.json") == config, "Different deployed retrieval model")
    else:
        write(proof / "joint-dev.json", config)
    engine = Search(root, "cpu", retrieval_only=True, release=proof)
    split = selected(root)
    rng = random.Random(42)
    stats, rows = {}, {}
    for g in GROUPS:
        engine.open(g)
        data = engine.data
        stats[g] = read(data.folder / backend.META)
        indices = {
            name: backend.load(data.folder, data.ids, data.embeddings, name)
            for name in ("flat", "hnsw")
        }
        texts = questions(root, g)
        for q in split[g]["dev"][:3]:
            paired(engine, indices, texts[q], q, rng)
        rows[g] = {q: paired(engine, indices, texts[q], q, rng) for q in split[g]["test"]}
        print(
            g,
            len(rows[g]),
            *(round(median(r[k]["ms"] for r in rows[g].values()), 3) for k in ("flat", "hnsw")),
            flush=True,
        )
        del data, indices
    require(sum(map(len, rows.values())) == 12497, "Incomplete speed study")
    write(proof / "index-orders.json.gz", dict(rows=rows, graphs=stats))
    spec = dict(
        faiss=faiss.__version__,
        torch=torch.__version__,
        threads=1,
        seed=42,
        warmup=3,
        sources=sources(),
        files={"index-orders.json.gz": digest(proof / "index-orders.json.gz")},
        joint=fingerprint(config),
        split=digest(folder / "split.json"),
        tolerance=0.001,
    )
    write(proof / "index-frozen.json", spec)
    print("Index freeze", digest(proof / "index-frozen.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["build", "pair"])
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--group", nargs="+", choices=GROUPS)
    a = p.parse_args()
    if a.stage == "build":
        build(a.root, a.group or GROUPS)
    else:
        require(a.group is None, "Cannot restrict the held-out study")
        run(a.root)
