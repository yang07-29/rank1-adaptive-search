"""Matched perturbation: keep all documents and erase only selected bodies at retrieval time."""

import argparse
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np

from .contamination import banner
from .freeze import pack_orders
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
from .learn_pool import differences, features, fit, order
from .pools import rrf
from .runtime import lexical
from hybrid import encode, exact_search
from live_index import BM25, load_encoder

ARMS = ("original", "hidden", "matched")
METHODS = ("dense", "rrf", "fixed", "refit")


def match(ids, markers, length, title):
    """Greedy 1:1 matching without replacement, within a single forum. No query features."""
    require(len(length) == len(title) == len(ids) == len(set(ids)), "Different row identities")
    require(set(markers) <= set(ids) and len(markers) * 2 <= len(ids), "No eligible controls")
    require(np.all(length >= title) and np.all(title >= 0), "Invalid token count")
    index = {d: i for i, d in enumerate(ids)}
    body = length - title
    controls = sorted(set(ids) - set(markers))
    candidates = np.asarray([index[k] for k in controls], dtype=np.int64)
    u, v = np.log1p(body.astype(np.float64)), np.log1p(title.astype(np.float64))
    u0, v0 = u[candidates], v[candidates]
    taken = np.zeros(len(candidates), dtype=bool)
    pairs = []
    for d in sorted(markers):
        i = index[d]
        dist = np.abs(u0 - u[i]) + 0.25 * np.abs(v0 - v[i])
        dist[taken] = np.inf
        slot = int(np.argmin(dist))
        j = int(candidates[slot])
        require(np.isfinite(dist[slot]), "Control set exhausted")
        taken[slot] = True
        pairs.append([d, ids[j], int(body[i]), int(body[j]), int(title[i]), int(title[j])])
    return pairs


def retrieve(root, g, encoder):
    import torch

    folder = root / OUT
    start = perf_counter()
    split = selected(root)[g]
    qids = split["dev"] + split["test"]
    titles, docs = corpus(root, g)
    ids = list(docs)
    src = folder / "index" / g
    texts = questions(root, g)
    for name in ("bm25-full", "bm25-title", "bge-full", "bge-title"):
        require(
            read(src / (name + ".json"))["ids_sha256"] == fingerprint(ids),
            "Wrong document row identity",
        )
    title_lengths = BM25.load(src / "bm25-title.npz").lengths
    index = BM25.load(src / "bm25-full.npz")
    marked = {d for d in ids if banner(docs[d][len(titles[d]) :])}
    pairs = match(ids, marked, index.lengths, title_lengths)
    public = read(folder / "release/flags.json.gz")["metadata"][g]
    require(len(pairs) == public["banner_documents"], "Marker definition changed")
    masks = dict(original=set(), hidden=marked, matched={x[1] for x in pairs})
    require(len(masks["matched"]) == len(marked) and not masks["matched"] & marked, "Repeated control")
    queries = encode(
        [texts[q] for q in qids], *encoder, batch_size=32, device="cpu", max_length=512, query=True
    )
    qnorm = torch.linalg.vector_norm(queries, dim=1)
    require(torch.allclose(qnorm, torch.ones_like(qnorm), atol=1e-4), "Invalid query vectors")
    full = np.load(src / "bge-full.npy", allow_pickle=False)
    short = np.load(src / "bge-title.npy", allow_pickle=False)
    require(full.shape == short.shape == (len(ids), 384), "Wrong corpus embeddings")
    reference = read(src / "bm25-full.json.gz")
    lookup = {d: i for i, d in enumerate(ids)}
    result = {}
    traces = {}
    for arm in ARMS:
        tick = perf_counter()
        cut = masks[arm]
        changed = sorted(lookup[d] for d in cut)
        vectors = full.copy()
        if cut:
            vectors[changed] = short[changed]
            index = BM25.build(titles[d] if d in cut else docs[d] for d in ids)
            require(
                np.array_equal(index.lengths[changed], title_lengths[changed]), "Unremoved body tokens"
            )
        raw = exact_search(
            qids, queries, ids, torch.from_numpy(vectors), depth=101, block_size=len(ids)
        )
        dense = {q: dict([(d, v) for d, v in row.items() if d != q][:100]) for q, row in raw.items()}
        token = {q: lexical(index, ids, texts[q], q) for q in qids}
        if arm == "original":
            require(
                all(list(token[q].items()) == list(reference[q].items()) for q in qids), "Changed BM25"
            )
        require(
            all(q not in token[q] and q not in dense[q] and len(dense[q]) == 100 for q in qids),
            "Incorrect control candidates",
        )
        result[arm] = {q: [token[q], dense[q]] for q in qids}
        traces[arm] = dict(
            censored=len(cut), seconds=perf_counter() - tick, rankings=fingerprint(result[arm])
        )
        print(g, arm, traces[arm]["censored"], round(traces[arm]["seconds"], 2), flush=True)
    path = folder / "pressure" / (g + ".json.gz")
    write(path, dict(pairs=pairs, times=traces, lists=result, elapsed=perf_counter() - start))
    write(path.with_suffix(".done"), dict(sha=digest(path)))


def load_run(folder, g):
    path = folder / "pressure" / (g + ".json.gz")
    require(read(path.with_suffix(".done"))["sha"] == digest(path), "Incomplete perturbation job")
    return read(path)


def train(dev):
    y = read(REPO / "reports/24-cqa/judgments.json")["positives"]
    trained = {}
    for arm in ARMS:
        examples = defaultdict(list)
        seen = set()
        for g, rows in dev.items():
            for q, opts in rows.items():
                key = g + "/" + q
                pairs = differences(*features(opts[arm]), y[key])
                examples[g].append(pairs)
                seen.add(key)
        require(seen == set(y), "Unexpected development queries")
        trained[arm] = fit(examples)
    return trained


def compare(runs, fixed, refit):
    ids, x = features(runs)
    return dict(
        dense=list(runs[1])[:20],
        rrf=rrf(runs, [1, 1]),
        fixed=order(ids, x @ fixed),
        refit=order(ids, x @ refit),
    )


def sources():
    return {
        k: digest(Path(__file__).parent / (k + ".py"))
        for k in ("contamination", "no_banner", "learn_pool", "runtime", "pools")
    }


def freeze(root):
    folder = root / OUT
    release = folder / "release"
    dev, trace = {}, {}
    splits = selected(root)
    for g, s in splits.items():
        runs = load_run(folder, g)
        trace[g] = {k: v for k, v in runs.items() if k != "lists"}
        dev[g] = {q: {a: runs["lists"][a][q] for a in ARMS} for q in s["dev"]}
    require(sum(len(v["pairs"]) for v in trace.values()) == 5656, "Incomplete matching")
    write(release / "body-development.json.gz", dev)
    trained = train(dev)
    config = read(folder / "joint/dev.json")
    fixed = config["final"]["linear_full"]["weights"]
    names = [f"{a}-{m}" for a in ARMS for m in METHODS]
    rankings = {}
    for g, s in splits.items():
        runs = load_run(folder, g)
        out = {}
        for q in s["test"]:
            choices = {}
            for a in ARMS:
                full = compare(runs["lists"][a][q], fixed, trained[a]["weights"])
                for m, row in full.items():
                    require(len(row) == len(set(row)) == 20 and q not in row, "Invalid rank IDs")
                    choices[f"{a}-{m}"] = row
            require(names == list(choices), "Policy order changed")
            out[q] = pack_orders(choices)
        rankings[g] = out
        print(g, len(out), flush=True)
    write(release / "body-orders.json.gz", dict(names=names, queries=rankings))
    write(release / "body-retrieval.json.gz", dict(groups=trace, trained=trained))
    files = {
        name: digest(release / name)
        for name in (
            "flags.json.gz",
            "body-retrieval.json.gz",
            "body-development.json.gz",
            "body-orders.json.gz",
        )
    }
    snapshot = dict(
        files=files,
        source=sources(),
        joint=fingerprint(config),
        split=digest(folder / "split.json"),
        primary=["hidden-refit", "hidden-rrf"],
    )
    write(release / "body-frozen.json", snapshot)
    print("Body freeze", digest(release / "body-frozen.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["collect", "freeze", "all"])
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--group", choices=GROUPS, nargs="+")
    a = p.parse_args()
    if a.stage in ["collect", "all"]:
        encoder = load_encoder(a.root)
        for site in a.group or GROUPS:
            retrieve(a.root, site, encoder)
    if a.stage in ["freeze", "all"]:
        require(not a.group, "Freeze requires all the forums")
        freeze(a.root)
