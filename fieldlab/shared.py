"""Score each (checkpoint, view, query, document) at most once across candidate pools."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .decoder import score
from .io import GROUPS, OUT, digest, fingerprint, read, require, write
from .predict import CE, cached, load_ce, plan, qwen, records, score_ce


def align(plans):
    """Build a stable union and the inverse maps. Validate before seeing any scores."""
    order = list(next(iter(plans.values())))
    index, mapping = {}, {}
    for name, calls in plans.items():
        require(list(calls) == order, "Questions do not align")
        require(
            all(q not in ids and len(set(ids)) == len(ids) == 10 for q, ids in calls.items()),
            "Bad plan",
        )
        mapping[name] = [index.setdefault((q, d), len(index)) for q, ids in calls.items() for d in ids]
    return list(index), mapping


def aligned_tokens(folder, group, view, plans, mapping, size):
    union = [None] * size
    clipped = {}
    for name, calls in plans.items():
        rows, clipped[name] = cached(folder / "tokens" / f"{name}-{view}", group, calls)
        for i, r in zip(mapping[name], rows, strict=True):
            if union[i] is None:
                union[i] = r
            else:
                require(union[i] == r, "Cache reuse requires identical token inputs")
    require(all(union), "Hole in the union")
    return union, clipped


def reslice(calls, indices, logits, tokens):
    require(
        len(indices) == 10 * len(calls) and len(set(indices)) == len(indices), "Invalid inverse map"
    )
    return {
        q: dict(
            scores=[logits[k] for k in indices[10 * i : 10 * i + 10]],
            tokens=[tokens[k] for k in indices[10 * i : 10 * i + 10]],
        )
        for i, q in enumerate(calls)
    }


def run(root, kind, view, pools):
    folder = root / OUT
    start = perf_counter()
    require(pools and len(set(pools)) == len(pools), "Repeated pool")
    outputs = {p: folder / "scores" / f"{p}-{view}-{kind}" for p in pools}
    require(not any((v / "run.json").exists() for v in outputs.values()), "Already completed a pool")
    cross = kind in read(CE)
    if cross:
        tok, model = load_ce(root, kind)
    else:
        tok, model, head = qwen(root, kind)
    traces = {p: {} for p in pools}
    bill = {}
    from .manual import manual_scores

    manual_scores(root, kind, view, tok, model, None if cross else head)
    torch.cuda.reset_peak_memory_stats()
    for g in GROUPS:
        plans = {p: plan(root, g, p) for p in pools}
        keys, mapping = align(plans)
        if cross:
            merged = {q: [] for q in plans[pools[0]]}
            for q, d in keys:
                merged[q].append(d)
            contents = records(root, g, merged, view)
            text_by_key = dict(
                zip(((q, d) for q, ids in merged.items() for d in ids), contents, strict=True)
            )
            logits, rows, info = score_ce(tok, model, [text_by_key[k] for k in keys])
            clipped = {p: None for p in pools}
        else:
            rows, clipped = aligned_tokens(folder, g, view, plans, mapping, len(keys))
            logits, info = score(model, head, rows, tok.pad_token_id)
        require(len(logits) == len(keys) == len(rows) and np.isfinite(logits).all(), "Bad score vector")
        lengths = list(map(len, rows))
        bill[g] = dict(
            **info, union_sha256=fingerprint(keys), reused=sum(map(len, mapping.values())) - len(keys)
        )
        for p, calls in plans.items():
            path = outputs[p] / f"{g}.json.gz"
            write(path, reslice(calls, mapping[p], logits, lengths))
            traces[p][g] = dict(
                calls=fingerprint(calls),
                scores_sha256=digest(path),
                pairs=len(mapping[p]),
                tokens=sum(lengths[i] for i in mapping[p]),
                clipped=clipped[p],
            )
        print(g, kind, info, "reused", bill[g]["reused"], flush=True)
        del rows
    key = f"{'+'.join(pools)}-{view}-{kind}"
    run = dict(
        kind=kind,
        view=view,
        pools=pools,
        dtype=str(model.dtype),
        torch=torch.__version__,
        device=torch.cuda.get_device_name(),
        peak_bytes=torch.cuda.max_memory_allocated(),
        elapsed=perf_counter() - start,
        parameters=sum(p.numel() for p in model.parameters()),
        forums=bill,
    )
    write(folder / "cost" / (key + ".json"), run)
    for p in pools:
        write(
            outputs[p] / "run.json",
            dict(kind=kind, pool=p, view=view, shared_run=key, forums=traces[p]),
        )
    print("Complete", key, run["elapsed"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind")
    p.add_argument("view", choices=["full", "title"])
    p.add_argument("pools", nargs="+", choices=["old", "pool", "joint"])
    p.add_argument("--root", type=Path, default=Path("."))
    a = p.parse_args()
    run(a.root, a.kind, a.view, a.pools)
