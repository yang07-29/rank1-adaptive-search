"""Mine unjudged AskUbuntu training negatives and compare unscreened vs teacher-vetoed mining."""

import argparse
from pathlib import Path
from statistics import fmean
from time import monotonic

import torch
from .ask import documents
from .index import dense_model
from .io import OUT, fingerprint, norm, read, require, write
from .predict import load_ce, score_ce
from hybrid import encode, exact_search

MINED, MARGIN = 8, 2.0
SOURCES = ("random", "mined", "screened")


def shortlist(q, seeded, ranking, pool, titles, n=MINED):
    seen = {norm(titles[d]) for d in [q] + seeded}
    result = []
    for d in ranking:
        value = norm(titles[d])
        if pool[d] == pool[q] or value in seen:
            continue
        seen.add(value)
        result.append(d)
        if len(result) == n:
            break
    require(len(result) == n, "Not enough component-safe neighbors")
    return result


def screen(ids, logits, fallback):
    """Conservative veto, not a guarantee. Never treat the teacher as human ground truth."""
    require(len(ids) + 1 == len(logits), "Misaligned teacher scores")
    threshold = min(0.0, logits[0] - MARGIN)
    for rank, (d, score) in enumerate(zip(ids, logits[1:], strict=True), 1):
        if score <= threshold:
            return d, rank
    return fallback, 0


def mine(root):
    folder = root / OUT / "ask"
    audit = read(folder / "audit.json")
    chosen, pool = (read(folder / f"{k}.json.gz") for k in ("chosen", "allowed"))
    require(
        audit["chosen_sha256"] == fingerprint(chosen) and audit["pool_sha256"] == fingerprint(pool),
        "Different mining candidates",
    )
    start = monotonic()
    titles, full = documents(root)
    tok, model = dense_model(root)
    opts = dict(batch_size=128, max_length=512, device="cuda")
    d = encode([full[i] for i in pool], tok, model, **opts)
    q = encode([titles[i] for i in chosen], tok, model, query=True, **opts)
    runs = exact_search(
        list(chosen), q.cuda(), list(pool), d.cuda(), depth=128, block_size=32768, query_block=128
    )
    del model, d, q
    torch.cuda.empty_cache()
    neighbors = {i: shortlist(i, chosen[i], runs[i], pool, titles) for i in chosen}
    encoded = monotonic() - start
    ce_tok, ce = load_ce(root, "bge")
    pairs = [(titles[i], full[d]) for i in chosen for d in [chosen[i][0]] + neighbors[i]]
    logits, _, info = score_ce(ce_tok, ce, pairs)
    selections, records = {s: {} for s in SOURCES}, {}
    ranks = []
    for j, (i, seeded) in enumerate(chosen.items()):
        positive, random1, random2 = seeded
        scores = logits[(MINED + 1) * j : (MINED + 1) * (j + 1)]
        screened, rank = screen(neighbors[i], scores, random2)
        ranks.append(rank)
        records[i] = dict(retrieved=neighbors[i], logits=scores, rank=rank)
        for source, second in zip(SOURCES, [random2, neighbors[i][0], screened], strict=True):
            require(
                len({i, positive, random1, second}) == 4
                and pool[positive] == pool[i]
                and pool[second] != pool[i]
                and pool[random1] != pool[i],
                "Conflict",
            )
            selections[source][i] = [positive, random1, second]
    stats = dict(
        queries=len(ranks),
        depth=MINED,
        margin=MARGIN,
        teacher="BAAI/bge-reranker-base",
        mean_positive_logit=fmean(logits[:: MINED + 1]),
        mean_nearest_logit=fmean(logits[1 :: MINED + 1]),
        accepted_first=ranks.count(1),
        switched=sum(r > 1 for r in ranks),
        fallback=ranks.count(0),
        rank_histogram=[ranks.count(i) for i in range(MINED + 1)],
        encoding_search_seconds=encoded,
        teacher_cost=info,
        total_seconds=monotonic() - start,
        device=torch.cuda.get_device_name(),
        ids_sha256={s: fingerprint(v) for s, v in selections.items()},
    )
    write(folder / "mining.json", stats)
    write(folder / "neighbors.json.gz", records)
    for source, ids in selections.items():
        write(folder / f"{source}.json.gz", ids)
    print(stats, flush=True)


def training(root, source):
    folder = root / OUT / "ask"
    ids = read(folder / f"{source}.json.gz")
    require(
        read(folder / "mining.json")["ids_sha256"][source] == fingerprint(ids),
        "Mining snapshot changed",
    )
    titles, docs = documents(root)
    rows = [
        dict(query=titles[i], positive=[docs[p]], negative=[docs[a], docs[b]])
        for i, (p, a, b) in ids.items()
    ]
    return rows, dict(groups_sha256=fingerprint(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    mine(p.parse_args().root)
