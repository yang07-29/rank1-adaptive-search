"""Prepare a matched historical control and a development-selected title pipeline."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from .io import OUT, REPO, digest, fingerprint, read, require, selected, write
from live_index import candidates
from partial_rank import admission, inputs
from evaluate import metrics

ENCODERS = ("bge", "batch", "hard", "shielded")
WEIGHTS = (0, 25, 50)
OLD = ("bm25-full", "bge-full", "bm25-title", "bge-title")


def name(encoder, pct):
    return f"{encoder}_title_{pct}"


def rrf(runs, weights, k=20):
    scores = defaultdict(float)
    for order, weight in zip(runs, weights, strict=True):
        require(weight >= 0, "Negative retrieval weight")
        if not weight:
            continue
        for rank, doc in enumerate(order, 1):
            scores[doc] += weight / (60 + rank)
    require(len(scores) >= k, "Too few distinct candidates")
    return sorted(scores, key=lambda d: (scores[d], d), reverse=True)[:k]


def load_runs(folder, group, channels, queries):
    data = {}
    for channel in channels:
        path = folder / "index" / group / (channel + ".json.gz")
        meta = read(path.with_suffix(""))
        require(meta["runs_sha256"] == digest(path) and meta["group"] == group, "Changed index")
        data[channel] = read(path)
        require(list(data[channel]) == queries, "Unexpected query order")
    return data


def old_row(lexical, dense, weights):
    positions, evidence = candidates(lexical, dense)
    sequence = admission(list(positions), inputs(positions, evidence), weights, 20)
    return dict(positions=positions, evidence=evidence, order=sequence)


def prepare_old(root):
    folder = root / OUT
    previous = read(REPO / "reports/11-pairwise/model.json")["retrieval_only"]["full"]["weights"]
    agreements = defaultdict(int)
    for g, split in selected(root).items():
        queries = split["dev"] + split["test"]
        runs = load_runs(folder, g, OLD[:2], queries)
        archive = read(REPO / "reports/24-cqa/retrieval" / f"{g}.json")["queries"]
        rows = {}
        for q in queries:
            item = old_row(runs[OLD[0]][q], runs[OLD[1]][q], previous)
            if q in archive:
                prior = archive[q]
                agreements["queries"] += 1
                agreements["shared_pool_documents"] += len(
                    set(item["positions"]) & set(prior["positions"])
                )
                agreements["shared_calls"] += len(set(item["order"][:10]) & set(prior["called"]))
                agreements["identical_ordered_calls"] += item["order"][:10] == prior["called"]
            require(q not in item["order"], "Self match")
            rows[q] = item
        write(folder / "old" / f"{g}.json.gz", rows)
    write(folder / "old" / "audit.json", dict(agreements))
    print(dict(agreements), flush=True)


def alternatives(runs, q, encoders=ENCODERS):
    lexical, dense, title_lex, title_sem = (runs[c][q] for c in OLD)
    choices = dict(
        full_rrf=rrf([lexical, dense], [1, 1]),
        full_bge=list(dense)[:20],
        four_rrf=rrf([lexical, dense, title_lex, title_sem], [1, 1, 1, 1]),
    )
    for encoder in encoders:
        scores = runs[encoder + "-title"][q]
        for pct in WEIGHTS:
            choices[name(encoder, pct)] = rrf([scores, title_lex], [1 - pct / 100, pct / 100])
    require(all(q not in ids and len(set(ids)) == 20 for ids in choices.values()), "Invalid candidates")
    return choices


def retrieve_dev(root, encoders):
    folder = root / OUT
    seen = read(REPO / "reports/24-cqa/judgments.json")["positives"]
    measurements = defaultdict(list)
    channels = list(OLD) + [c + "-title" for c in encoders if c != "bge"]
    for g, split in selected(root).items():
        runs = load_runs(folder, g, channels, split["dev"] + split["test"])
        for q in split["dev"]:
            for policy, order in alternatives(runs, q, encoders).items():
                measurements[policy].append(metrics(order, seen[g + "/" + q]))
    results = {}
    for policy, values in measurements.items():
        require(len(values) == len(seen) == 648, "Selection split changed")
        results[policy] = {
            k: fmean(x[k] for x in values)
            for k in ["ndcg@10", "recall@10", "candidate_recall", "candidate_hit", "oracle_ndcg@10"]
        }
    # 54 queries per forum on dev, hence the arithmetic mean equals the forum macro.
    eligible = [name(c, p) for c in encoders for p in WEIGHTS]
    best = max(eligible, key=lambda k: results[k]["ndcg@10"])
    print("Chosen", best, flush=True)
    for k in sorted(results, key=lambda v: results[v]["ndcg@10"], reverse=True):
        print(k, *(round(x, 6) for x in results[k].values()), flush=True)
    return dict(best=best, results=results, labels_sha256=fingerprint(seen))


def build(root):
    folder = root / OUT
    report = retrieve_dev(root, ENCODERS)
    write(folder / "pool" / "dev.json", report)
    encoder = report["best"].split("_")[0]
    for g, split in selected(root).items():
        queries = split["dev"] + split["test"]
        channels = list(OLD) + [c + "-title" for c in ENCODERS if c != "bge"]
        runs = load_runs(folder, g, channels, queries)
        rows, rankings = {}, {}
        for q in queries:
            orders = alternatives(runs, q)
            ids = orders[report["best"]]
            lex, dense = runs["bm25-title"][q], runs[encoder + "-title"][q]
            lr = {d: i for i, d in enumerate(lex, 1)}
            dr = {d: i for i, d in enumerate(dense, 1)}
            rows[q] = dict(
                order=ids,
                features=[[lr.get(d, 0), dr.get(d, 0), lex.get(d), dense.get(d)] for d in ids],
            )
            rankings[q] = orders
        write(folder / "pool" / f"{g}.json.gz", rows)
        write(folder / "retrieval" / f"{g}.json.gz", rankings)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["old", "diagnostic", "build"])
    p.add_argument("--root", type=Path, default=Path("."))
    a = p.parse_args()
    if a.mode == "old":
        prepare_old(a.root)
    elif a.mode == "diagnostic":
        retrieve_dev(a.root, ("bge",))
    else:
        build(a.root)
