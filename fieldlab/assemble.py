"""Validate and compact the private retrieval and inference jobs. Never read evaluation labels."""

import argparse
from functools import lru_cache
from math import exp
from pathlib import Path

from .io import GROUPS, OUT, REPO, digest, fingerprint, read, require, selected, write
from .matrix import EVIDENCE, MATRIX
from fusion import rank_ten
from partial_rank import admission, inputs
from live_search import bundle, gate

RELEASE = "release"
SEEDS = (42, 137, 2026)


@lru_cache(maxsize=1)
def old_models():
    return *bundle(REPO / "reports"), gate(REPO / "reports")


def incumbent(row, logits):
    w, ranking, nets, fitted = old_models()
    ids = list(row["positions"])
    x = inputs(row["positions"], row["evidence"])
    require(row["order"] == admission(ids, x, ranking, 20), "Historical call plan drift")
    called = row["order"][:10]
    seen = {d: 1 / (1 + exp(-v)) for d, v in zip(called, logits, strict=True)}
    return {
        f"prior_{k}": order for k, (order, _) in rank_ten(ids, x, called, seen, w, nets, fitted).items()
    }


def token_key(run):
    kind, view, pool = EVIDENCE[run]
    return f"{pool}-{view}-" + (kind if kind in ("bge", "quora") else "qwen")


def workfiles(root, g):
    folder = root / OUT
    fmt = f"{g}.json.gz"
    pools = {p: read(folder / p / fmt) for p in ("old", "pool", "joint")}
    runs, cost = {}, {}
    for arm, (kind, view, pool) in EVIDENCE.items():
        path = folder / "scores" / arm
        log = read(path / "run.json")
        meta = log["forums"][g]
        require([log["kind"], log["view"], log["pool"]] == [kind, view, pool], "Wrong model entry")
        table = read(path / fmt)
        calls = {q: row["order"][:10] for q, row in pools[pool].items()}
        require(
            meta["calls"] == fingerprint(calls)
            and list(table) == list(calls)
            and meta["scores_sha256"] == digest(path / fmt),
            "Scores or call order changed",
        )
        require(
            meta["tokens"] == sum(sum(row["tokens"]) for row in table.values())
            and meta["pairs"] == len(calls) * 10,
            "Incorrect per-arm bill",
        )
        require(
            all(
                len(row["tokens"]) == len(row["scores"]) == 10 and min(row["tokens"]) > 0
                for row in table.values()
            ),
            "Wrong length of score rows",
        )
        runs[arm] = {q: row["scores"] for q, row in table.items()}
        t = {q: row["tokens"] for q, row in table.items()}
        key = token_key(arm)
        if key in cost:
            require(cost[key] == t, "Inconsistent tokenization across matched models")
        cost[key] = t
    first = read(folder / "retrieval" / fmt)
    extra = read(folder / "joint-orders" / fmt)
    title = read(folder / "pool/dev.json")["best"]
    field = read(folder / "joint/dev.json")["best"]
    rows = {}
    for q in pools["old"]:
        scores = {k: table[q] for k, table in runs.items()}
        lengths = {k: table[q] for k, table in cost.items()}
        old = pools["old"][q]
        joint = pools["joint"][q]
        require(
            first[q][title] == pools["pool"][q]["order"]
            and extra[q][field] == joint["order"]
            and list(old["positions"]) == first[q]["full_rrf"],
            "Different retrieval snapshots",
        )
        orders = {
            **first[q],
            **extra[q],
            **incumbent(old, scores["old-full-base"]),
            "joint": joint["order"],
            "pool": first[q][title],
            "old": old["order"],
        }
        require(
            all(q not in ids and len(ids) == len(set(ids)) == 20 for ids in orders.values()),
            "Bad retrieval output",
        )
        rows[q] = dict(
            orders=orders,
            scores=scores,
            tokens=lengths,
            fields=joint["fields"][:10],
            positions=old["positions"],
            evidence=old["evidence"],
        )
    return rows


def compact(folder, release):
    """Copy only the numeric metadata. No dataset text, token IDs, checkpoints or user paths."""
    from .provenance import model_record

    split = read(folder / "split.json")
    write(release / "initialization.json", model_record(folder.parents[1]))
    write(release / "split.json", split)
    from .pools import OLD, load_runs

    dev_runs = {}
    for g in GROUPS:
        source = load_runs(folder, g, OLD, split["groups"][g]["dev"] + split["groups"][g]["test"])
        dev_runs[g] = {q: [source[c][q] for c in OLD] for q in split["groups"][g]["dev"]}
    write(release / "development-lists.json.gz", dev_runs)
    write(
        release / "mining-evidence.json.gz",
        {
            name: read(folder / "ask" / (name + ".json.gz"))
            for name in ("neighbors", "random", "mined", "screened", "matched")
        },
    )
    write(release / "factorial.json.gz", read(folder / "factorial.json"))
    for p in ("pool/dev", "joint/dev", "ask/mining", "ask/audit", "old/audit"):
        write(release / (p.replace("/", "-") + ".json"), read(folder / (p + ".json")))
    models = {}
    curves = {}
    for run in sorted((folder / "models").glob("*/run.json")):
        key = run.parent.name
        models[key] = read(run)
        curves[key] = read(run.parent / "curve.json")
        require(len(curves[key]) == models[key]["steps"], "Missing optimizer steps")
    for seed in SEEDS:
        first, other = [models[f"{k}-{seed}"] for k in ("masked", "point")]
        keys = (
            "training_sha256",
            "sequences_sha256",
            "groups",
            "steps",
            "order_sha256",
            "pairs",
            "tokens",
            "slots",
            "layers",
            "rank",
            "learning_rate",
            "trainable",
        )
        require(all(first[k] == other[k] for k in keys), "Unmatched Qwen experiment")
    for k in ("order_sha256", "pairs", "groups", "steps"):
        require(
            len({models[f"{arm}-42"][k] for arm in ("random", "mined", "screened", "matched")}) == 1,
            "Unmatched mining experiment",
        )
    require(
        models["encoder-hard-42"]["batch_sha256"] == models["encoder-shielded-42"]["batch_sha256"],
        "Hard-negative controls used different inputs",
    )
    write(release / "training.json", models)
    write(release / "curves.json.gz", curves)
    inference, manual, logs = {}, {}, {}
    for kind, view, pools in MATRIX:
        key = f"{view}-{kind}"
        job = f"{'+'.join(pools)}-{key}"
        inference[job] = read(folder / "cost" / (job + ".json"))
        table = read(folder / "ask" / "scores" / (key + ".json.gz"))
        meta = read(folder / "ask" / "cost" / (key + ".json"))
        require(
            fingerprint(table) == meta["scores_sha256"] and meta["pairs"] == 4000, "Manual scores drift"
        )
        manual[key] = table
        logs[key] = meta
    panels = read(folder / "ask" / "manual.json.gz")
    require(all(list(t) == list(panels) for t in manual.values()), "Missing panel")
    write(release / "manual.json.gz", dict(panels=panels, scores=manual))
    write(
        release / "cost.json",
        dict(
            inference=inference,
            manual=logs,
            retrieval=[read(p) for p in sorted((folder / "index").glob("*/*.json"))],
            tokenization={
                p.parent.name + "/" + p.stem: read(p)
                for p in sorted((folder / "tokens").glob("*/*.json"))
            },
        ),
    )


def build(root):
    folder = root / OUT
    release = folder / RELEASE
    compact(folder, release)
    splits = selected(root)
    for g in GROUPS:
        rows = workfiles(root, g)
        require(list(rows) == splits[g]["dev"] + splits[g]["test"], "Incomplete scoring log")
        write(release / "evidence" / f"{g}.json.gz", rows)
        print("Verified", g, len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    build(p.parse_args().root)
