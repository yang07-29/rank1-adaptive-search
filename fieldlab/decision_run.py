"""Fit the controller on the historical labels. Freeze counts without looking at test judgments."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from .decision import COUNTS, HEADS, allocate, learn
from .freeze import advance
from .io import GROUPS, OUT, REPO, digest, read, require, write
from .policy import by_doc, cheap_order, mix, utility

FILES = ("decision-model.json", "decision-allocation.json.gz", "decision-cost.json")


def training_data(folder):
    labels = read(REPO / "reports/24-cqa/judgments.json")["positives"]
    splits = read(folder / "split.json")["groups"]
    cfg = read(folder / "fitted.json")["config"]
    observations, targets, forums = [], [], []
    for g in GROUPS:
        evidence = read(folder / "evidence" / (g + ".json.gz"))
        for q in splits[g]["dev"]:
            lookup = g + "/" + q
            row = evidence[q]
            p = advance(lookup, row, cfg)
            scores = by_doc(p.order[:10], row["orders"]["joint"], row["scores"][cfg["reader"]])
            u = [utility(mix(p.order, scores[:c], cfg["weight"]), labels[lookup]) for c in COUNTS]
            observations.append(p)
            targets.append([v - u[0] for v in u])
            forums.append(g)
    require(
        {p.key for p in observations} == set(labels) and len(labels) == 648, "Wrong training queries"
    )
    return observations, np.asarray(targets), forums


def scrub(row, cfg):
    """Poison all eight unread values, keeping the same cheap scores and tokenizer lengths."""
    key = cfg["reader"]
    visible = set(cheap_order(row, cfg)[:2])
    original = row["orders"]["joint"]
    altered = [
        v if d in visible else (-1 if i % 2 else 1) * 1.0e9
        for i, (d, v) in enumerate(zip(original[:10], row["scores"][key], strict=True))
    ]
    require(len(altered) == 10, "Cannot reassign unread scores")
    return {**row, "scores": {**row["scores"], key: altered}}


def plan(rows, cfg, models):
    probes = [advance(q, r, cfg) for q, r in rows.items()]
    tic = perf_counter()
    orders = allocate(probes, models)
    elapsed = perf_counter() - tic
    poisoned = [advance(q, scrub(r, cfg), cfg) for q, r in rows.items()]
    require(
        poisoned == probes and allocate(poisoned, models) == orders, "Unseen scores affect decisions"
    )
    return orders, dict(queries=len(rows), unread_replaced=8 * len(rows), planning_seconds=elapsed)


def sources():
    return {
        k: digest(Path(__file__).parent / (k + ".py"))
        for k in ("decision", "decision_run", "policy", "freeze")
    }


def freeze(folder, verify=False):
    x, y, g = training_data(folder)
    tick = perf_counter()
    fitted = learn(x, y, g)
    timing = dict(train_seconds=perf_counter() - tick, groups={})
    config = read(folder / "fitted.json")["config"]
    split = read(folder / "split.json")["groups"]
    predicted = {}
    for group, s in split.items():
        data = read(folder / "evidence" / (group + ".json.gz"))
        rows = {q: data[q] for q in s["test"]}
        predicted[group], cost = plan(rows, config, fitted)
        timing["groups"][group] = cost
        print(group, cost, flush=True)
    if verify:
        from .replay import near

        require(near(fitted, read(folder / FILES[0]), tolerance=1.0e-6), "Decision fit mismatch")
        require(
            near(predicted, read(folder / FILES[1]), tolerance=1.0e-6), "Decision or value mismatch"
        )
        print(
            "Refit verified",
            len(x),
            "training queries and",
            sum(map(len, predicted.values())),
            "test plans.",
        )
        return
    write(folder / FILES[0], fitted)
    write(folder / FILES[1], predicted)
    write(folder / FILES[2], timing)
    snap = dict(
        frozen=digest(folder / "frozen.json"),
        files={k: digest(folder / k) for k in FILES},
        sources=sources(),
        methods=list(HEADS),
        primary=["decision_dp", "fixed6"],
    )
    write(folder / "decision-frozen.json", snap)
    print("Decision freeze", digest(folder / "decision-frozen.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--folder", type=Path)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    freeze(args.folder or args.root / OUT / "release", args.verify)
