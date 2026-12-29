"""Collapse repeated executions to unique ranking changes. Add qrels only on request."""

import argparse
from math import log2
from statistics import fmean

from .audit import DEFAULT, score
from .io import GROUPS, digest, read, require
from .packing import ARMS, MODES


def one_output(rounds):
    require(len(rounds) == 4, "Expected four timed trials")
    expected = {}
    for cycle in rounds:
        current = {item["method"]: item["output"] for item in cycle}
        require(set(current) == set(ARMS) and len(cycle) == len(ARMS), "Missing method")
        if expected:
            require(all(current[m] == expected[m] for m in ARMS), "Repeated outputs differ")
        expected = current
    return expected


def ranks(record):
    """Expose how a third score can change the order of two unchanged margins."""
    # initial is the retrieval order. The front-end reranks it before the reader runs.
    seen = record["observed"]
    pool = list(seen)
    require(len(pool) == record["bill"] and 0 < len(pool) <= 10, "Wrong score order")
    reader = sorted(pool, key=lambda d: -seen[d])
    values = {k: (0.5 / log2(pool.index(k) + 2) + 0.5 / log2(reader.index(k) + 2)) for k in pool}
    final = sorted(pool, key=lambda d: -values[d])
    require(
        final == record["ids"][: len(pool)]
        and set(record["initial"]) == set(record["ids"])
        and len(set(record["ids"])) == len(record["ids"]),
        "Cannot reconstruct the ranking",
    )
    return {
        k: dict(
            first=pool.index(k) + 1,
            reader=reader.index(k) + 1,
            margin=seen[k],
            value=values[k],
            final=final.index(k) + 1,
        )
        for k in pool
    }


def summarize(folder, judged=False):
    archive = folder / "packing-live.json.gz"
    metrics = read(folder / "packing-metrics.json")
    require(metrics["archive"] == digest(archive), "Physical trial changed")
    raw = read(archive)
    require(
        raw["config"]["base"] == digest(folder / "frozen.json")
        and raw["config"]["planner"] == digest(folder / "decision-frozen.json"),
        "Wrong parent",
    )
    data = raw["experiments"]
    ids = read(folder / "split.json")["groups"]
    require(tuple(data) == tuple(GROUPS), "Missing communities")
    truth = None
    if judged:
        labels = read(folder / "judgments.json.gz")
        require(labels["frozen"] == raw["config"]["base"], "Wrong judgments")
        truth = labels["cqa"]["labels"]
    current = {m: {} for m in MODES}
    for g, group in data.items():
        book = one_output(group["rounds"])
        keys = group["keys"]
        require(keys == ids[g]["test"][:24] and len(set(keys)) == 24, "Different slice")
        for m in MODES:
            for q, left, right in zip(keys, book[m + "/greedy"], book[m + "/cost"], strict=True):
                require(
                    all(left[k] == right[k] for k in ("bill", "tokens", "initial"))
                    and list(left["observed"]) == list(right["observed"])
                    and left["ids"][left["bill"] :] == right["ids"][right["bill"] :],
                    "Different inputs",
                )
                initial, revised = ranks(left), ranks(right)
                top = left["ids"][0] != right["ids"][0]
                order = left["ids"] != right["ids"]
                flips = sum(
                    (initial[d]["margin"] > 0) != (revised[d]["margin"] > 0) for d in initial
                )
                item = dict(top=top, order=order, threshold=flips, pairs=len(initial))
                if top:
                    item["transitions"] = [initial, revised]
                if truth is not None:
                    rel = truth[g][q]
                    item["before"] = score(left["ids"], rel)
                    item["after"] = score(right["ids"], rel)
                    item["delta"] = item["after"] - item["before"]
                current[m][g + "/" + q] = item
    result = {}
    for mode, cases in current.items():
        count = {
            k: sum(v[k] for v in cases.values()) for k in ("top", "order", "threshold", "pairs")
        }
        row = metrics["results"][mode]
        require(
            len(cases) * 4 == row["requests"]
            and all(4 * v == row["changes"][k] for k, v in count.items()),
            "Multiplicity mismatch",
        )
        total = dict(**count, unique=len(cases))
        if truth is not None:
            for k in ("before", "after", "delta"):
                total[k] = fmean(v[k] for v in cases.values())
            total["wins"] = sum(v["delta"] > 1e-12 for v in cases.values())
            total["losses"] = sum(v["delta"] < -1e-12 for v in cases.values())
        result[mode] = dict(summary=total, cases=cases)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--judged", action="store_true")
    p.add_argument("--case")
    a = p.parse_args()
    for mode, table in summarize(DEFAULT, a.judged).items():
        print(mode, table["summary"])
        if a.case:
            print(a.case, table["cases"][a.case])
