"""Inspect the two decisions behind each NevIR result without NumPy or model weights.

Outcomes are restored from a separate published mapping. A transition counts a
pair *under a seed*; the seven-bin distribution counts unique test pairs.
These are explanatory summaries of the existing comparisons, not new tests.
"""

import argparse
from collections import Counter
from math import isclose, isfinite
from statistics import fmean

from .audit import score
from .contrast_data import SEEDS, NAMES, PUBLIC
from .guard_proof import inspect
from .io import REPO, digest, read, require, write

STATES = ("both", "same_document", "neither", "any_tie")
OPTIONS = (
    "primary",
    "guard",
    "hard_mean",
    "step_hard",
    "step_mix",
    "mean_parent",
    "hard_parent",
    "mix_parent",
    "grad_parent",
    "step_parent",
)


def outcome(values, bit):
    """Both rows in document order. A tie in either row takes precedence."""
    require(
        type(bit) is int
        and bit in (0, 1)
        and len(values) == 4
        and all(isfinite(v) for v in values),
        "Invalid two-by-two data",
    )
    picked = tuple(None if a == b else int(b > a) for a, b in (values[:2], values[2:]))
    if None in picked:
        return "any_tie"
    if picked[0] == picked[1]:
        return "same_document"
    return "both" if picked == (bit, 1 - bit) else "neither"


def transition(before, after):
    """Input shape is [seed][pair], with the same pair order in both arguments."""
    require(
        len(before) == len(after) == 3
        and len(before[0]) > 0
        and all(len(t) == len(before[0]) for t in (*before, *after)),
        "Need three aligned runs",
    )
    matrices = []
    differences = []
    for a, b in zip(before, after, strict=True):
        require(set(a) | set(b) <= set(STATES), "Unknown state")
        count = Counter(zip(a, b, strict=True))
        matrices.append([[count[x, y] for y in STATES] for x in STATES])
        differences.append([int(y == "both") - int(x == "both") for x, y in zip(a, b, strict=True)])
    bins = Counter(map(sum, zip(*differences, strict=True)))
    pooled = [[sum(m[i][j] for m in matrices) for j in range(4)] for i in range(4)]
    n = len(before[0])
    up = sum(x[0] for x in pooled[1:])
    down = sum(pooled[0][1:])
    frequency = [bins[i] for i in range(-3, 4)]
    require(
        sum(frequency) == n and sum(i * t for i, t in enumerate(frequency, -3)) == up - down,
        "Two ways to count changes disagree",
    )
    return dict(
        test_pairs=n,
        per_seed=matrices,
        pooled=pooled,
        histogram=frequency,
        gains=up,
        losses=down,
        delta=(up - down) / (3 * n),
    )


def measures(record, mapping, plan, labels):
    states = [outcome(row, t) for row, t in zip(record["nev"], mapping, strict=True)]
    old = []
    for (k, row), indices in zip(plan.items(), record["rankings"], strict=True):
        g, q = k.split("/")
        order = row["before"]
        require(
            sorted(indices) == list(range(6)) and len(set(order)) == len(order) == 20,
            "Mismatched candidate panel",
        )
        old.append(score([order[i] for i in indices] + order[6:], labels[g][q]))
    return states, fmean(old)


def near(a, b):
    require(isclose(a, b, abs_tol=1e-12, rel_tol=0), "Independent accuracy or nDCG disagrees")


def evaluate(root):
    pins = read(root / "reports/prediction-pins.json")
    folder = root / PUBLIC
    base, new, _, _ = inspect(folder, pins["guard"]["sha256"])
    paired = read(folder / "judgments.json.gz")
    reference = read(folder / "metrics.json")
    extra = read(folder / "guard-results.json")
    earlier = root / "reports/25-fields/judgments.json.gz"
    old = read(earlier)
    require(
        digest(earlier) == extra["forum_labels"]
        and digest(folder / "judgments.json.gz") == extra["paired_labels"]
        and paired["frozen"] == pins["contrast"]["sha256"] == extra["contrast"]
        and extra["guard"] == pins["guard"]["sha256"]
        and old["frozen"] == pins["main"]["sha256"],
        "Different label release",
    )
    mapping = paired["mapping"]
    records = base["outputs"] | new["outputs"]
    require(
        len(mapping) == 1383 and len(base["guard"]) == 1536 and len(records) == 19,
        "Unexpected panel size",
    )
    states = {}
    counts = {}
    for key, raw in records.items():
        table, quality = measures(raw, mapping, base["guard"], old["cqa"]["labels"])
        states[key] = table
        counters = Counter(table)
        counts[key] = dict(totals=[counters[x] for x in STATES], forum=quality)
        if key in NAMES:
            for x in STATES:
                near(counters[x] / len(mapping), reference["runs"][key][x])
            near(quality, reference["runs"][key]["forum"])
        else:
            j = SEEDS.index(int(key.split("-")[1]))
            near(counters["both"], extra["arm_means"]["guard"]["paired_correct"][j])
            near(quality, extra["arm_means"]["guard"]["forum_by_seed"][j])

    def panel(name):
        return [states[tag(name, s)] for s in SEEDS]

    results = {}
    for item in OPTIONS:
        if item == "guard":
            after, before = "guard", "step"
            delta = extra["paired"]["mean"]
        else:
            delta = reference["contrasts"][item]
            after, before = delta["pair"]
        report = transition(panel(before), panel(after))
        near(report["delta"], delta["paired_delta"])

        def perf(m):
            return fmean(counts[tag(m, s)]["forum"] for s in SEEDS)

        near(perf(after) - perf(before), delta["forum_delta"])
        results[item] = dict(before=before, after=after, **report)
    audit = dict(
        states=list(STATES),
        seed_order=list(SEEDS),
        bin_values=list(range(-3, 4)),
        runs=counts,
        transitions=results,
    )
    return audit, records, mapping


def tag(method, seed):
    return method if method == "parent" else f"{method}-{seed}"


def show(summary, name, records, mapping, index):
    matrix = summary["transitions"][name]
    a, b = matrix["before"], matrix["after"]
    print(f"{a} -> {b}; strict paired accuracy delta {matrix['delta']:+.6f}")
    print("Rows before, columns after. Counts pool 3 runs; these are not independent pairs.")
    print(f"{'':15}" + "".join(f"{label:>15}" for label in STATES))
    for k, row in zip(STATES, matrix["pooled"], strict=True):
        print(f"{k:15}" + "".join(f"{val:15}" for val in row))
    print(
        "Unique pairs by change in number of successful seeds, from -3 to +3:", matrix["histogram"]
    )
    if index is None:
        return
    require(1 <= index <= len(mapping), "Pair numbers start at 1")
    i = index - 1
    bit = mapping[i]
    print(f"Pair {index}, correct choices for the two rows: {bit}, {1 - bit}")
    for method in (a, b):
        for seed in SEEDS:
            key = tag(method, seed)
            row = records[key]["nev"][i]
            print(
                f"{key:<15} {row[0]:+9.5f} {row[1]:+9.5f} | {row[2]:+9.5f} {row[3]:+9.5f}  {outcome(row, bit)}"
            )
            if key == "parent":
                break


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--compare", choices=OPTIONS, default="primary")
    p.add_argument("--case", type=int)
    p.add_argument("--record", action="store_true")
    a = p.parse_args()
    payload, records, mapping = evaluate(REPO)
    destination = REPO / PUBLIC / "pair-transitions.json"
    if a.record:
        write(destination, payload)
    require(read(destination) == payload, "Different transition table")
    show(payload, a.compare, records, mapping, a.case)
