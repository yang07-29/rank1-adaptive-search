"""Audit cross-type ranks, first-place stability and paired nDCG on fixed candidate lists."""

import argparse
from collections import Counter
from math import isfinite
from pathlib import Path
from statistics import fmean

import numpy as np

from .across import FOLDER, SEEDS
from .across_trial import verify
from .io import GROUPS, digest, fingerprint, read, require, write
from .policy import mix, utility
from .statistics_ir import comparisons, REPS

MODES = ("original", "fit", "weight", "responsealloc", "across")
PAIRS = dict(
    primary=("across", "responsealloc"),
    retention=("across", "original"),
    versus_fit=("across", "fit"),
    versus_weight=("across", "weight"),
)


def stability(before, after):
    """A common additive shift cannot move a document. This uses both observed score vectors."""
    require(
        len(before) == len(after) == 10 and all(isfinite(x) for x in (*before, *after)),
        "Expected two sets of ten finite reader scores",
    )
    order = sorted(range(10), key=lambda j: -before[j])
    champion = order[0]
    margin = before[champion] - before[order[1]]
    diffs = [a - b for a, b in zip(after, before, strict=True)]
    diameter = max(diffs) - min(diffs)
    certified = margin > diameter
    changed = champion != max(range(10), key=lambda j: after[j])
    require(not (certified and changed), "Top changed over a strict gap certificate")
    return Counter(
        pairs=1,
        certified=int(certified),
        changed=int(changed),
        uncertain_stable=int(not (changed or certified)),
    )


def assess(orders, truth, groups):
    n = len(orders)
    require(n and len(truth) == n and set(groups) == set(SEEDS), "Unpaired input")
    values, changes, delta = {}, {}, {}
    for seed in SEEDS:
        rows = groups[seed]
        require(set(rows) == set(MODES), "Incomplete references")
        for name in MODES:
            x = rows[name]
            require(np.shape(x) == (n, 10) and np.isfinite(x).all(), "Invalid score shape")
            rankings = [mix(order, s, 1.0) for order, s in zip(orders, x, strict=True)]
            values[f"{name}-{seed}"] = np.array(
                [utility(r, y) for r, y in zip(rankings, truth, strict=True)]
            )
            if name != "original":
                for ref in ("original", "responsealloc") if name == "across" else ("original",):
                    check = Counter()
                    for before, after in zip(rows[ref], x, strict=True):
                        check.update(stability(before, after))
                    changes[f"{name}-{seed}_vs_{ref}"] = dict(check)
        for tag, (left, right) in PAIRS.items():
            delta[f"{tag}_{seed}"] = values[f"{left}-{seed}"] - values[f"{right}-{seed}"]
    for name in MODES:
        values[name] = np.mean([values[f"{name}-{s}"] for s in SEEDS], axis=0)
    for tag in PAIRS:
        delta[tag] = np.mean([delta[f"{tag}_{s}"] for s in SEEDS], axis=0)
    return {k: float(v.mean()) for k, v in values.items()}, delta, changes


def panels(folder, new, judgments, reps):
    original = read(folder / "manual.json.gz")
    old = read(folder / "rank-panels.json.gz")
    models = read(folder / "rank-models.json.gz")
    panel = original["panels"]
    for k, v in old.items():
        require(
            fingerprint(v) == models[k]["manual"]["scores_sha256"] and list(v) == list(panel),
            "Manual panel mismatch",
        )
    result = {}
    for part in ("dev", "test"):
        whole = [k for k, row in panel.items() if row["split"] == part]
        keys = [q for q in whole if judgments[q]]
        inputs = [panel[q]["ids"] for q in keys]
        labels = [judgments[q] for q in keys]
        data = {}
        for seed in SEEDS:
            records = {
                "original": original["scores"][f"title-masked-{seed}"],
                "across": new[f"across-{seed}"],
            }
            for mode in MODES[1:-1]:
                records[mode] = old[f"{mode}-{seed}"]
            data[seed] = {m: [v[q] for q in keys] for m, v in records.items()}
        means, deltas, flips = assess(inputs, labels, data)
        result[part] = dict(
            n=len(keys),
            excluded=len(whole) - len(keys),
            mean=means,
            top=flips,
            comparisons=comparisons({part: deltas}, {part: labels}, reps=reps),
        )
    return result


def calculate(folder, expected, reps=REPS):
    meta, scores, external = verify(folder, expected, independent=True)
    labels = read(folder / "judgments.json.gz")
    require(labels["frozen"] == digest(folder / "frozen.json"), "Unmatched judgments")
    old = read(folder / "rank-scores.json.gz")
    split = read(folder / "split.json")["groups"]
    means, truth, changes, deltas = {}, {}, {}, {}
    for g in GROUPS:
        qs = split[g]["test"]
        evidence = read(folder / "evidence" / (g + ".json.gz"))
        judged = labels["cqa"]["labels"][g]
        require(set(judged) == set(qs) and len(qs) == len(judged), "Missing labels")
        truth[g] = [judged[q] for q in qs]
        orders = [evidence[q]["orders"]["pool"] for q in qs]
        data = {}
        for seed in SEEDS:
            data[seed] = {
                "original": [evidence[q]["scores"][f"pool-title-masked-{seed}"] for q in qs],
                "across": scores[g][f"across-{seed}"],
            }
            for mode in MODES[1:-1]:
                data[seed][mode] = old[g][f"{mode}-{seed}"]
        means[g], deltas[g], changes[g] = assess(orders, truth[g], data)
    totals = {
        mode: {key: sum(o[mode][key] for o in changes.values()) for key in changes[GROUPS[0]][mode]}
        for mode in changes[GROUPS[0]]
    }
    for row in totals.values():
        require(
            row["pairs"]
            == sum(row.get(k, 0) for k in ("certified", "changed", "uncertain_stable")),
            "Incomplete stability accounting",
        )
    return dict(
        expected=expected,
        n=sum(map(len, truth.values())),
        reps=reps,
        pairs=PAIRS,
        macro={k: fmean(means[g][k] for g in GROUPS) for k in means[GROUPS[0]]},
        by_forum=means,
        contrasts=comparisons(deltas, truth, reps=reps),
        top=totals,
        allocation={k: v["adapter"]["certificate"] for k, v in meta.items()},
        panels=panels(folder, external, labels["manual"]["labels"], reps),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=FOLDER)
    p.add_argument("--expected", required=True)
    p.add_argument("--record", action="store_true")
    args = p.parse_args()
    stats = calculate(args.folder, args.expected)
    out = args.folder / "across-results.json"
    if args.record:
        require(not out.exists(), "Already recorded")
        write(out, stats)
    else:
        from .replay import near

        require(near(stats, read(out)), "Different compression findings")
    for name in PAIRS:
        row = stats["contrasts"][name]
        print(name, row["delta"], row["interval"], row["passes_rule"])
