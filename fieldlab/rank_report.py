"""Reconstruct the adapter rank plans, paired downstream effects, and manual-panel checks."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import fmean

import numpy as np

from .clip_trial import CHARGES, MATCH
from .io import GROUPS, REPO, digest, fingerprint, read, require, write
from .policy import mix, utility
from .rank_math import METHODS, MODES, SEEDS, PARAMETERS, family, make_plan, stats
from .rank_trial import sources
from .statistics_ir import REPS, comparisons

BASELINES = ("original",) + METHODS
BOUND = 0.002
PAIRS = {
    "primary": ("responsealloc", "weight"),
    "retention": ("responsealloc", "original"),
    "versus_training": ("responsealloc", "fit"),
    "basis_when_fixed": ("response", "weight"),
    "basis_when_allocated": ("responsealloc", "weightalloc"),
    "allocation_on_weight": ("weightalloc", "weight"),
    "allocation_on_response": ("responsealloc", "response"),
    "svd_retention": ("weight", "original"),
    "trained_retention": ("fit", "original"),
}


def audit_models(folder):
    from .replay import near

    meta = read(folder / "rank-models.json.gz")
    cal = read(folder / "rank-calibration.json.gz")
    curves = read(folder / "rank-curves.json.gz")
    source = read(folder / "training.json")
    original_curves = read(folder / "curves.json.gz")
    costs = read(folder / "cost.json")
    require(
        len(set(v["sequences"] for v in cal.values())) == 1
        and len(set(v["selection"] for v in cal.values())) == 1,
        "Different calibration inputs",
    )
    result = {}
    for seed in SEEDS:
        case = cal[str(seed)]
        oldkey = f"masked-{seed}"
        base = source[oldkey]
        groups = defaultdict(list)
        for name, width in case["dimensions"].items():
            groups[family(name)].append(width)
        require(
            len(groups) == 7
            and all(len(v) == 28 and len(set(v)) == 1 for v in groups.values())
            and 4 * sum(case["dimensions"].values()) == PARAMETERS
            and case["calibration_prompts"] == 512
            and case["diagnostic_prompts"] == 128,
            "Wrong dimensions",
        )
        evidence = case["evidence"]
        require(
            evidence.keys() == case["dimensions"].keys()
            and all(len(a) == 8 for r in evidence.values() for b in r.values() for a in b.values()),
            "Missing calibration records",
        )
        result[oldkey] = dict(parameters=base["trainable"], bytes=case["original_bytes"])
        for mode in METHODS:
            arm = f"{mode}-{seed}"
            model = meta[arm]["adapter"]
            manual = costs["manual"]["title-" + oldkey]
            require(
                all(manual[j] == meta[arm]["manual"][j] for j in CHARGES[:-1]),
                "Manual panel forward shapes drifted",
            )
            reference = ("pool+joint" if seed == 42 else "pool") + "-title-" + oldkey
            left = costs["inference"][reference]["forums"]
            right = meta[arm]["inference"]["forums"]
            require(
                all(left[g][k] == right[g][k] for k in CHARGES for g in GROUPS),
                "Counterfactual bill changed",
            )
            if mode == "fit":
                cols = [k for k in MATCH if k not in ("alpha", "rank", "trainable")]
                require(
                    all(base[k] == model[k] for k in cols)
                    and model["rank"] == 4
                    and model["alpha"] == 8
                    and model["trainable"] == PARAMETERS,
                    "Different direct training control",
                )
                require(
                    all(
                        u["seen"] == v["seen"] and u["learning_rate"] == v["learning_rate"]
                        for u, v in zip(curves[arm], original_curves[oldkey], strict=True)
                    ),
                    "Altered training schedule",
                )
                info = {}
            else:
                plan = make_plan(evidence, mode)
                require(
                    plan == model["ranks"]
                    and model["parent_sha256"] == base["adapter_sha256"]
                    and sum(plan[k] * v for k, v in case["dimensions"].items())
                    == model["parameters"]
                    == PARAMETERS,
                    "Unmatched physical adapter",
                )
                info = stats(evidence, mode, plan)
                require(near(info, model["summary"]), "Incorrect reconstruction evidence")
            result[arm] = dict(parameters=PARAMETERS, bytes=model["bytes"], **info)
        for label in ("weight", "response"):
            preferred = result[f"{label}alloc-{seed}"][label + "_residual"]
            require(
                all(preferred <= result[f"{m}-{seed}"][label + "_residual"] + 1e-8 for m in MODES),
                "Suboptimal allocation in its own metric",
            )
    return result


def assess(orders, labels, source, extras, hashes=None):
    n = len(labels)
    values = {}
    changes = {}
    require(n > 0 and len(orders) == n, "Unaligned study")
    for seed in SEEDS:
        control = None
        for mode in BASELINES:
            k = f"{mode}-{seed}"
            scores = source[seed] if mode == "original" else extras[k]
            require(np.shape(scores) == (n, 10) and np.isfinite(scores).all(), "Invalid margins")
            ranks = [mix(x, s, 1.0) for x, s in zip(orders, scores, strict=True)]
            if mode == "original":
                control = [r[0] for r in ranks]
            elif hashes is not None:
                require(fingerprint(ranks) == hashes[k], "Changed adapter ranks")
            changes[k] = sum(r[0] != d for d, r in zip(control, ranks, strict=True))
            values[k] = np.array([utility(r, y) for r, y in zip(ranks, labels, strict=True)])
    for mode in BASELINES:
        values[mode] = np.mean([values[f"{mode}-{s}"] for s in SEEDS], axis=0)
    contrasts = {k: values[a] - values[b] for k, (a, b) in PAIRS.items()}
    for s in SEEDS:
        contrasts[f"primary_{s}"] = values[f"responsealloc-{s}"] - values[f"weight-{s}"]
        contrasts[f"retention_{s}"] = values[f"responsealloc-{s}"] - values[f"original-{s}"]
    return {k: float(v.mean()) for k, v in values.items()}, contrasts, changes


def panels(folder, all_labels, reps):
    original = read(folder / "manual.json.gz")
    work = read(folder / "rank-panels.json.gz")
    meta = read(folder / "rank-models.json.gz")
    panel = original["panels"]
    for k, v in work.items():
        require(
            fingerprint(v) == meta[k]["manual"]["scores_sha256"] and list(v) == list(panel),
            "Unmatched external predictions",
        )
    report = {}
    for part in ("dev", "test"):
        whole = [key for key, row in panel.items() if row["split"] == part]
        keys = [q for q in whole if all_labels[q]]
        ids = [panel[q]["ids"] for q in keys]
        labels = [all_labels[q] for q in keys]
        control = {s: [original["scores"][f"title-masked-{s}"][q] for q in keys] for s in SEEDS}
        extras = {k: [v[q] for q in keys] for k, v in work.items()}
        means, delta, changes = assess(ids, labels, control, extras)
        report[part] = dict(
            n=len(keys),
            excluded=len(whole) - len(keys),
            mean=means,
            top_changes=changes,
            comparisons=comparisons({part: delta}, {part: labels}, reps=reps),
        )
    return report


def calculate(folder, expected, reps=REPS):
    spec = read(folder / "rank-frozen.json")
    require(
        digest(folder / "rank-frozen.json") == expected and spec["sources"] == sources(),
        "Unmatched rank study",
    )
    require(digest(folder / "frozen.json") == spec["main"], "Main pin mismatch")
    for manifest in (spec, read(folder / "frozen.json")):
        for k, v in manifest["files"].items():
            require(digest(folder / k) == v, "Rank file mismatch: " + k)
    models = audit_models(folder)
    scores = read(folder / "rank-scores.json.gz")
    labels = read(folder / "judgments.json.gz")
    require(labels["frozen"] == spec["main"], "Different evaluation labels")
    split = read(folder / "split.json")["groups"]
    deltas, means, changes, truth = {}, {}, {}, {}
    for g in GROUPS:
        qs = split[g]["test"]
        evidence = read(folder / "evidence" / (g + ".json.gz"))
        gold = labels["cqa"]["labels"][g]
        require(set(qs) == set(gold) and len(gold) == len(qs), "Missing questions")
        truth[g] = [gold[q] for q in qs]
        control = {
            seed: [evidence[q]["scores"][f"pool-title-masked-{seed}"] for q in qs] for seed in SEEDS
        }
        orders = [evidence[q]["orders"]["pool"] for q in qs]
        means[g], deltas[g], changes[g] = assess(
            orders, truth[g], control, scores[g], spec["order_sha256"][g]
        )
    contrasts = comparisons(deltas, truth, reps=reps)
    accept = contrasts["retention"]["interval"][0] > -BOUND
    return dict(
        expected=expected,
        n=sum(map(len, truth.values())),
        reps=reps,
        tolerance=BOUND,
        meets_tolerance=accept,
        models=models,
        by_forum=means,
        contrasts=contrasts,
        macro={k: fmean(means[g][k] for g in GROUPS) for k in means[GROUPS[0]]},
        top_changes={k: sum(changes[g][k] for g in GROUPS) for k in changes[GROUPS[0]]},
        panels=panels(folder, labels["manual"]["labels"], reps),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=REPO / "reports/25-fields")
    p.add_argument("--expected", required=True)
    p.add_argument("--record", action="store_true")
    args = p.parse_args()
    result = calculate(args.folder, args.expected)
    dest = args.folder / "rank-results.json"
    if args.record:
        require(not dest.exists(), "Do not overwrite results")
        write(dest, result)
    else:
        from .replay import near

        require(near(result, read(dest)), "Compression metrics mismatch")
    for name in BASELINES:
        print(name, result["macro"][name])
    for name in ("primary", "retention", "versus_training"):
        x = result["contrasts"][name]
        print(name, x["delta"], x["interval"])
