"""Validate guarded trajectories and both scoring panels against the published step study."""

import argparse
from collections import Counter
from math import isfinite
from pathlib import Path
import re

from . import contrast_data as data, contrast_proof as ref
from .io import REPO, digest, fingerprint, read, require

TRAIN = (*ref.TRAIN_SOURCES, "discrete_step", "guard_train")
CODE = (*ref.SOURCES, "discrete_step", "guard_train", "guard_proof", "guard_score")
NAMES = tuple(f"guard-{s}" for s in data.SEEDS)
FILES = {"guard-training.json", "guard-scores.json.gz", "guard-steps.json.gz"}


def audit_write(row, size):
    """Check the preliminary stored step separately from the vector used next."""
    try:
        ref.curve_audit(row, "step")
    except ref.ProjectionResidual:
        # This check is on the intermediate proposal. Report the count below.
        pass
    require(row["adjusted_dot"] == row["gradient_dot"], "Gradient changed before Adam")
    note = row["guard"]
    changed, probes = note["changed"], note["extra"]
    require(
        type(changed) is int
        and 0 <= changed <= size
        and type(probes) is int
        and 0 <= probes <= 34
        and type(note["moved"]) is bool,
        "Invalid search cost or coordinate count",
    )
    require(
        all(isfinite(note[k]) and note[k] >= 0 for k in ("distance", "norm"))
        and isfinite(note["dot"])
        and note["dot"] <= 0
        and note["moved"] == (note["norm"] > 0)
        and (changed > 0) == (note["distance"] > 0),
        "Invalid readback",
    )
    if not note["moved"]:
        require(note["dot"] == 0, "Zero update with nonzero inner product")
    if row["lr"] == 0:
        require(not note["moved"] and row["proposed_norm"] == 0, "Moved at zero LR")
    raw = row["proposal"]
    mode, scale = note["mode"], note["scale"]
    if row["stored"] <= 0:
        require(
            mode == ("projection" if raw > 0 else "adam")
            and note["dot"] == row["stored"]
            and note["norm"] == row["stored_norm"]
            and changed == probes == 0,
            "Changed a feasible proposal",
        )
    else:
        require(raw > 0 and changed > 0 and mode in {"search", "fallback"}, "Missing guarded write")
    if mode == "fallback":
        require(scale is None and not note["moved"], "Fallback failed")
    elif mode == "adam":
        require(scale == 0, "Nonzero scale for a direct step")
    else:
        require(isfinite(scale) and scale > 0 and row["m_norm"] > 0, "Wrong projection scale")
        ratio = scale * row["m_norm"] ** 2 / raw
        if mode == "search":
            require(probes > 0 and ratio >= 1 - 2e-15, "Unrecorded or reversed search")
        else:
            require(abs(ratio - 1) <= 2e-15, "Changed ordinary projection")
    limit = max(1e-8, 1e-4 * row["m_norm"] * row["proposed_norm"])
    # The original absolute residual band applies only when there was a projection.
    return raw > 0 and abs(row["stored"]) > limit, raw > 0 and abs(note["dot"]) > limit


def trajectory(rows, original, size):
    require(len(rows) == len(original) > 0, "Missing steps")
    summary = Counter()
    mismatch, first = None, None
    for i, (r, other) in enumerate(zip(rows, original, strict=True), 1):
        require(
            r["i"] == other["i"] == i and r["lr"] == other["lr"] and r["seen"] == other["seen"],
            "Schedule changed",
        )
        for task in ("task", "replay"):
            require(
                isfinite(r[task]["loss"])
                and all(r[task][k] == other[task][k] for k in ("slots", "tokens")),
                "Training token bill changed",
            )
        raw = {k: v for k, v in r.items() if k != "guard"}
        if mismatch is None and raw != other:
            mismatch = i
        before, after = audit_write(r, size)
        n = r["guard"]
        if first is None and n["changed"]:
            first = i
        summary.update(
            {
                n["mode"]: 1,
                "steps": 1,
                "moving": int(n["moved"]),
                "zero_lr": int(r["lr"] == 0),
                "attempts": n["extra"],
                "coordinates": n["changed"],
                "before_above": int(r["stored"] > 0),
                "after_above": int(n["dot"] > 0),
                "before_absolute": int(before),
                "after_absolute": int(after),
            }
        )
    return dict(
        **{
            k: summary[k]
            for k in (
                "steps",
                "moving",
                "zero_lr",
                "adam",
                "projection",
                "search",
                "fallback",
                "attempts",
                "coordinates",
                "before_above",
                "after_above",
                "before_absolute",
                "after_absolute",
            )
        },
        max_extra=max(r["guard"]["extra"] for r in rows),
        largest_change=max(r["guard"]["distance"] for r in rows),
        first_guard=first,
        first_preliminary_difference=mismatch,
        shared_prefix=mismatch is None or (first is not None and mismatch > first),
    )


def paired_outputs(value, other, sha, pin):
    require(
        value["identity"] == dict(sources=pin["sources"], adapter=sha, tokens=pin["inputs"]),
        "Wrong adapter, scoring code or inputs",
    )
    for k in ("old", "new"):
        bill = value["bill"][k]
        require(
            ref.billing(bill) == ref.billing(other["bill"][k])
            and isfinite(bill["seconds"])
            and bill["seconds"] > 0,
            "Different scoring bill",
        )
    require(
        len(value["nev"]) == len(other["nev"])
        and all(len(r) == 4 and all(map(isfinite, r)) for r in value["nev"]),
        "Bad paired scores",
    )
    require(
        len(value["rankings"]) == len(value["forum"]) == len(other["forum"])
        and all(
            ref.recompute(scores) == order
            for scores, order in zip(value["forum"], value["rankings"], strict=True)
        ),
        "Unreproducible old ranking",
    )


def validate(folder, pin):
    require(
        pin["sources"] == ref.check_source(CODE)
        and set(pin["files"]) == FILES
        and pin["arms"] == list(NAMES)
        and pin["primary"] == ["guard", "step"],
        "Wrong guard experiment",
    )
    reference, runs, curves = ref.inspect(folder, pin["contrast"])
    require(pin["inputs"] == read(folder / "frozen.json")["inputs"], "Input mismatch")
    for name, sha in pin["files"].items():
        require(digest(folder / name) == sha, "Guard evidence changed " + name)
    scores = read(folder / "guard-scores.json.gz")
    steps = read(folder / "guard-steps.json.gz")
    models = read(folder / "guard-training.json")
    require(
        scores["guard"] == reference["guard"]
        and list(scores["guard"]) == list(reference["guard"])
        and scores["lengths"] == reference["lengths"]
        and list(scores["outputs"]) == list(NAMES)
        and set(models) == set(steps) == set(NAMES),
        "Missing scores or different slates",
    )
    details = {}
    for seed, name in zip(data.SEEDS, NAMES, strict=True):
        other = f"step-{seed}"
        model, base = models[name], runs[other]
        require(
            model["arm"] == "guard"
            and model["reference"] == fingerprint(base)
            and model["sources"] == ref.check_source(TRAIN)
            and all(
                model[k] == base[k]
                for k in (
                    "seed",
                    "parent",
                    "training",
                    "order",
                    "groups",
                    "memory_groups",
                    "steps",
                    "rate",
                    "decay",
                    "trainable",
                    "torch",
                    "transformers",
                    "peft",
                )
            )
            and model["curve"] == fingerprint(steps[name])
            and isfinite(model["seconds"])
            and model["seconds"] > 0
            and re.fullmatch("[0-9a-f]{64}", model["adapter"]),
            "Changed training contract",
        )
        paired_outputs(scores["outputs"][name], reference["outputs"][other], model["adapter"], pin)
        details[name] = trajectory(steps[name], curves[other], model["trainable"])
    return reference, scores, models, details


def inspect(folder, expected):
    path = folder / "guard-frozen.json"
    require(digest(path) == expected, "Wrong guard commitment")
    return validate(folder, read(path))


def passed(info):
    return all(
        d["fallback"] == d["after_above"] == 0 and d["shared_prefix"] and d["moving"] > 0
        for d in info.values()
    ) and set(info) == set(NAMES)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--expected", required=True)
    p.add_argument("--folder", type=Path, default=REPO / data.PUBLIC)
    a = p.parse_args()
    _, _, _, details = inspect(a.folder, a.expected)
    for name, record in details.items():
        print(name, record)
    print("Stored update check including fallbacks and common prefixes:", passed(details))
