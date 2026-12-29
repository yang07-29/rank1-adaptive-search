"""Check a read-only A100 replay against the original training curves, without test labels."""

import argparse
from collections import Counter
from math import isfinite, fsum
from pathlib import Path

from . import contrast_data as data
from .contrast_proof import check_source, inspect, projection_report, TRAIN_SOURCES
from .io import REPO, digest, fingerprint, read, require, write


def diagnostic(note, size):
    numbers = [note[k] for k in ("proposal", "projected", "addition", "subtraction", "stored")]
    raw, proj, add, sub, stored = numbers
    require(
        all(map(isfinite, numbers))
        and abs(stored - fsum((proj, add, sub))) <= 1e-11 * (1 + abs(raw)),
        "Broken residual decomposition",
    )
    require(
        all(type(note[k]) is int for k in ("unchanged", "intended"))
        and 0 <= note["unchanged"] <= note["intended"] <= size,
        "Wrong correction count",
    )
    if raw <= 0:
        require(raw == stored == proj and not note["intended"], "Changed an interior direction")
    alt = note["shadow"]
    mode = alt["mode"]
    require(
        type(alt["changed"]) is int
        and 0 <= alt["changed"] <= size
        and type(alt["extra"]) is int
        and 0 <= alt["extra"] <= 34
        and type(alt["moved"]) is bool
        and isfinite(alt["dot"])
        and alt["dot"] <= 0
        and isfinite(alt["distance"])
        and alt["distance"] >= 0
        and (alt["distance"] > 0) == (alt["changed"] > 0),
        "Invalid shadow step",
    )
    if stored <= 0:
        require(
            mode == ("adam" if raw <= 0 else "projection")
            and alt["changed"] == alt["extra"] == 0
            and alt["dot"] == stored,
            "Unnecessary intervention",
        )
    else:
        require(
            raw > 0 and mode in ("search", "fallback") and alt["changed"] > 0, "Unrepaired step"
        )
    if mode == "fallback":
        require(alt["scale"] is None and not alt["moved"] and alt["dot"] == 0, "Invalid rollback")
    else:
        require(
            isfinite(alt["scale"])
            and alt["scale"] >= 0
            and (alt["scale"] == 0) == (raw <= 0)
            and (alt["extra"] > 0) == (mode == "search"),
            "Bad coefficient",
        )


def audit_run(name, log, model, rows):
    require(
        log["original"] == fingerprint(rows) == model["curve"]
        and log["adapter"] == model["adapter"],
        "Wrong reference",
    )
    require(isfinite(log["seconds"]) and log["seconds"] > 0, "Invalid timing")
    tensors = log["tensors"]
    require(
        tensors["total"] == 392
        and type(tensors["different"]) is int
        and 0 <= tensors["different"] <= 392,
        "Wrong tensor count",
    )
    n = len(rows)
    mismatches = log["different"]
    require(
        mismatches == sorted(set(mismatches))
        and all(type(k) is int and 1 <= k <= n for k in mismatches)
        and (not mismatches) == (log["original"] == log["observed"])
        and len(log["diagnostics"]) == n,
        "Inconsistent trajectory",
    )
    bad = {r["i"]: r["limit"] for r in projection_report({name: rows})["failures"].get(name, [])}
    highlighted = []
    matches = not mismatches and not tensors["different"]
    counts = Counter()
    for i, (row, note) in enumerate(zip(rows, log["diagnostics"], strict=True), 1):
        diagnostic(note, model["trainable"])
        if i not in mismatches:
            require(
                note["proposal"] == row["proposal"] and note["stored"] == row["stored"],
                "Step identity differs",
            )
        if i in bad and matches:
            highlighted.append(dict(i=i, limit=bad[i], **note))
        alt = note["shadow"]
        projected = note["proposal"] > 0
        counts.update(
            {
                "steps": 1,
                "projected": int(projected),
                "positive": int(note["stored"] > 0),
                "crossed_on_write": int(note["projected"] <= 0 < note["stored"]),
                "lost": note["unchanged"],
                "intended": note["intended"],
                "changed": alt["changed"],
                "extra": alt["extra"],
                "search": int(alt["mode"] == "search"),
                "fallback": int(alt["mode"] == "fallback"),
            }
        )
    return dict(
        exact=matches,
        first_different=min(mismatches, default=None),
        tensors_different=tensors["different"],
        seconds=log["seconds"],
        totals=dict(counts),
        matched_violations=highlighted,
    )


def calculate(raw, models, curves):
    require(
        raw["sources"] == check_source(("discrete_step", "update_replay"))
        and raw["training"] == check_source(TRAIN_SOURCES),
        "Replay source changed",
    )
    names = [f"step-{s}" for s in data.SEEDS]
    require(list(raw["runs"]) == names, "Incomplete replication")
    table = {name: audit_run(name, raw["runs"][name], models[name], curves[name]) for name in names}
    totals = Counter()
    for r in table.values():
        totals.update(r["totals"])
    return dict(
        identical=all(x["exact"] for x in table.values()),
        runs=table,
        totals=dict(totals),
        tensors_checked=sum(v["tensors"]["total"] for v in raw["runs"].values()),
        seconds=fsum(x["seconds"] for x in table.values()),
    )


def run(folder, expected, record):
    _, models, curves = inspect(folder, expected)
    raw = folder / "precision-replay.json.gz"
    details = calculate(read(raw), models, curves)
    result = dict(contrast=expected, replay=digest(raw), **details)
    output = folder / "precision-report.json"
    if record:
        require(not output.exists(), "Already summarized")
        write(output, result)
    else:
        require(read(output) == result, "Replay summary changed")
    print("Identical trajectories and tensors:", result["identical"], result["tensors_checked"])
    print(result["totals"])
    for k, v in result["runs"].items():
        print(k, v["first_different"], v["tensors_different"], v["seconds"])
        for row in v["matched_violations"]:
            print(row["i"], *(row[k] for k in ("projected", "addition", "subtraction", "stored")))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=REPO / data.PUBLIC)
    p.add_argument("--expected", required=True)
    p.add_argument("--record", action="store_true")
    a = p.parse_args()
    run(a.folder, a.expected, a.record)
