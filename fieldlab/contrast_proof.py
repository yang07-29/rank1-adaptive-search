"""A dependency-free audit of the continuation study, without opening its test judgments."""

import argparse
from itertools import accumulate
from math import isfinite, log2
from pathlib import Path

from . import contrast_data as data
from .audit import decode
from .io import REPO, digest, fingerprint, read, require

TRAIN_SOURCES = (
    "contrast_data",
    "contrast_math",
    "contrast_train",
    "decoder",
    "io",
    "train",
    "mine",
)
SOURCES = (*TRAIN_SOURCES, "contrast_score", "contrast_proof", "predict", "policy", "provenance")
FILES = {"training.json", "steps.json.gz", "scores.json.gz"}
TARGET = "1ff9d0cebc9915e5d8d22c1b2dd2a3510f4f2b711c38bc5cedfb94595f60713f"


def check_source(files):
    return {name: digest(Path(__file__).parent / (name + ".py")) for name in files}


def recompute(row):
    """Re-derive the six-document permutation from scores without importing the production mixer."""
    require(len(row) == 6 and all(map(isfinite, row)), "Wrong old-task score row")
    reader = sorted(range(6), key=lambda i: (-row[i], i))
    return sorted(range(6), key=lambda i: -(0.5 / log2(i + 2) + 0.5 / log2(reader.index(i) + 2)))


class ProjectionResidual(ValueError):
    """A numerical failure, distinct from a malformed trace or a modified prediction."""


def curve_audit(row, arm):
    for k in ("g_norm", "m_norm", "before_clip", "proposed_norm", "stored_norm", "correction_norm"):
        require(isfinite(row[k]) and row[k] >= 0, "Invalid norm")
    for k in ("gradient_dot", "adjusted_dot", "proposal", "stored", "cosine"):
        require(isfinite(row[k]), "Nonfinite dot product")
    require(abs(row["cosine"]) < 1.000001, "Invalid cosine")
    if arm == "grad":
        require(
            row["adjusted_dot"] >= -1e-6 * row["g_norm"] * row["m_norm"] - 1e-12,
            "Gradient projection failed",
        )
    if arm != "step" or row["proposal"] <= 0:
        require(
            row["proposal"] == row["stored"] and row["correction_norm"] == 0,
            "Unexpected change after Adam",
        )
    else:
        require(row["m_norm"] > 0, "Zero reference cannot conflict")
        # A projection rounded back into millions of FP32 weights can leave a small residual.
        scale = row["m_norm"] * row["proposed_norm"]
        if abs(row["stored"]) > max(1e-8, 1e-4 * scale):
            raise ProjectionResidual("Unresolved first-order constraint")


def projection_report(curves, *, strict=False):
    """Retain every original failure. No other audit error is reportable this way."""
    failed = {}
    for key, rows in curves.items():
        arm, _seed = key.split("-")
        require(arm in data.STUDIES, "Unknown training method")
        for r in rows:
            try:
                curve_audit(r, arm)
            except ProjectionResidual:
                if strict:
                    raise
                scale = r["m_norm"] * r["proposed_norm"]
                failed.setdefault(key, []).append(
                    dict(
                        i=r["i"],
                        proposal=r["proposal"],
                        stored=r["stored"],
                        limit=max(1e-8, 1e-4 * scale),
                    )
                )
    return dict(
        strict_ok=not failed,
        checked=sum(len(rows) for rows in curves.values()),
        failed_steps=sum(len(v) for v in failed.values()),
        failures=failed,
    )


def verify_receipt(report, runs, curves, receipt):
    """Match all checkpoints, full curves and failed positions against a prior training receipt."""
    require(
        receipt["strict_ok"] is report["strict_ok"]
        and receipt["models"].keys() == runs.keys() == curves.keys(),
        "Wrong pre-inference receipt",
    )
    for k, r in runs.items():
        require(
            receipt["models"][k]
            == dict(
                adapter=r["adapter"],
                curve=fingerprint(curves[k]),
                runs=fingerprint(r),
                checked=len(curves[k]),
                failures=report["failures"].get(k, []),
            ),
            "Training receipt mismatch: " + k,
        )


def billing(record):
    return tuple(record[k] for k in ("pairs", "tokens", "slots", "batches"))


def validate(folder, pin, old):
    require(
        pin["main"] == data.PREVIOUS == digest(old / "frozen.json")
        and pin["revision"] == data.REVISION,
        "Different parent or dataset",
    )
    require(
        pin["sources"] == check_source(SOURCES)
        and set(pin["files"]) == FILES
        and pin["arms"] == list(data.NAMES)
        and pin["primary"] == ["step", "grad"]
        and pin["tolerance"] == 0.01,
        "Source, study or decision mismatch",
    )
    for k, expected in pin["files"].items():
        require(digest(folder / k) == expected, "Study file changed " + k)
    require(
        pin["inputs"]["old"] == "d2f78c16679a2772ed833a342e6bcd3ff3d3b78d676d8903d072b81b210ec7f1"
        and pin["inputs"]["cases"]
        == "d645192202d5873b45495b264acaedbd605ded743d8cadd6ab1795c596ddb7d2",
        "The precommitted forum slate differs",
    )
    frozen = read(old / "frozen.json")["files"]

    def parent_read(name):
        require(digest(old / name) == frozen[name], "Wrong protected file " + name)
        return read(old / name)

    parent = parent_read("training.json")[data.DEPLOYED]
    subset = data.guard(parent_read("split.json")["groups"])
    metrics = read(folder / "scores.json.gz")
    meta = read(folder / "training.json")
    curves = read(folder / "steps.json.gz")
    ids = metrics["guard"]
    require(
        len(ids) == 1536
        and list(ids) == [g + "/" + q for g in subset for q in subset[g]]
        and fingerprint(ids) == pin["inputs"]["cases"],
        "Wrong regression slice",
    )
    for g, keys in subset.items():
        prior = parent_read(f"rankings/{g}.json.gz")
        for q in keys:
            current = ids[g + "/" + q]
            ref = decode(prior["names"], prior["queries"][q])["fixed0"]
            require(
                ref == current["before"]
                and current["lengths"] == prior["allocation"][q]["tokens"][:6],
                "Reader prefix or effective tokens changed",
            )
    expected = dict(
        old=sum(sum(item["lengths"]) for item in ids.values()), new=sum(metrics["lengths"])
    )
    outputs = metrics["outputs"]
    require(
        set(meta) == set(curves) == set(data.NAMES[1:])
        and list(outputs) == list(data.NAMES)
        and len(metrics["lengths"]) == 5532,
        "Missing model, trace or input length",
    )
    for name, record in outputs.items():
        sign = record["identity"]
        sha = parent["adapter_sha256"] if name == "parent" else meta[name]["adapter"]
        require(
            sign == dict(sources=pin["sources"], adapter=sha, tokens=pin["inputs"]),
            "Wrong scoring job",
        )
        require(
            len(record["rankings"]) == len(record["forum"]) == 1536
            and all(
                recompute(a) == b for a, b in zip(record["forum"], record["rankings"], strict=True)
            ),
            "Regressed ranks differ from stored margins",
        )
        require(
            len(record["nev"]) == 1383
            and all(len(line) == 4 and all(map(isfinite, line)) for line in record["nev"]),
            "Bad paired prediction",
        )
        for task, target in (("new", 5532), ("old", 9216)):
            bill = record["bill"][task]
            require(
                billing(bill) == billing(outputs["parent"]["bill"][task])
                and bill["pairs"] == target
                and bill["tokens"] == expected[task]
                and bill["slots"] >= bill["tokens"]
                and bill["seconds"] > 0,
                "Different inference budget",
            )
    train_sources = check_source(TRAIN_SOURCES)
    for s in data.SEEDS:
        batches = data.schedule(947, 4096, s)
        cumulative = list(accumulate(len(x) for x, _ in batches))
        require(len(batches) == 120 and cumulative[-1] == 1894, "Invalid paired schedule")
        for arm in data.STUDIES:
            k = f"{arm}-{s}"
            run, curve = meta[k], curves[k]
            require(
                run["sources"] == train_sources
                and run["seed"] == s
                and run["arm"] == arm
                and run["order"] == fingerprint(batches)
                and run["curve"] == fingerprint(curve)
                and run["parent"] == parent["adapter_sha256"]
                and run["training"]["training"] == TARGET
                and run["training"]["tokens_sha256"]
                == "3f0c5d1c2c729959c8d96ff90830f69268707d4c5aa9e9132dfd07ddb227d455"
                and run["training"]["replay"] == parent["sequences_sha256"]
                and run["training"] == meta["mean-42"]["training"]
                and run["trainable"] == 9232384
                and run["rate"] == 2e-5
                and run["decay"] == 0.01
                and run["steps"] == len(curve) == 120
                and run["groups"] == 1894
                and run["memory_groups"] == 960,
                "Mismatched initialization, inputs, training plan or curve",
            )
            for i, (r, ref) in enumerate(zip(curve, curves[f"mean-{s}"], strict=True), 1):
                require(
                    r["i"] == i and r["seen"] == cumulative[i - 1] and r["lr"] == ref["lr"],
                    "Update or LR mismatch",
                )
                for task in ("task", "replay"):
                    require(
                        all(r[task][k] == ref[task][k] for k in ("tokens", "slots"))
                        and isfinite(r[task]["loss"]),
                        "Different minibatches",
                    )
    diagnostic = projection_report(curves)
    require(pin["projection_check"] == diagnostic, "Missing or changed projection failure")
    return metrics, meta, curves


def inspect(folder, expected):
    pin = folder / "frozen.json"
    require(digest(pin) == expected, "Incorrect public commit digest")
    base = folder.parent / "25-fields"
    if folder.name == "release" and folder.parent.name == "27-contrast":
        base = folder.parent.parent / "25-fields/release"
    return validate(folder, read(pin), base)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=REPO / data.PUBLIC)
    p.add_argument("--expected", required=True)
    p.add_argument(
        "--strict-updates", action="store_true", help="Fail on any original residual violation"
    )
    p.add_argument(
        "--receipt", type=Path, help="Optional earlier receipt from training, before scoring"
    )
    a = p.parse_args()
    _, runs, curves = inspect(a.folder, a.expected)
    diagnostic = projection_report(curves)
    if a.receipt:
        verify_receipt(diagnostic, runs, curves, read(a.receipt))
        print(
            "All adapters, step histories and numerical failures match the pre-inference receipt."
        )
    print(
        "Verified the identity of 15 training trails, 16 paired outputs and old-task budgets without labels."
    )
    print(
        "Strict projection check:",
        "PASS" if diagnostic["strict_ok"] else "FAIL",
        diagnostic["failed_steps"],
        "steps outside the original limit",
        flush=True,
    )
    if a.strict_updates:
        projection_report(curves, strict=True)
