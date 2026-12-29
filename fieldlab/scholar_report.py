"""Audit before label access, then recompute the held-out transfer and its assignment effect."""

import argparse
import csv
from math import exp
from pathlib import Path

import numpy as np
from .io import REPO, digest, fingerprint, read, require, write
from .replay import near
from .scholar import TASK, RELEASE, ranking, predictions, sources
from .scholar_data import REVISION, INPUTS, LABELS, check
from .statistics_ir import COLUMNS, comparisons, measure
from live_search import bundle, gate
from pairwise_rank import NAMES
from partial_rank import combine, expected_features, inputs, observe, posterior

ARMS = ("static", "context", "anchor", "rrf", "dense", "linear", "admission")
TEST = dict(
    context_static=("context", "static"),
    linear_rrf=("linear", "rrf"),
    linear_dense=("linear", "dense"),
    context_anchor=("context", "anchor"),
)


def retrieval_path(folder):
    """Locate the same numeric fit in a published tree or a private runner tree."""
    if folder.name == "release" and folder.parent.name == "26-scholar":
        return folder.parent.parent / "25-fields/release/joint-dev.json"
    return folder.parent / "25-fields/joint-dev.json"


def validate(folder, expected):
    manifest = folder / "frozen.json"
    require(digest(manifest) == expected, "Pin differs from public SCIDOCS predictions")
    pin = read(manifest)
    require(
        pin["revision"] == REVISION
        and pin["sources"] == sources()
        and pin["primary"] == ["context", "static"]
        and set(pin["files"]) == {"scores.json.gz", "eligibility.json", "cost.json"},
        "Different source or objective",
    )
    for name, sha in pin["files"].items():
        require(digest(folder / name) == sha, "Altered forecast file " + name)
    joint = retrieval_path(folder)
    require(digest(joint) == pin["learner"], "A different first-stage retrieval model was used")
    coefs = read(joint)["final"]["linear_full"]["weights"]
    meta = read(folder / "eligibility.json")
    bill = read(folder / "cost.json")
    evidence = read(folder / "scores.json.gz")
    require(
        meta["snapshot"] == REVISION
        and near(INPUTS, meta["inputs"])
        and pin["predictions"] == fingerprint(evidence)
        and list(evidence) == meta["kept"]
        and len(evidence) == pin["count"]
        and len(evidence) + len(meta["skipped"]) == meta["original"] == 1000
        and meta["corpus"] == 25657
        and bill["task"] == TASK
        and bill["qwen"]["pairs"] == 10 * len(evidence)
        and bill["qwen"]["tokens"] == sum(sum(r["lengths"]) for r in evidence.values()),
        "Inconsistent transfer coverage or bill",
    )
    w, previous, nets = bundle(REPO / "reports")
    fitted = gate(REPO / "reports")
    states = {}
    for q, row in evidence.items():
        plan, orders = ranking(row["sparse"], row["dense"], previous, coefs)
        require(
            orders == row["orders"]
            and row["called"] == plan["order"][:10]
            and len(row["lengths"]) == len(row["margins"]) == 10
            and 0 < min(row["lengths"]) <= max(row["lengths"]) <= 4096
            and q not in row["sparse"]
            and q not in row["dense"],
            "Different calls or initial ordering",
        )
        result = predictions(plan, row["margins"], w, nets, fitted)
        require(near(result, {k: row[k] for k in result}), "Transferred predictions changed")
        states[q] = plan
    return evidence, states, w, nets


def assignment(ids, x, shared, coefficients, weights):
    """Apply every 3-vector, descending ID at ties, with exact fsum on close calls.

    Vectorize only on well-separated rows. The error tolerance is relative to the sum
    of magnitudes, so a cancellation near zero cannot flip an unresolved comparison.
    """
    design = np.column_stack((x[:, :3], *shared))
    coef = np.column_stack(
        (
            coefficients,
            np.broadcast_to([weights[k] for k in NAMES[3:]], (len(coefficients), 2)),
        )
    )
    require(coef.shape[1] == 5 and np.isfinite(coef).all(), "Invalid rank coefficients")
    score = coef @ design.T
    scale = (np.abs(coef) @ np.abs(design).T).max(axis=1)
    ranked = np.argsort(-score, axis=1, kind="stable")
    gap = np.abs(np.diff(np.take_along_axis(score, ranked, axis=1), axis=1)).min(axis=1)
    inverse = {key: i for i, key in enumerate(ids)}
    for j in np.flatnonzero(gap <= 1.0e-12 * np.maximum(1.0, scale)):
        w = dict(zip(NAMES, coef[j], strict=True))
        ranked[j] = [inverse[d] for d in combine(ids, x, w, shared)]
    return ranked


def matrix_row(plan, row, coeff, w, nets):
    ids = list(plan["positions"])
    x = inputs(plan["positions"], plan["evidence"])
    scores = {d: 1 / (1 + exp(-v)) for d, v in zip(row["called"], row["margins"], strict=True)}
    visible = observe(ids, row["called"], scores.__getitem__)
    shared = expected_features(ids, visible, posterior(x, visible, nets).mean(0))
    return ids, assignment(ids, x, shared, coeff, w)


def parse(path, keys):
    (meta,) = LABELS.values()
    stamp = check(path.read_bytes(), meta)
    rel = {q: {} for q in keys}
    seen = set()
    found = set()
    with path.open(encoding="utf-8-sig") as stream:
        rows = csv.reader(stream, delimiter="\t")
        header = next(rows)
        require(header == ["query-id", "corpus-id", "score"], "Wrong SCIDOCS header")
        for q, d, value in rows:
            require((q, d) not in seen, "Duplicate judgment")
            seen.add((q, d))
            if q in rel:
                found.add(q)
                if float(value) > 0:
                    rel[q][d] = 1
    require(found == set(keys), "Missing transfer judgments")
    return dict(sha256=stamp, relevant=rel)


def decompose(m, static):
    require(
        m.shape == (len(static), len(static)) and np.isfinite(m).all() and len(static) > 1,
        "Incomplete square assignment table",
    )
    actual, random, control = float(np.trace(m) / len(m)), float(m.mean()), float(np.mean(static))
    return dict(
        cells=m.size,
        actual=actual,
        uniform=random,
        static=control,
        assignment=actual - random,
        weight_set=random - control,
        total=actual - control,
    )


def calculate(prepared, judgments, expected):
    rows, states, w, nets = prepared
    keys = list(rows)
    truth = judgments["relevant"]
    require(keys == list(truth), "Truth in unexpected order")
    cnt = len(keys)
    metrics = np.zeros((cnt, len(ARMS), len(COLUMNS)))
    weights = np.asarray([rows[k]["weights"]["context"] for k in keys])
    matrix = np.zeros((cnt, cnt))
    disc = 1.0 / np.log2(np.arange(2, 12))
    changed, unsupported = 0, 0
    for i, q in enumerate(keys):
        record, rel = rows[q], truth[q]
        require(all(v == 1 for v in rel.values()), "Use binary relevance")
        all_orders = {**record["orders"], **record["rankings"]}
        changed += all_orders["context"][0] != all_orders["static"][0]
        ids, idx = matrix_row(states[q], record, weights, w, nets)
        require([ids[p] for p in idx[i]] == all_orders["context"], "Counterfactual diagonal drift")
        if not rel:
            unsupported += 1
            continue
        metrics[i] = [measure(all_orders[name], rel) for name in ARMS]
        gain = np.asarray([int(d in rel) for d in ids])
        matrix[i] = (gain[idx[:, :10]] @ disc) / disc[: len(rel)].sum()
    require(
        np.allclose(np.diag(matrix), metrics[:, 1, 0], rtol=0, atol=1e-12), "Wrong diagonal scores"
    )
    diffs = {
        tag: metrics[:, ARMS.index(a), 0] - metrics[:, ARMS.index(b), 0]
        for tag, (a, b) in TEST.items()
    }
    comp = comparisons({"paper": diffs}, {"paper": [truth[k] for k in keys]})
    effect = decompose(matrix, metrics[:, 0, 0])
    require(
        abs(effect["total"] - comp["context_static"]["delta"]) < 1e-12, "Wrong assignment total"
    )
    means = {
        name: dict(zip(COLUMNS, metrics[:, j].mean(0).tolist(), strict=True))
        for j, name in enumerate(ARMS)
    }
    result = dict(
        frozen=expected,
        judgments_sha256=judgments["sha256"],
        queries=cnt,
        empty_relevance=unsupported,
        positive_pairs=sum(map(len, truth.values())),
        clipped_queries=sum(r["clipped"] > 0 for r in rows.values()),
        changed_first=changed,
        systems=means,
        comparisons=comp,
        supported_here=comp["context_static"]["interval"][0] > 0,
        assignment=effect,
    )
    # Make every expected-value term independently recoverable without saving a million rankings.
    diag = {
        k: dict(
            static=float(metrics[i, 0, 0]),
            context=float(metrics[i, 1, 0]),
            reassignment=float(matrix[i].mean()),
        )
        for i, k in enumerate(keys)
    }
    return result, diag


def run(folder, expected, labels=None, blind=False):
    checked = validate(folder, expected)
    print("Verified SCIDOCS rankings", len(checked[0]), "queries", flush=True)
    if blind:
        return
    path = folder / "judgments.json.gz"
    if labels:
        require(
            not any(
                (folder / n).exists()
                for n in ("metrics.json", "assignments.json.gz", "judgments.json.gz")
            ),
            "Refuse to overwrite an evaluation",
        )
        qrels = parse(labels, list(checked[0]))
    else:
        qrels = read(path)
    report, diag = calculate(checked, qrels, expected)
    if labels:
        write(path, qrels)
        write(folder / "metrics.json", report)
        write(folder / "assignments.json.gz", diag)
    else:
        require(
            near(report, read(folder / "metrics.json"))
            and near(diag, read(folder / "assignments.json.gz")),
            "Transfer results changed",
        )
    print("Dynamic minus static", report["comparisons"]["context_static"])
    print("Reassignment", report["assignment"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=RELEASE)
    p.add_argument("--expected", required=True)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--record-from", type=Path)
    mode.add_argument("--blind", action="store_true")
    args = p.parse_args()
    run(args.folder, args.expected, args.record_from, args.blind)
