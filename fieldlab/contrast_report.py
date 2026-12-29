"""Restore NevIR annotations only after the common score manifest was published."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import fmean

import numpy as np

from . import contrast_data as data
from .contrast_proof import inspect
from .io import GROUPS, REPO, digest, fingerprint, read, require, write
from .replay import near
from .statistics_ir import connected, grouped_bootstrap, measure

CONTRASTS = {
    "primary": ("step", "grad"),
    "hard_mean": ("hard", "mean"),
    "step_hard": ("step", "hard"),
    "step_mix": ("step", "mix"),
    **{m + "_parent": (m, "parent") for m in data.STUDIES},
}


def restore(test, trained, public_input_hash):
    sheets = [data.ordered(pair) for pair in test]
    require(
        fingerprint(sheets) == public_input_hash, "The published scores describe different inputs"
    )
    train_q = {data.norm(q) for queries, _ in trained for q in queries}
    train_d = {data.norm(d) for _, docs in trained for d in docs}
    answers, overlaps, normalized = [], [], []
    duplicate = Counter()
    for (qs, ds), (bare_q, bare_d) in zip(test, sheets, strict=True):
        # If either list has a literal tie, a deterministic pointwise reader cannot win both.
        answers.append(int((bare_q[0] != qs[0]) != (bare_d[0] != ds[0])))
        a, b = map(lambda pair: {data.norm(x) for x in pair}, (qs, ds))
        normalized.append(b)
        overlaps.append(int(bool(a & train_q)) + 2 * int(bool(b & train_d)))
        duplicate["equal_questions"] += len(a) < 2
        duplicate["equal_documents"] += len(b) < 2
    return dict(
        mapping=answers,
        clusters=connected(normalized).tolist(),
        overlap=overlaps,
        degenerate=dict(duplicate),
        unkeyed=public_input_hash,
    )


def paired_metrics(matrix, assignment):
    v = np.asarray(matrix, dtype=float)
    bit = np.asarray(assignment)
    require(
        v.shape == (len(bit), 4)
        and len(bit) > 0
        and np.isfinite(v).all()
        and np.isin(bit, [0, 1]).all(),
        "Malformed paired score table",
    )
    sign = 1.0 - 2.0 * bit
    a = sign * (v[:, 0] - v[:, 1])
    b = sign * (v[:, 3] - v[:, 2])
    signal = (a + b) / 2
    bias = np.abs(a - b) / 2
    correct = (a > 0) & (b > 0)
    np.testing.assert_allclose(np.minimum(a, b), signal - bias, atol=1e-10)
    tie = (a == 0) | (b == 0)
    same = ((a > 0) & (b < 0)) | ((a < 0) & (b > 0))
    wrong = (a < 0) & (b < 0)
    require(np.all(correct.astype(int) + same + tie + wrong == 1), "Paired partition mismatch")
    return {
        "both": correct.astype(float),
        "single": ((a > 0).astype(float) + (b > 0)) * 0.5,
        "same_document": same.astype(float),
        "neither": wrong.astype(float),
        "any_tie": tie.astype(float),
        "mean_signal": signal,
        "mean_abs_bias": bias,
        "worst_margin": np.minimum(a, b),
    }


def old_metrics(data_rows, ranked, truth):
    values = []
    for (key, row), indices in zip(data_rows.items(), ranked, strict=True):
        g, q = key.split("/")
        require(sorted(indices) == list(range(6)), "Expected exactly six scores")
        ids = row["before"]
        order = [ids[i] for i in indices] + ids[6:]
        values.append(measure(order, truth[g][q])[0])
    return np.asarray(values)


def averaging(method):
    return ["parent"] if method == "parent" else [f"{method}-{s}" for s in data.SEEDS]


def aggregate(metrics, method):
    samples = averaging(method)
    return {k: np.mean([metrics[name][k] for name in samples], axis=0) for k in metrics["parent"]}


def compare(values, clusters, communities, reps=10000):
    """Resample the query-level seed mean, never a union of 3N independent cases."""
    args = [values[a]["both"] - values[b]["both"] for a, b in CONTRASTS.values()]
    difference = np.column_stack(args)
    old = np.column_stack([values[a]["forum"] - values[b]["forum"] for a, b in CONTRASTS.values()])
    groups = [old[np.asarray(communities) == g] for g in dict.fromkeys(communities)]
    ci = grouped_bootstrap([difference], [np.asarray(clusters)], reps=reps, seed=42)
    prior = grouped_bootstrap(groups, reps=reps, seed=42)
    result = {}
    for i, (name, (a, b)) in enumerate(CONTRASTS.items()):
        deltas = [float(x[:, i].mean()) for x in groups]
        result[name] = dict(
            pair=[a, b],
            paired_delta=float(difference[:, i].mean()),
            paired_interval=ci[i].tolist(),
            forum_delta=fmean(deltas),
            forum_interval=prior[i].tolist(),
            by_forum=dict(zip(dict.fromkeys(communities), deltas, strict=True)),
        )
    return result


def decision(primary):
    return primary["forum_interval"][0] > 0 and primary["paired_interval"][0] > -0.01


def trajectory(rows):
    nonzero = [r for r in rows if r["proposed_norm"] > 0]

    def dot_positive(r, key):
        return r[key] > 1e-10 + 1e-6 * r["m_norm"] * r["proposed_norm"]

    return dict(
        steps=len(rows),
        moving=len(nonzero),
        conflicts=sum(r["gradient_dot"] < 0 for r in rows),
        proposals_up=sum(dot_positive(r, "proposal") for r in nonzero),
        stored_up=sum(dot_positive(r, "stored") for r in nonzero),
        corrected=sum(r["correction_norm"] > 0 for r in nonzero),
        feasible_grad_but_up=sum(
            r["adjusted_dot"] >= -1e-6 * r["m_norm"] * r["before_clip"] - 1e-12
            and dot_positive(r, "proposal")
            for r in nonzero
        ),
        clipped=sum(r["before_clip"] > 1 for r in rows),
        examples=rows[-1]["seen"],
        replay_tokens=sum(r["replay"]["tokens"] for r in rows),
        current_tokens=sum(r["task"]["tokens"] for r in rows),
        terminal_loss=fmean(r["task"]["loss"] for r in rows[-10:]),
        mean_stored=fmean(r["stored"] for r in nonzero),
        sum_stored=sum(r["stored"] for r in nonzero),
        maximum_stored=max(r["stored"] for r in nonzero),
    )


def calculate(raw, labels, truth):
    slates, meta, curves = raw
    records = slates["outputs"]
    per_run = {}
    for name, record in records.items():
        measures = paired_metrics(record["nev"], labels["mapping"])
        measures["forum"] = old_metrics(slates["guard"], record["rankings"], truth)
        per_run[name] = measures
    per_arm = {k: aggregate(per_run, k) for k in ("parent", *data.STUDIES)}
    clean = np.asarray(labels["overlap"]) == 0
    require(
        len(clean) == len(labels["mapping"]) and np.isin(labels["overlap"], [0, 1, 2, 3]).all(),
        "Invalid overlap report",
    )

    def line(group):
        return dict(
            **{k: float(v.mean()) for k, v in group.items()},
            both_no_exact_text=float(group["both"][clean].mean()) if clean.any() else None,
        )

    groups = [k.split("/")[0] for k in slates["guard"]]
    require(tuple(dict.fromkeys(groups)) == tuple(GROUPS), "Wrong community order")
    contrasts = compare(per_arm, labels["clusters"], groups)
    return dict(
        pairs=len(clean),
        clusters=len(set(labels["clusters"])),
        no_overlap=int(clean.sum()),
        query_overlap=sum(int(x & 1 != 0) for x in labels["overlap"]),
        document_overlap=sum(int(x & 2 != 0) for x in labels["overlap"]),
        degenerate=labels["degenerate"],
        arm_means={k: line(m) for k, m in per_arm.items()},
        runs={k: line(m) for k, m in per_run.items()},
        contrasts=contrasts,
        passes_primary=decision(contrasts["primary"]),
        trajectories={k: trajectory(curve) for k, curve in curves.items()},
        timing=dict(
            training_seconds=sum(x["seconds"] for x in meta.values()),
            scoring_seconds=sum(
                sum(rec["bill"][key]["seconds"] for key in ("new", "old"))
                for rec in records.values()
            ),
        ),
    )


def run(folder, expected, record_from=None):
    data_rows = inspect(folder, expected)
    pin = read(folder / "frozen.json")
    parent = (
        folder.parent.parent / "25-fields/release"
        if folder.name == "release"
        else folder.parent / "25-fields"
    )
    old = read(parent / "judgments.json.gz")
    require(old["frozen"] == data.PREVIOUS, "Forum judgments refer to a different study")
    docs = folder / "judgments.json.gz"
    target = folder / "metrics.json"
    if record_from is not None:
        require(not target.exists() and not docs.exists(), "Already evaluated")
        labels = restore(
            data.source(record_from, "test"), data.training(record_from)[0], pin["inputs"]["bare"]
        )
        labels.update(frozen=expected, source=digest(record_from / data.DATA / "test.jsonl"))
    else:
        labels = read(docs)
        require(
            labels["frozen"] == expected and labels["unkeyed"] == pin["inputs"]["bare"],
            "Wrong labels",
        )
    metrics = calculate(data_rows, labels, old["cqa"]["labels"])
    if record_from is not None:
        write(docs, labels)
        write(target, metrics)
    else:
        require(near(metrics, read(target)), "Paired test or old task changed")
    for k, v in metrics["arm_means"].items():
        print(k, "paired, per-query, old", *[round(v[f], 6) for f in ("both", "single", "forum")])
    print(metrics["contrasts"]["primary"], metrics["passes_primary"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=REPO / data.PUBLIC)
    p.add_argument("--expected", required=True)
    p.add_argument("--record-from", type=Path, help="Private workspace containing data/nevir")
    args = p.parse_args()
    run(args.folder, args.expected, args.record_from)
