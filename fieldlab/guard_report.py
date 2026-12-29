"""Evaluate the discrete-write control after both prediction manifests became public."""

import argparse
from pathlib import Path

import numpy as np

from . import contrast_data as data
from .contrast_report import old_metrics, paired_metrics
from .guard_proof import inspect, passed
from .io import GROUPS, REPO, digest, read, require, write
from .replay import near
from .statistics_ir import grouped_bootstrap


def compare(contrast, forum, clusters, groups, reps=10000):
    """Rows are examples, columns are paired seeds. Keep every seed on every draw."""
    a, b = np.asarray(contrast, dtype=float), np.asarray(forum, dtype=float)
    require(
        a.shape == (len(clusters), len(data.SEEDS))
        and b.shape == (len(groups), len(data.SEEDS))
        and len(groups) > 0
        and len(clusters) > 0,
        "Invalid paired panels",
    )

    def paired(x):
        return np.column_stack([x.mean(axis=1), x])

    new = paired(a)
    old = paired(b)
    blocks = {g: old[np.asarray(groups) == g] for g in dict.fromkeys(groups)}
    ci = grouped_bootstrap([new], [np.asarray(clusters)], reps=reps, seed=42)
    interval = grouped_bootstrap(list(blocks.values()), reps=reps, seed=42)
    old_mean = np.mean([v.mean(axis=0) for v in blocks.values()], axis=0)
    payload = {}
    for i, key in enumerate(("mean", *map(str, data.SEEDS))):
        payload[key] = dict(
            paired_delta=float(new[:, i].mean()),
            paired_interval=ci[i].tolist(),
            forum_delta=float(old_mean[i]),
            forum_interval=interval[i].tolist(),
            by_forum={k: float(v[:, i].mean()) for k, v in blocks.items()},
        )
    return payload


def improved(estimate):
    return estimate["paired_interval"][0] > 0 and estimate["forum_interval"][0] > 0


def metric_table(reference, candidate, labels, truth):
    panels = reference["guard"]
    groups = [s.split("/")[0] for s in panels]
    require(
        tuple(dict.fromkeys(groups)) == tuple(GROUPS)
        and all(groups.count(g) == 128 for g in GROUPS),
        "Wrong old panel",
    )
    require(len(labels["clusters"]) == len(labels["mapping"]) == 1383, "Wrong paired panel")
    arms = {}
    for arm, source in (("step", reference), ("guard", candidate)):
        runs = []
        for seed in data.SEEDS:
            item = source["outputs"][f"{arm}-{seed}"]
            both = paired_metrics(item["nev"], labels["mapping"])["both"]
            forum = old_metrics(panels, item["rankings"], truth)
            runs.append((both, forum))
        arms[arm] = tuple(np.column_stack(columns) for columns in zip(*runs, strict=True))
    delta = [a - b for a, b in zip(arms["guard"], arms["step"], strict=True)]
    estimates = compare(*delta, labels["clusters"], groups)
    totals = {}
    for name, (both, forum) in arms.items():
        totals[name] = dict(
            both=float(both.mean()),
            forum=float(forum.mean()),
            paired_correct=both.sum(axis=0).astype(int).tolist(),
            forum_by_seed=forum.mean(axis=0).tolist(),
        )
    changes = {}
    for k, x in zip(("paired", "forum"), delta, strict=True):
        changes[k] = dict(
            improved=(x > 0).sum(axis=0).tolist(),
            hurt=(x < 0).sum(axis=0).tolist(),
            tied=(x == 0).sum(axis=0).tolist(),
        )
    return dict(
        arm_means=totals,
        changes=changes,
        paired=estimates,
        both_improve=improved(estimates["mean"]),
    )


def run(folder, expected, record):
    reference, candidate, models, details = inspect(folder, expected)
    pin = read(folder / "guard-frozen.json")
    labels = read(folder / "judgments.json.gz")
    parent = (
        folder.parent.parent / "25-fields/release"
        if folder.name == "release"
        else folder.parent / "25-fields"
    )
    old = read(parent / "judgments.json.gz")
    require(
        labels["frozen"] == pin["contrast"]
        and labels["unkeyed"] == pin["inputs"]["bare"]
        and old["frozen"] == data.PREVIOUS,
        "Wrong label alignment",
    )
    scores = metric_table(reference, candidate, labels, old["cqa"]["labels"])
    baseline = read(folder / "metrics.json")["arm_means"]["step"]
    require(
        all(near(baseline[k], scores["arm_means"]["step"][k]) for k in ("both", "forum")),
        "Step effect differs from original",
    )
    report = dict(
        guard=expected,
        contrast=pin["contrast"],
        updates=details,
        passes_updates=passed(details),
        training_seconds=sum(x["seconds"] for x in models.values()),
        paired_labels=digest(folder / "judgments.json.gz"),
        forum_labels=digest(parent / "judgments.json.gz"),
        **scores,
    )
    path = folder / "guard-results.json"
    if record:
        require(not path.exists(), "Already evaluated")
        write(path, report)
    else:
        require(near(report, read(path)), "Stored control report changed")
    print("Numerical control", report["passes_updates"], "both improve", report["both_improve"])
    print(report["arm_means"])
    print(report["paired"]["mean"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--expected", required=True)
    p.add_argument("--folder", type=Path, default=REPO / data.PUBLIC)
    p.add_argument("--record", action="store_true")
    a = p.parse_args()
    run(a.folder, a.expected, a.record)
