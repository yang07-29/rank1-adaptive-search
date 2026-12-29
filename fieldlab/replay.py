"""Independent no-GPU learner path: refit retrieval folds, rebuild allocations and re-score the test."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from .assemble import incumbent
from .audit import DEFAULT, check
from .freeze import fit, predict_forum
from .io import GROUPS, REPO, read, require, fingerprint
from .learn_pool import differences, features, fit as fit_ltr, options
from .report import forum_report, panel_report, verify


def near(x, y, tolerance=1e-9):
    if isinstance(x, dict):
        return x.keys() == y.keys() and all(near(v, y[k], tolerance) for k, v in x.items())
    if isinstance(x, (list, tuple)):
        return len(x) == len(y) and all(near(a, b, tolerance) for a, b in zip(x, y, strict=True))
    if isinstance(x, float):
        return abs(x - y) < tolerance
    return x == y


def refit_retrieval(folder, dev):
    runs = read(folder / "development-lists.json.gz")
    expected = read(folder / "joint-dev.json")
    labels = read(REPO / "reports/24-cqa/judgments.json")["positives"]
    examples = {m: defaultdict(list) for m in expected["final"]}
    for g, rows in runs.items():
        for q, lists in rows.items():
            for m, end in [("linear_full", 2), ("linear_both", 4)]:
                examples[m][g].append(differences(*features(lists[:end]), labels[g + "/" + q]))
    for held in [*GROUPS, None]:
        target = expected["folds"][held] if held else expected["final"]
        fitted = {m: fit_ltr(ex, held)["weights"] for m, ex in examples.items()}
        for m, w in fitted.items():
            require(np.allclose(w, target[m]["weights"], atol=1e-5, rtol=1e-5), "Retrieval fit drift")
        if held is not None:
            for q, lists in runs[held].items():
                output = options(lists, fitted)
                require(
                    all(v == dev[held + "/" + q]["orders"][m] for m, v in output.items()),
                    "OOF order drift",
                )
    print("Refit two rankers in 12 folds and on the full development set.")


def mining(folder):
    data = read(folder / "mining-evidence.json.gz")
    meta = read(folder / "ask-mining.json")
    for name, sha in meta["ids_sha256"].items():
        require(fingerprint(data[name]) == sha, "Mined IDs changed")
    counts = [0] * (meta["depth"] + 1)
    for q, row in data["neighbors"].items():
        pos = row["logits"][0]
        index = next(
            (i for i, s in enumerate(row["logits"][1:], 1) if s <= min(0.0, pos - meta["margin"])), 0
        )
        require(index == row["rank"], "Incorrect veto")
        counts[index] += 1
        r = data["random"][q]
        nearest = row["retrieved"][0]
        replacement = row["retrieved"][index - 1] if index else r[-1]
        require(
            data["mined"][q] == r[:2] + [nearest]
            and data["screened"][q] == r[:2] + [replacement]
            and data["matched"][q] == (r[:2] + [nearest] if index else r),
            "Incorrect ablation",
        )
    require(counts == meta["rank_histogram"], "Mining frequency mismatch")
    print("Rebuilt", sum(counts), "four-way negative choices.")


def replay(folder, refit=False, statistics=False):
    labels = check(folder)
    verify(folder, labels["frozen"])
    mining(folder)
    split = read(folder / "split.json")["groups"]
    dev = {}
    for g, s in split.items():
        data = read(folder / "evidence" / (g + ".json.gz"))
        dev.update({g + "/" + q: data[q] for q in s["dev"]})
    if refit:
        refit_retrieval(folder, dev)
    historical = read(REPO / "reports/24-cqa/judgments.json")["positives"]
    trained = fit(dev, historical)
    require(near(trained, read(folder / "fitted.json")), "Model selection or value regression changed")
    total = 0
    for g in GROUPS:
        inputs = read(folder / "evidence" / (g + ".json.gz"))
        rows = {q: inputs[q] for q in split[g]["test"]}
        archive = read(folder / "rankings" / (g + ".json.gz"))
        if refit:
            for q, row in rows.items():
                info = dict(
                    positions=row["positions"], evidence=row["evidence"], order=row["orders"]["old"]
                )
                ref = incumbent(info, row["scores"]["old-full-base"])
                require(all(row["orders"][m] == r for m, r in ref.items()), "Incumbent changed")
        new = predict_forum(rows, trained)
        require(
            new["names"] == archive["names"]
            and new["queries"] == archive["queries"]
            and near(new["allocation"], archive["allocation"]),
            "Prediction drift: " + g,
        )
        total += len(rows) * len(new["names"])
    print("Rebuilt", total, "complete test orders and both budget policies.")
    if statistics:
        summary, table = forum_report(folder, labels["cqa"]["labels"])
        require(near(summary, read(folder / "metrics.json")), "Different test inference")
        require(table == (folder / "paired.csv").read_text(encoding="utf-8"), "Per-query output drift")
        require(
            near(panel_report(folder, labels["manual"]["labels"]), read(folder / "panel-metrics.json")),
            "Manual result drift",
        )
        print("Paired bootstrap, cluster sensitivity, manual evaluation and CSV verified.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=DEFAULT)
    p.add_argument("--refit", action="store_true")
    p.add_argument("--statistics", action="store_true")
    a = p.parse_args()
    replay(a.folder, a.refit, a.statistics)
