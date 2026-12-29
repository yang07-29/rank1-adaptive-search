"""Score exact six-per-question allocation traces. The oracle is isolated from training and deployment."""

import argparse
import csv
import io
from pathlib import Path
import numpy as np

from .audit import DEFAULT
from .decision import COUNTS, HEADS, exact, integral
from .decision_run import sources
from .io import GROUPS, digest, read, require, write
from .replay import near
from .statistics_ir import REPS, comparisons, measure, metrics_summary

CONTROL = ("fixed6", "probe6", "fixed10")
NAMES = (*HEADS, *CONTROL, "hindsight")
PAIRS = {
    "primary": ("decision_dp", "fixed6"),
    "depth_choices": ("ridge_dp", "probe6"),
    "training": ("decision_dp", "ridge_dp"),
    "solver": ("ridge_dp", "ridge_greedy"),
    "decision_vs_two": ("decision_dp", "probe6"),
    "decision_vs_full": ("decision_dp", "fixed10"),
    "headroom": ("hindsight", "decision_dp"),
}


def chosen(values, actions):
    return values[np.arange(len(values)), actions]


def actions(records, keys, model):
    return np.asarray([COUNTS.index(records[q]["counts"][model]) for q in keys], dtype=int)


def forum(pred, plans, labels):
    keys = list(pred["queries"])
    require(keys == list(plans) == list(labels), "Incorrect controller cohort")
    n = len(keys)
    support = [pred["names"].index("fixed" + str(c)) for c in COUNTS]
    matrix = []
    for q in keys:
        row = pred["queries"][q]
        matrix.append([measure([row["ids"][i] for i in row["ranks"][k]], labels[q]) for k in support])
    matrix = np.asarray(matrix)
    payoff = matrix[:, :, 0]
    choices = {k: actions(plans, keys, k) for k in HEADS}
    choices["fixed6"] = np.full(n, 2, dtype=int)
    choices["probe6"] = actions(pred["allocation"], keys, "probe6")
    choices["fixed10"] = np.full(n, 4, dtype=int)
    choices["hindsight"] = np.array([COUNTS.index(c) for c in exact(payoff, quantized=False)])
    auxiliary = {}
    for family in ("ridge", "decision"):
        pred_values = np.asarray([plans[q]["values"][family] for q in keys])
        gain = payoff - payoff[:, 0:1]
        auxiliary[family] = dict(
            mse=float(np.square(pred_values[:, 1:] - gain[:, 1:]).mean()),
            relative_to_six={
                k: float((chosen(pred_values, choice) - pred_values[:, 2]).mean())
                for k, choice in choices.items()
                if k not in ("fixed10", "hindsight")
            },
        )
        objective = integral(pred_values)
        best = int(chosen(objective, choices[family + "_dp"]).sum())
        require(
            all(
                int(chosen(objective, choice).sum()) <= best
                for k, choice in choices.items()
                if k != "fixed10"
            ),
            "Allocation dominated on its own integer objective",
        )
    costs = {}
    lengths = np.array([pred["allocation"][q]["tokens"] for q in keys])
    values = {}
    for name, choice in choices.items():
        depths = 2 + 2 * choice
        used = int(depths.sum())
        require(used == n * (10 if name == "fixed10" else 6), "Reader budget not matched")
        costs[name] = dict(
            reader_pairs=used,
            reader_tokens=int((lengths * (np.arange(10) < depths[:, None])).sum()),
            depths=[int((depths == c).sum()) for c in COUNTS],
        )
        values[name] = chosen(matrix, choice)
    require(
        all(
            values["hindsight"][:, 0].mean() + 1.0e-11 >= value[:, 0].mean()
            for key, value in values.items()
            if key != "fixed10"
        ),
        "Impossible budget ceiling",
    )
    return np.stack([values[k] for k in NAMES], axis=1), costs, auxiliary, choices


def calculate(folder, sha, reps=REPS):
    spec = read(folder / "decision-frozen.json")
    require(
        sha == digest(folder / "decision-frozen.json") and spec["sources"] == sources(),
        "Unknown policy digest",
    )
    require(
        tuple(spec["primary"]) == PAIRS["primary"] and tuple(spec["methods"]) == HEADS, "Policy changed"
    )
    for file, ref in spec["files"].items():
        require(digest(folder / file) == ref, "Changed decision evidence")
    judgments = read(folder / "judgments.json.gz")
    require(
        spec["frozen"] == judgments["frozen"] == digest(folder / "frozen.json"), "Wrong scoring table"
    )
    plans = read(folder / "decision-allocation.json.gz")
    groups, details, model, delta, truth = {}, {}, {}, {}, {}
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["forum", "qid", *[n + "_calls" for n in NAMES], *[n + "_ndcg10" for n in NAMES]])
    stored = read(folder / "metrics.json")
    for g in GROUPS:
        check = folder / "rankings" / (g + ".json.gz")
        require(
            digest(check) == read(folder / "frozen.json")["files"]["rankings/" + g + ".json.gz"],
            "Rank drift",
        )
        pred = read(check)
        labels = judgments["cqa"]["labels"][g]
        truth[g] = list(labels.values())
        groups[g], details[g], model[g], indices = forum(pred, plans[g], labels)
        u = {name: groups[g][:, i, 0] for i, name in enumerate(NAMES)}
        for ref in CONTROL:
            require(
                abs(u[ref].mean() - stored["metrics"][ref]["by_forum"][g]["ndcg10"]) < 1.0e-10,
                "Control mismatch",
            )
        delta[g] = {k: u[a] - u[b] for k, (a, b) in PAIRS.items()}
        for i, q in enumerate(plans[g]):
            writer.writerow(
                [
                    g,
                    q,
                    *[COUNTS[indices[name][i]] for name in NAMES],
                    *[f"{u[name][i]:.10f}" for name in NAMES],
                ]
            )
    costs = {}
    for name in NAMES:
        rows = [v[name] for v in details.values()]
        costs[name] = dict(
            reader_pairs=sum(r["reader_pairs"] for r in rows),
            reader_tokens=sum(r["reader_tokens"] for r in rows),
            depths=np.array([r["depths"] for r in rows]).sum(0).tolist(),
        )
    ce = stored["cost"]["fixed6"]
    return dict(
        frozen=sha,
        reps=reps,
        pairs=PAIRS,
        common_front_pairs=ce["front_calls"],
        common_front_tokens=ce["front_tokens"],
        metrics=dict(zip(NAMES, metrics_summary(groups), strict=True)),
        cost=costs,
        by_forum=details,
        fit=model,
        contrasts=comparisons(delta, truth, reps=reps),
    ), buf.getvalue()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=DEFAULT)
    p.add_argument("--expected", required=True)
    p.add_argument("--record", action="store_true")
    a = p.parse_args()
    result, table = calculate(a.folder, a.expected)
    out = a.folder / "decision-metrics.json"
    case = a.folder / "decision.csv"
    if a.record:
        require(not out.exists() and not case.exists(), "Refuse to replace evaluated decisions")
        write(out, result)
        case.write_bytes(table.encode())
    else:
        require(
            near(result, read(out)) and table == case.read_text(encoding="utf-8"),
            "Allocation report mismatch",
        )
    for key, item in result["contrasts"].items():
        print(key, round(item["delta"], 6), [round(c, 6) for c in item["interval"]])
