"""Evaluate sealed sequential actions. Resample windows rather than treating related decisions as independent."""

import argparse
import csv
import io
from pathlib import Path
import numpy as np

from .audit import DEFAULT
from .decision import COUNTS
from .io import GROUPS, read, require, digest, write
from .replay import near
from .statistics_ir import (
    REPS,
    SEED,
    EPS,
    comparisons,
    grouped_bootstrap,
    measure,
    metrics_summary,
)
from .stream import (
    CAPACITY,
    METHODS,
    PRIMARY,
    SEEDS,
    SCALE,
    WINDOW,
    arrivals,
    balances,
    units,
)
from .stream_run import PIN, TRACE, TARIFF, parents, sources

PAIRS = {
    "primary": PRIMARY,
    "pricing": ("bellman", "priced"),
    "future_value": ("bellman", "myopic"),
    "lookahead": ("offline_credit", "bellman"),
    "credit_limit": ("offline_total", "offline_credit"),
    "offline": ("offline_total", "fixed6"),
}


def intervals(diffs, truth, reps=REPS):
    """Keep a common order and resample the whole possibly short tail as one block."""
    result = comparisons(diffs, truth, reps=reps)
    xs = [np.column_stack([d[k] for k in PAIRS]) for d in diffs.values()]
    groups = [np.arange(len(x)) // WINDOW for x in xs]
    assert SEED == 42
    block = grouped_bootstrap(xs, groups, reps, seed=SEED)
    for name, ci in zip(PAIRS, block, strict=True):
        row = result[name]
        row["individual_interval"] = row["interval"]
        row["interval"] = ci.tolist()
        row["passes_rule"] = bool(
            ci[0] > 0
            and row["positive_forums"] >= 8
            and min(row["leave_one_out"].values()) > 0
        )
    return result


def settle(series, bounded):
    return [
        v
        for lo in range(0, len(series), WINDOW)
        for v in balances(series[lo : lo + WINDOW], bounded)
    ]


def matrix(pred, labels, keys):
    columns = [pred["names"].index("fixed" + str(k)) for k in COUNTS]

    def measures(q):
        row = pred["queries"][q]
        return [
            measure([row["ids"][i] for i in row["ranks"][column]], labels[q])
            for column in columns
        ]

    return np.asarray([measures(q) for q in keys])


def one_forum(forum, trace, plans, pred, labels, writer):
    keys = trace[str(SEEDS[0])]["keys"]
    n = len(keys)
    index = {q: i for i, q in enumerate(keys)}
    require(
        len(index) == n
        and set(index) == set(plans) == set(labels) == set(pred["queries"]),
        "Mismatched cohorts",
    )
    matrix_by_depth = matrix(pred, labels, keys)
    tokens = np.asarray([pred["allocation"][q]["tokens"] for q in keys])
    raw = np.array([units(plans[q]["values"]["decision"]) for q in keys])
    effects = {}
    bank = {}
    performance = {}
    costs = {}
    for seed in SEEDS:
        trial = trace[str(seed)]
        order = trial["keys"]
        require(order == arrivals(seed, forum, plans), "Arrival order changed")
        ix = np.array([index[q] for q in order])
        scores = {}
        for name in METHODS:
            depths = trial["counts"][name]
            require(len(depths) == n and sum(depths) == 6 * n, "Wrong total")
            balance = settle(depths, name != "offline_total")
            ks = np.array(depths)
            j = ks // 2 - 1
            arr = matrix_by_depth[ix, j]
            scores[name] = arr[:, 0]
            if seed == SEEDS[0]:
                time_left = (
                    np.minimum(WINDOW - np.arange(n) % WINDOW, n - np.arange(n)) - 1
                )
                credit = np.asarray(balance)
                is_tail = time_left == 0
                interior = ~is_tail
                effective_max = np.minimum(2 * CAPACITY, 4 * time_left)
                expected = raw[ix, j] - raw[ix, 2]
                bank[name] = balance
                performance[name] = arr
                costs[name] = dict(
                    pairs=sum(depths),
                    tokens=int((tokens[ix] * (np.arange(10) < ks[:, None])).sum()),
                    predicted_vs_fixed=float(expected.mean() / SCALE),
                    depths=[depths.count(k) for k in COUNTS],
                    changed_from_fixed=int((ks != 6).sum()),
                    interior=int(interior.sum()),
                    at_zero=int(((credit == 0) & interior).sum()),
                    at_effective_max=int(((credit == effective_max) & interior).sum()),
                    in_debt=int((credit < 0).sum()),
                    excess=int((credit > 2 * CAPACITY).sum()),
                )
        effects[str(seed)] = {
            k: float((scores[a] - scores[b]).mean()) for k, (a, b) in PAIRS.items()
        }
    chosen = trace[str(SEEDS[0])]["counts"]
    for i, q in enumerate(keys):
        writer.writerow(
            [
                forum,
                q,
                i // WINDOW + 1,
                i % WINDOW + 1,
                *[chosen[k][i] for k in METHODS],
                *[bank[k][i] for k in METHODS],
                *[f"{performance[k][i, 0]:.10f}" for k in METHODS],
            ]
        )
    return (
        np.stack([performance[k] for k in METHODS], axis=1),
        [labels[q] for q in keys],
        costs,
        effects,
    )


def calculate(folder, expected, reps=REPS):
    require(expected == digest(folder / PIN), "Wrong streaming freeze")
    manifest = read(folder / PIN)
    require(
        manifest["source"] == sources() and manifest["decision"] == parents(folder),
        "Different parent runs",
    )
    require(
        manifest["primary"] == list(PRIMARY)
        and manifest["methods"] == list(METHODS)
        and manifest["seeds"] == list(SEEDS)
        and manifest["window"] == WINDOW
        and manifest["capacity"] == CAPACITY
        and manifest["scale"] == SCALE,
        "Analysis plan changed",
    )
    for k in (TRACE, TARIFF):
        require(digest(folder / k) == manifest["files"][k], "Changed " + k)
    judged = read(folder / "judgments.json.gz")
    require(
        judged["frozen"] == digest(folder / "frozen.json"), "Judgment cohort mismatch"
    )
    baseline = read(folder / "metrics.json")
    trace = read(folder / TRACE)
    plans = read(folder / "decision-allocation.json.gz")
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(
        [
            "forum",
            "qid",
            "window",
            "position",
            *[k + "_reads" for k in METHODS],
            *[k + "_remaining_pairs" for k in METHODS],
            *[k + "_ndcg10" for k in METHODS],
        ]
    )
    costs, truth, groups, effects, diffs = {}, {}, {}, {}, {}
    for g in GROUPS:
        pred = read(folder / "rankings" / (g + ".json.gz"))
        groups[g], truth[g], costs[g], effects[g] = one_forum(
            g, trace[g], plans[g], pred, judged["cqa"]["labels"][g], writer
        )
        u = {k: groups[g][:, i, 0] for i, k in enumerate(METHODS)}
        require(
            abs(
                u["fixed6"].mean()
                - baseline["metrics"]["fixed6"]["by_forum"][g]["ndcg10"]
            )
            < 1e-10,
            "Fixed baseline changed",
        )
        diffs[g] = {k: u[a] - u[b] for k, (a, b) in PAIRS.items()}
    order_effects = {
        str(s): {
            k: float(np.mean([effects[g][str(s)][k] for g in GROUPS])) for k in PAIRS
        }
        for s in SEEDS
    }
    estimates = intervals(diffs, truth, reps)
    require(
        all(
            abs(order_effects[str(SEEDS[0])][k] - estimates[k]["delta"]) < EPS
            for k in PAIRS
        ),
        "Different primary order",
    )
    totals = {}
    for name in METHODS:
        rows = [d[name] for d in costs.values()]
        totals[name] = {
            k: sum(r[k] for r in rows)
            for k in (
                "pairs",
                "tokens",
                "changed_from_fixed",
                "interior",
                "at_zero",
                "at_effective_max",
                "in_debt",
                "excess",
            )
        }
        totals[name]["depths"] = np.array([r["depths"] for r in rows]).sum(0).tolist()
        totals[name]["predicted_vs_fixed"] = float(
            np.mean([r["predicted_vs_fixed"] for r in rows])
        )
    base = baseline["cost"]["fixed6"]
    require(
        base["reader_tokens"] == totals["fixed6"]["tokens"]
        and all(t["pairs"] == base["reader_calls"] for t in totals.values()),
        "Call ledger mismatch",
    )
    return dict(
        frozen=expected,
        reps=reps,
        pairs=PAIRS,
        common_front_pairs=base["front_calls"],
        common_front_tokens=base["front_tokens"],
        windows=sum((len(v) + WINDOW - 1) // WINDOW for v in truth.values()),
        metrics=dict(zip(METHODS, metrics_summary(groups), strict=True)),
        cost=totals,
        forums=costs,
        contrasts=estimates,
        alternate_orders=order_effects,
    ), buffer.getvalue()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--expected", required=True)
    p.add_argument("--folder", type=Path, default=DEFAULT)
    p.add_argument("--record", action="store_true")
    a = p.parse_args()
    obj, table = calculate(a.folder, a.expected)
    report = a.folder / "stream-metrics.json"
    details = a.folder / "stream.csv"
    if a.record:
        require(not report.exists() and not details.exists(), "Already recorded")
        write(report, obj)
        details.write_bytes(table.encode())
    else:
        require(
            near(obj, read(report)) and details.read_text(encoding="utf-8") == table,
            "Streaming results differ",
        )
    for name, row in obj["contrasts"].items():
        print(name, round(row["delta"], 6), [round(c, 6) for c in row["interval"]])
