"""Resample requests and solve each new budget exactly, without reading any judgments."""

import argparse
import hashlib
from pathlib import Path
import platform
from statistics import median
from time import perf_counter_ns

import numpy as np

from . import bounded, decision
from .io import REPO, GROUPS, read, require, digest, write

PIN = "4e38cfdc82a4f48378146e7cdeb969471478d1828bd331fa3d9f4c08d3dfb20d"
BASE = REPO / "reports" / "25-fields"
REPS, SEED = 10_000, 42
KEY = "decision-allocation.json.gz"
FILE = "redraw-plan.json"


def load(folder):
    manifest = folder / "decision-frozen.json"
    require(
        digest(manifest) == PIN and digest(folder / KEY) == read(manifest)["files"][KEY],
        "Wrong prediction matrix",
    )
    data = read(folder / KEY)
    require(tuple(data) == tuple(GROUPS), "Community order changed")
    return data


def evidence(data):
    require(list(data) == sorted(data), "Tie order must follow the query id")
    values = np.array([v["values"]["decision"] for v in data.values()])
    actions = np.array([decision.COUNTS.index(v["counts"]["decision_dp"]) for v in data.values()])
    return values, actions


def resample(values, rng, reps):
    """Draw in the same stream order as statistics_ir.grouped_bootstrap."""
    n = len(values)
    bank = bounded.Bank(values)
    for start in range(0, reps, 256):
        sampled = rng.integers(n, size=(min(256, reps - start), n))
        sampled.sort(axis=1)
        for idx in sampled:
            chosen, log = bank.plan(idx)
            yield idx, chosen, log


def analyze(data, reps=REPS, *, observe=None, verbose=False):
    require(reps > 0, "No draws")
    rng = np.random.default_rng(SEED)
    summary = {}
    for g, rows in data.items():
        values, old = evidence(rows)
        n = len(values)
        dense = decision.exact(values)
        ref, initial = bounded.Bank(values).plan()
        require(
            dense == (2 + 2 * ref).tolist() and np.array_equal(old, ref), "Changed original plan"
        )
        changes = np.empty(reps, dtype=np.int64)
        spend = np.empty_like(changes)
        gaps = np.empty_like(changes)
        widths = np.empty_like(changes)
        edits = np.empty_like(changes)
        draws = hashlib.sha256()
        for i, (idx, actions, log) in enumerate(resample(values, rng, reps)):
            require(
                actions.shape == (n,)
                and int(actions.sum()) == 2 * n
                and actions.min() >= 0
                and actions.max() <= 4,
                "Budget violation",
            )
            if not i:
                require(
                    decision.exact(values[idx]) == (actions * 2 + 2).tolist(),
                    "First redraw mismatch",
                )
            draws.update(idx.astype("<u4").tobytes())
            draws.update(actions.astype("u1").tobytes())
            copied = old[idx]
            spend[i] = int(2 * copied.sum() - 4 * n)
            changes[i] = int(np.count_nonzero(copied != actions))
            gaps[i], widths[i], edits[i] = log["gap"], log["core"], log["edits"]
            if observe is not None:
                observe(g, i, idx, copied, actions)
        summary[g] = dict(
            n=n,
            original=initial,
            fixed_under=int((spend < 0).sum()),
            fixed_over=int((spend > 0).sum()),
            fixed_balanced=int((spend == 0).sum()),
            copied_min_difference=int(spend.min()),
            copied_max_difference=int(spend.max()),
            copied_absolute_pairs=int(np.abs(spend).sum()),
            reallocated_pairs=int(n * 6 * reps),
            changed_instances=int(changes.sum()),
            most_changed=int(changes.max()),
            core_largest=int(widths.max()),
            anchors_by_shortfall=np.bincount(gaps, minlength=4).tolist(),
            repairs_by_rows=np.bincount(edits, minlength=8).tolist(),
            actions_sha256=draws.hexdigest(),
        )
        if verbose:
            print(
                g,
                "redrawn",
                reps,
                "changed",
                int(changes.sum()),
                "max repair",
                int(edits.max()),
                flush=True,
            )
    return dict(
        predictions=PIN,
        reps=reps,
        seed=SEED,
        source={
            k: digest(Path(__file__).with_name(k + ".py"))
            for k in ("decision", "bounded", "batch_redraw")
        },
        groups=summary,
    )


def benchmark(data, rounds=10):
    """Warm up both paths. Time fresh construction, solving and list conversion."""
    require(rounds >= 2 and not rounds % 2, "Use complete pairs")
    solvers = (decision.exact, bounded.exact)
    times = {}
    for g, rows in data.items():
        values, expected = evidence(rows)
        answer = (expected * 2 + 2).tolist()
        for fn in solvers:
            require(fn(values) == answer, "Warmup mismatch")
        clocks = []
        for k in range(rounds):
            tests = [None, None]
            for arm in (0, 1) if not k % 2 else (1, 0):
                t = perf_counter_ns()
                output = solvers[arm](values)
                tests[arm] = perf_counter_ns() - t
                require(output == answer, "Solver disagreement")
            clocks.append(tests)
        times[g] = clocks
    return dict(
        numpy=np.__version__,
        python=platform.python_version(),
        platform=platform.machine(),
        rounds=rounds,
        order=["dense", "bounded"],
        paired_ns=times,
    )


def check(study):
    plan, clock = study["decisions"], study["benchmark"]
    require(
        plan["predictions"] == PIN
        and tuple(plan["groups"]) == tuple(GROUPS)
        and plan["reps"] == REPS
        and plan["seed"] == SEED,
        "Protocol changed",
    )
    groups = plan["groups"]
    total = sum(x["n"] for x in groups.values())
    require(
        total == 12497
        and clock["order"] == ["dense", "bounded"]
        and clock["rounds"] == 10
        and list(clock["paired_ns"]) == list(groups),
        "Lost sample",
    )
    for g, row in groups.items():
        require(
            row["fixed_under"] + row["fixed_over"] + row["fixed_balanced"] == REPS
            and row["reallocated_pairs"] == 6 * REPS * row["n"]
            and 0 <= row["changed_instances"] <= REPS * row["n"]
            and row["core_largest"] <= bounded.MAX_CORE
            and len(row["anchors_by_shortfall"]) == 4
            and sum(row["anchors_by_shortfall"]) == REPS
            and len(row["repairs_by_rows"]) == 8
            and sum(row["repairs_by_rows"]) == REPS
            and row["repairs_by_rows"][0] == row["anchors_by_shortfall"][0],
            "Redraw accounting",
        )
        pairs = np.array(clock["paired_ns"][g])
        require(pairs.shape == (10, 2) and (pairs > 0).all(), "Invalid clocks")
    pairs = np.array(list(clock["paired_ns"].values()))
    totals = pairs.sum(axis=0) / 1e6
    return dict(
        batches=REPS * len(groups),
        replicated_queries=total * REPS,
        recomputed_pairs=6 * total * REPS,
        **{
            k: sum(r[k] for r in groups.values())
            for k in (
                "changed_instances",
                "fixed_under",
                "fixed_over",
                "fixed_balanced",
                "copied_absolute_pairs",
            )
        },
        gap_histogram=np.sum([r["anchors_by_shortfall"] for r in groups.values()], axis=0).tolist(),
        repair_histogram=np.sum([r["repairs_by_rows"] for r in groups.values()], axis=0).tolist(),
        max_core=max(r["core_largest"] for r in groups.values()),
        median_sweep_ms=np.median(totals, axis=0).tolist(),
        median_paired_ratio=float(median(totals[:, 0] / totals[:, 1])),
        faster_pairs=int((pairs[:, :, 1] < pairs[:, :, 0]).sum()),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=BASE)
    p.add_argument("--record", action="store_true")
    p.add_argument("--summary", action="store_true")
    args = p.parse_args()
    data = load(args.folder)
    target = args.folder / FILE
    if args.record:
        require(not args.summary and not target.exists(), "Refusing to overwrite or skip planning")
        study = dict(benchmark=benchmark(data), decisions=analyze(data, verbose=True))
        check(study)
        write(target, study)
    else:
        study = read(target)
        if not args.summary:
            require(
                analyze(data, verbose=True) == study["decisions"],
                "A draw, action or solver changed",
            )
    print(check(study))


if __name__ == "__main__":
    main()
