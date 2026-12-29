"""Re-evaluate fixed and resolved bootstrap batches on matched, already recorded predictions."""

import argparse

import numpy as np

from . import batch_redraw as draws
from .decision import COUNTS
from .io import GROUPS, digest, read, require, write
from .replay import near
from .statistics_ir import measure

NAME = "redraw-results.json"


def outcomes(folder, data):
    manifest = read(folder / "frozen.json")
    judged = read(folder / "judgments.json.gz")
    require(
        read(folder / "decision-frozen.json")["frozen"]
        == judged["frozen"]
        == digest(folder / "frozen.json"),
        "Different query set or labels",
    )
    result = {}
    for g in GROUPS:
        key = f"rankings/{g}.json.gz"
        require(digest(folder / key) == manifest["files"][key], "Frozen order changed")
        rec = read(folder / key)
        indices = [rec["names"].index("fixed" + str(c)) for c in COUNTS]
        lookup = judged["cqa"]["labels"][g]
        require(list(rec["queries"]) == list(data[g]) == list(lookup), "Misaligned labels")
        result[g] = np.asarray(
            [
                [measure([row["ids"][j] for j in row["ranks"][i]], lookup[q])[0] for i in indices]
                for q, row in rec["queries"].items()
            ]
        )
    return result


def interval(values):
    return np.quantile(values, [0.025, 0.975]).tolist()


def distribution(values):
    return dict(mean=float(values.mean()), interval=interval(values), std=float(values.std(ddof=1)))


def compare(data, utility, sealed, *, verbose=False):
    """Observer is invoked only after the exact decision, without feeding anything back."""
    reps = sealed["reps"]
    groups = list(data)
    fixed = {g: np.empty(reps) for g in groups}
    resolved = {g: np.empty(reps) for g in groups}
    original = {}
    for g, rows in data.items():
        n = len(rows)
        v = utility[g]
        require(
            v.shape == (n, 5) and np.isfinite(v).all() and 0 <= v.min() <= v.max() <= 1.0000001,
            "Bad payoff",
        )
        choices = draws.evidence(rows)[1]
        original[g] = float((v[np.arange(n), choices] - v[:, 2]).mean())

    def observe(g, i, sample, copied, solved):
        y = utility[g]
        ref = y[sample, 2]
        fixed[g][i] = np.mean(y[sample, copied] - ref)
        resolved[g][i] = np.mean(y[sample, solved] - ref)

    require(
        draws.analyze(data, reps, observe=observe, verbose=verbose) == sealed,
        "Redrawn actions differ from the blind run",
    )
    before = np.mean(list(fixed.values()), axis=0)
    after = np.mean(list(resolved.values()), axis=0)
    return dict(
        point=float(np.mean(list(original.values()))),
        copied=distribution(before),
        reallocated=distribution(after),
        paired_change=distribution(after - before),
        by_forum={
            g: dict(
                point=original[g],
                copied=distribution(fixed[g]),
                reallocated=distribution(resolved[g]),
            )
            for g in groups
        },
    )


def result(folder):
    data = draws.load(folder)
    sealed = read(folder / draws.FILE)
    audit = draws.check(sealed)
    records = compare(data, outcomes(folder, data), sealed["decisions"], verbose=True)
    fixed = read(folder / "decision-metrics.json")
    ref = fixed["contrasts"]["primary"]
    require(
        fixed["frozen"] == draws.PIN
        and fixed["reps"] == draws.REPS
        and fixed["pairs"]["primary"] == ["decision_dp", "fixed6"],
        "Different primary",
    )
    np.testing.assert_allclose(records["point"], ref["delta"], atol=1e-12, rtol=0)
    np.testing.assert_allclose(records["copied"]["interval"], ref["interval"], atol=1e-12, rtol=0)
    return dict(blind=digest(folder / draws.FILE), resampling=audit, effects=records)


if __name__ == "__main__":
    from pathlib import Path

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=draws.BASE)
    p.add_argument("--record", action="store_true")
    args = p.parse_args()
    target = args.folder / NAME
    if args.record:
        require(not target.exists(), "Already scored")
    report = result(args.folder)
    if args.record:
        write(target, report)
    else:
        require(near(report, read(target)), "Budget sensitivity changed")
    print({k: v for k, v in report["effects"].items() if k != "by_forum"})
