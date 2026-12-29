"""Paired intervals and the actual update ledger for the fixed continual-learning experiment."""

import argparse
from math import ceil, floor, log10, isclose, isfinite
from pathlib import Path

from matplotlib.lines import Line2D

from .contrast_data import SEEDS
from .figure_style import INK, BLUE, GRID, AXIS, MUTED, RUST, sheet, source, save, number
from .io import REPO, digest, read, require

ORDER = (
    "primary",
    "hard_mean",
    "step_hard",
    "step_mix",
    "mean_parent",
    "hard_parent",
    "mix_parent",
    "grad_parent",
    "step_parent",
)
FIELDS = ("steps", "moving", "conflicts", "proposals_up", "feasible_grad_but_up", "stored_up")


def collect(folder):
    data = read(folder / "metrics.json")
    expected = read(folder.parent / "prediction-pins.json")["contrast"]["sha256"]
    require(
        digest(folder / "frozen.json") == expected == read(folder / "judgments.json.gz")["frozen"]
        and data["pairs"] == 1383
        and set(data["contrasts"]) == set(ORDER),
        "Unrecognized experiment",
    )
    rows, profiles = [], []
    for name in ORDER:
        x = data["contrasts"][name]
        u, v = x["pair"]
        require(
            (u, v) == ("step", "grad") if name == "primary" else name == f"{u}_{v}",
            "Contrast order",
        )
        row = [name, u, v]
        for metric, group in (("both", "paired"), ("forum", "forum")):
            delta = x[group + "_delta"]
            low, high = x[group + "_interval"]
            ref = data["arm_means"][u][metric] - data["arm_means"][v][metric]
            require(
                all(isfinite(k) and -1 <= k <= 1 for k in (delta, low, high))
                and low <= high
                and isclose(delta, ref, abs_tol=1e-12),
                "Invalid difference",
            )
            row.extend([delta, low, high])
        rows.append(row)
    require(data["passes_primary"] == (rows[0][4] > -0.01 and rows[0][7] > 0), "Primary decision")
    for method in ("grad", "step"):
        for seed in SEEDS:
            rec = data["trajectories"][f"{method}-{seed}"]
            require(
                120 == rec["steps"] >= rec["moving"] > 0
                and rec["moving"] >= rec["proposals_up"] >= rec["feasible_grad_but_up"] >= 0
                and 0 <= rec["stored_up"] <= rec["moving"],
                "Unexpected ledger",
            )
            profiles.append([method, seed] + [rec[k] for k in FIELDS])
    return rows, profiles


def span(values):
    maxabs = max(max(abs(x) for x in values), 1e-5)
    unit = 10 ** floor(log10(maxabs / 2))
    step = next(
        k * unit for k in (1, 1.25, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10) if 2 * k * unit >= maxabs
    )
    return step, max(1, ceil(-log10(step)) + 1)


def draw(dest, rows, profiles):
    with sheet(128) as fig:

        def txt(x, y, s, size=7.6, color=INK, b=False, ha="left"):
            fig.text(
                x,
                y,
                s,
                ha=ha,
                va="center",
                size=size,
                color=color,
                weight="bold" if b else "normal",
            )

        def line(x0, x1, y0, y1, width=0.5, color=GRID, z=1, ls="-"):
            fig.add_artist(
                Line2D(
                    [x0, x1],
                    [y0, y1],
                    lw=width,
                    color=color,
                    ls=ls,
                    transform=fig.transFigure,
                    zorder=z,
                )
            )

        def rule(y):
            line(0.022, 0.979, y, y, 0.55, AXIS)

        def heading(y, letter, s):
            txt(0.022, y, letter, 9.4, INK, True)
            txt(0.051, y, s, 8.35, INK, True)

        heading(0.953, "a", "Continued training on two-question pairs")
        txt(0.978, 0.953, "Point estimate and paired 95% interval", 7.4, MUTED, False, "right")
        txt(0.023, 0.883, "Difference", 7.7, INK, True)
        txt(0.023, 0.832, "First minus second", 7.0, MUTED)
        ys = [
            0.772 - j * 0.044 - (0.016 if j >= 1 else 0) - (0.016 if j >= 4 else 0)
            for j in range(len(rows))
        ]
        for j, (r, y) in enumerate(zip(rows, ys, strict=True)):
            txt(0.023, y, f"{r[1]} − {r[2]}", 7.7, INK, j == 0)
        for j in [0, 3]:
            line(0.023, 0.979, (ys[j] + ys[j + 1]) / 2, (ys[j] + ys[j + 1]) / 2)
        for i, (left, right, end, title, factor, color) in enumerate(
            (
                (0.235, 0.468, 0.559, "NevIR   /   paired accuracy (pp)", 100, BLUE),
                (0.622, 0.858, 0.978, "Forums   /   nDCG@10", 1, RUST),
            )
        ):
            txt(left, 0.883, title, 7.75, INK, True)
            group = [[x * factor for x in r[3 + 3 * i : 6 + 3 * i]] for r in rows]
            step, n = span([x for r in group for x in r])

            def X(val):
                return (left + right) / 2 + val * (right - left) / (4 * step)

            for m in (-2, -1, 0, 1, 2):
                if n <= 3 or m % 2 == 0:
                    pos = X(m * step)
                    label = f"{m * step:.{n}f}".rstrip("0").rstrip(".").replace("-", "−")
                    txt(pos, 0.832, label, 6.85, MUTED, False, "center")
                    line(
                        pos,
                        pos,
                        ys[-1] - 0.021,
                        0.798,
                        0.7 if not m else 0.45,
                        AXIS if not m else GRID,
                    )
            txt(end, 0.832, "Mean", 7.0, MUTED, False, "right")
            for j, ((val, low, high), y) in enumerate(zip(group, ys, strict=True)):
                line(X(low), X(high), y, y, 1.75 if not j else 1, color, 2)
                for pos in (X(low), X(high)):
                    line(pos, pos, y - 0.007, y + 0.007, 0.88, color, 2)
                fig.add_artist(
                    Line2D(
                        [X(val)],
                        [y],
                        ls="none",
                        marker="o" if not i else "s",
                        markersize=4.7 if not j else 4,
                        mec=color,
                        mfc=color if not j else "white",
                        mew=1,
                        transform=fig.transFigure,
                        zorder=3,
                    )
                )
                txt(end, y, number(val, 2 if i == 0 else 5), 7.45, INK, not j, "right")
        rule(0.343)
        heading(0.298, "b", "First-order replay loss along the update")
        txt(0.978, 0.298, "Counts over three runs of 120 steps each", 7.4, MUTED, False, "right")
        txt(0.023, 0.245, "Method", 7.4, MUTED)
        positions = (0.28, 0.506, 0.744, 0.978)
        for x, s in zip(
            positions,
            ("Nonzero steps", "Gradient conflicts", "Uphill proposals", "Uphill after storage"),
            strict=True,
        ):
            txt(x, 0.245, s, 7.4, MUTED, False, "right")
        for k, method in enumerate(("grad", "step")):
            y = 0.197 - 0.045 * k
            txt(0.023, y, method, 7.6, INK, True)
            for x, key in zip(
                positions, ("moving", "conflicts", "proposals_up", "stored_up"), strict=True
            ):
                val = sum(r[2 + FIELDS.index(key)] for r in profiles if r[0] == method)
                txt(x, y, str(val), 7.7, INK, key == "stored_up", "right")
        rule(0.115)
        txt(
            0.023,
            0.077,
            "The first row is the planned comparison. Resample 1,383 pairs by shared document and 1,536 queries within forum.",
            7.2,
            MUTED,
        )
        txt(
            0.023,
            0.036,
            "Uphill means above the positive tolerance. Counts describe local linear terms, not forgetting on held-out items.",
            7.2,
            MUTED,
        )
        save(fig, dest / "continual-learning")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=REPO / "docs" / "figures")
    out = p.parse_args().out
    rows, profiles = collect(REPO / "reports" / "27-contrast")
    source(
        out / "continual-paired.csv",
        (
            "key",
            "first",
            "second",
            "accuracy_diff",
            "accuracy_low",
            "accuracy_high",
            "ndcg_diff",
            "ndcg_low",
            "ndcg_high",
        ),
        rows,
    )
    source(out / "continual-steps.csv", ("method", "seed", *FIELDS), profiles)
    draw(out, rows, profiles)
