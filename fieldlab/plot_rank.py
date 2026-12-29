"""Show one real allocation, then distinguish local reconstruction from retrieval quality."""

import argparse
from math import ceil, floor, log10
from pathlib import Path
import re
from statistics import fmean

from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from . import across
from .figure_style import INK, BLUE, GRID, AXIS, MUTED, RUST, sheet, source, save
from .io import REPO, digest, read, require
from .rank_math import SEEDS, MODES, PARAMETERS, make_plan, stats

FAMILIES = ("q", "k", "v", "o", "gate", "up", "down")
METHODS = {
    "weight": "Weight SVD · rank 4",
    "weightalloc": "Weight SVD · layerwise",
    "response": "Response · rank 4",
    "responsealloc": "Response · layerwise",
    "across": "Response · joint budget",
    "fit": "Trained at rank 4",
    "original": "Original rank 8",
}
SHADES = ("#F3F6F8", "#E1EBF2", "#C7DCE9", "#A4C8DE", "#75ACC8", "#417F9F", "#23648A", "#103A5A")


def calibration(folder):
    log = read(folder / "rank-calibration.json.gz")
    models = read(folder / "rank-models.json.gz") | read(folder / "across-models.json.gz")
    rows, decisions, errors = [], {}, {}
    for s in SEEDS:
        data = log[str(s)]
        require(
            data["calibration_prompts"] == 512 and data["diagnostic_prompts"] == 128,
            "Calibration split",
        )
        for mode in (*MODES, "across"):
            joint = mode == "across"
            plan = across.plan(data)["ranks"] if joint else make_plan(data["evidence"], mode)
            model = models[f"{mode}-{s}"]["adapter"]
            size = sum(rank * data["dimensions"][key] for key, rank in plan.items())
            require(
                plan == model["ranks"] and size == model["parameters"] == PARAMETERS,
                "Incorrect rank plan",
            )
            residual = (
                across.error(data, plan, "check")
                if joint
                else stats(data["evidence"], mode, plan)["check_residual"]
            )
            require(0 <= residual <= 1, "Wrong relative error")
            errors[mode, s] = 100 * residual
            for name, rank in plan.items():
                layer = int(re.search(r"(?:^|\.)layers\.(\d+)\.", name)[1])
                family = name.rsplit(".", 1)[1].removesuffix("_proj")
                require(family in FAMILIES and 0 <= layer < 28 and 1 <= rank <= 8, "Bad projection")
                key = (s, mode, family, layer)
                require(key not in decisions, "Repeated layer")
                decisions[key] = rank
                rows.append([*key, rank, data["dimensions"][name]])
            if joint:
                require(residual == model["certificate"]["check"], "Wrong diagnostic share")
                continue
            for family in FAMILIES:
                require(
                    sum(decisions[s, mode, family, j] for j in range(28)) == 112,
                    "Wrong family budget",
                )
    example = [[decisions[42, "across", a, j] for j in range(28)] for a in FAMILIES]
    return example, errors, rows


def collect(folder):
    example, errors, rows = calibration(folder)
    result = read(folder / "rank-results.json")
    require(
        result["expected"]
        == digest(folder / "rank-frozen.json")
        == read(folder.parent / "prediction-pins.json")["rank"]["sha256"]
        and result["n"] == 12497,
        "Wrong score archive",
    )
    extra = read(folder / "across-results.json")
    require(
        extra["expected"]
        == digest(folder / "across-frozen.json")
        == read(folder.parent / "prediction-pins.json")["across"]["sha256"]
        and result["n"] == extra["n"],
        "Wrong joint allocation archive",
    )
    macro = result["macro"].copy()
    for key, value in extra["macro"].items():
        if key in macro:
            require(abs(macro[key] - value) < 1e-11, "Common reference changed")
        else:
            macro[key] = value
    joint_models = read(folder / "across-models.json.gz")
    score = []
    for mode in METHODS:
        for seed in SEEDS:
            key = f"{mode}-{seed}"
            count = PARAMETERS * (2 if mode == "original" else 1)
            model_key = f"masked-{seed}" if mode == "original" else key
            model = (
                joint_models[key]["adapter"] if mode == "across" else result["models"][model_key]
            )
            require(model["parameters"] == count, "Parameter mismatch")
            score.append((mode, seed, count, errors.get((mode, seed)), macro[key]))
        require(
            abs(macro[mode] - fmean(macro[f"{mode}-{s}"] for s in SEEDS)) < 1e-11, "Seed average"
        )
    return example, rows, score


def range_ticks(x, zero=False):
    lo, hi = min(x), max(x)
    if zero:
        lo = 0
    raw = max(hi - lo, 1e-5) / 3.1
    unit = 10 ** floor(log10(raw))
    h = next(k * unit for k in (1, 1.25, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10) if k * unit >= raw)
    a, b = floor(lo / h), ceil(hi / h)
    if a == b:
        b += 1
    return [j * h for j in range(a, b + 1)]


def draw(dest, grid, measurements):
    with sheet(134) as fig:

        def txt(x, y, text, pt=7.8, color=INK, b=False, ha="left"):
            fig.text(
                x,
                y,
                text,
                ha=ha,
                va="center",
                size=pt,
                color=color,
                weight="bold" if b else "normal",
            )

        def stroke(x0, x1, y0, y1, weight=0.55, color=GRID, z=1):
            fig.add_artist(
                Line2D(
                    [x0, x1], [y0, y1], lw=weight, color=color, transform=fig.transFigure, zorder=z
                )
            )

        def heading(x, y, letter, title):
            txt(x, y, letter, 9.5, INK, True)
            txt(x + 0.027, y, title, 8.35, INK, True)

        heading(0.021, 0.957, "a", "Retained rank by transformer block")
        txt(0.974, 0.957, "Joint budget   /   seed 42", 7.6, MUTED, False, "right")
        dx = 0.836 / 28
        x0 = 0.093
        y0 = 0.868
        dy = 0.043
        for i, family in enumerate(FAMILIES):
            cy = y0 - dy * i
            if i == 0:
                txt(0.975, 0.913, "Sum", 6.7, MUTED, True, "right")
            txt(0.975, cy, str(sum(grid[i])), 7.15, INK, True, "right")
            txt(0.078, cy, family.upper() if i < 4 else family, 7.6, INK, False, "right")
            for j, v in enumerate(grid[i]):
                x = x0 + dx * j
                fig.add_artist(
                    Rectangle(
                        (x, cy - dy * 0.475),
                        dx * 0.94,
                        dy * 0.95,
                        facecolor=SHADES[v - 1],
                        edgecolor="none",
                        transform=fig.transFigure,
                        zorder=-1,
                    )
                )
                txt(x + dx * 0.47, cy, str(v), 6.95, "#ffffff" if v >= 6 else INK, False, "center")
                if i == 0:
                    txt(x + dx * 0.47, 0.913, str(j), 6.65, MUTED, False, "center")
        txt(
            0.021,
            0.553,
            "Layerwise plans fix each row sum at 112. Joint allocation varies the row sums at the same cost of 4,616,192 parameters.",
            7.35,
            MUTED,
        )
        stroke(0.022, 0.977, 0.518, 0.518, 0.6, AXIS)
        heading(0.021, 0.468, "b", "Held-out response error (%)")
        heading(0.638, 0.468, "c", "Forum nDCG@10")
        for j, (key, title) in enumerate(METHODS.items()):
            txt(0.024, 0.366 - j * 0.041, title, 7.5, INK, key == "across")
        for pos, (start, end, below, color) in enumerate(
            ((0.286, 0.495, 0.585, BLUE), (0.66, 0.878, 0.974, RUST))
        ):
            data = [
                [r[3 + pos] for r in measurements if r[0] == mode and r[3 + pos] is not None]
                for mode in METHODS
            ]
            ticks = range_ticks([x for row in data for x in row], zero=pos == 0)

            def X(x):
                return start + (end - start) * (x - ticks[0]) / (ticks[-1] - ticks[0])

            for t in ticks:
                txt(X(t), 0.413, f"{t:.5f}".rstrip("0").rstrip("."), 6.7, MUTED, False, "center")
                stroke(X(t), X(t), 0.104, 0.388, 0.4, GRID)
            txt(below, 0.413, "Mean", 7.05, MUTED, False, "right")
            for j, vals in enumerate(data):
                y = 0.366 - j * 0.041
                if not vals:
                    txt(below, y, "—", 7.45, MUTED, False, "right")
                    continue
                mid = fmean(vals)
                stroke(X(min(vals)), X(max(vals)), y, y, 1.1, color, 2)
                for x in [min(vals), max(vals)]:
                    stroke(X(x), X(x), y - 0.009, y + 0.009, 0.9, color, 2)
                fig.add_artist(
                    Line2D(
                        [X(mid)],
                        [y],
                        ls="none",
                        marker="o" if not pos else "s",
                        markersize=4.3,
                        mec=color,
                        mfc=color if not pos else "white",
                        mew=1,
                        transform=fig.transFigure,
                        zorder=3,
                    )
                )
                txt(below, y, f"{mid:.2f}" if not pos else f"{mid:.5f}", 7.35, INK, j == 4, "right")
        stroke(0.021, 0.977, 0.2225, 0.2225, 0.52, AXIS)
        txt(
            0.023,
            0.072,
            "Points show the mean across three training seeds. Bars extend from the smallest to the largest seed value.",
            7.35,
            MUTED,
        )
        txt(
            0.023,
            0.033,
            "Errors measure local projection residuals on 128 prompts. Ranking uses 12,497 held-out questions and the same ten titles.",
            7.35,
            MUTED,
        )
        save(fig, dest / "lora-ranks")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=REPO / "docs" / "figures")
    out = p.parse_args().out
    grid, rows, measures = collect(REPO / "reports" / "25-fields")
    source(
        out / "rank-allocation.csv",
        ("seed", "method", "family", "block", "rank", "params_per_rank"),
        rows,
    )
    source(
        out / "rank-outcomes.csv",
        ("method", "seed", "parameters", "residual_percent", "macro_ndcg10"),
        measures,
    )
    draw(out, grid, measures)
