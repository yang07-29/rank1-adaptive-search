"""Count corrected and lost NevIR pairs twice, once per run and once per unique question pair."""

import argparse
from pathlib import Path

from matplotlib.lines import Line2D

from .contrast_data import PUBLIC
from .figure_style import AXIS, BLUE, GRID, INK, MUTED, RUST, save, sheet, source
from .io import REPO, read, require
from .pair_review import STATES, evaluate

NAMES = (
    ("primary", "Step vs. gradient projection"),
    ("guard", "Checked write vs. step projection"),
)
ITEMS = ("Same document", "Reversed", "Tied")
COLUMNS = ("comparison", "unit", "transition", "gains", "losses", "net")


def collect(root):
    raw = read(root / PUBLIC / "pair-transitions.json")
    audit, _, _ = evaluate(root)
    require(raw == audit and raw["states"] == list(STATES), "Inconsistent error states")
    for key, _ in NAMES:
        t = raw["transitions"][key]
        m = t["pooled"]
        require(sum(map(sum, m)) == 3 * t["test_pairs"] == 4149, "Invalid number of runs")
        bins = t["histogram"]
        rows = []
        for i, name in enumerate(ITEMS, 1):
            rows.append((key, "pair x seed", name, m[i][0], m[0][i], m[i][0] - m[0][i]))
        for i in (1, 2, 3):
            a, b = bins[3 + i], bins[3 - i]
            rows.append((key, "pair", i, a, b, i * (a - b)))
        require(
            sum(r[-1] for r in rows[:3])
            == sum(r[-1] for r in rows[3:])
            == t["gains"] - t["losses"],
            "Different net change",
        )
        yield from rows
        yield key, "pair", 0, "", "", 0, bins[3]


def draw(dest, data):
    tables = [[r for r in data if r[0] == k] for k, _ in NAMES]
    with sheet(115) as fig:

        def txt(x, y, message, size=7.65, ink=INK, bold=False, align="left"):
            fig.text(
                x,
                y,
                message,
                fontsize=size,
                fontweight="bold" if bold else "normal",
                color=ink,
                ha=align,
                va="center",
            )

        def line(x, y, end, stop, w=0.5, ink=GRID):
            fig.add_artist(
                Line2D(
                    [x, end],
                    [y, stop],
                    linewidth=w,
                    solid_capstyle="butt",
                    color=ink,
                    transform=fig.transFigure,
                )
            )

        def magnitude(j, start, names, h):
            extent = max(1, max(max(t[3:5]) for rows in tables for t in rows[j : j + 3]))
            for x0, rows in zip((0.46, 0.802), tables, strict=True):
                line(x0, start + 0.027, x0, start - 2 * h - 0.027, 0.6, AXIS)
                for sign, label, color in [(-1, "Lost", RUST), (1, "Gained", BLUE)]:
                    txt(x0 + sign * 0.091, start + 0.06, label, 7.5, color, True, "center")
                for i, item in enumerate(rows[j : j + 3]):
                    y = start - h * i
                    if x0 == 0.46:
                        txt(0.03, y, names[i], 8)
                    for sign, v, color in [(-1, item[4], RUST), (1, item[3], BLUE)]:
                        edge = x0 + sign * 0.095 * v / extent
                        if v:
                            line(x0, y, edge, y, 6.5, color)
                        txt(
                            edge + sign * 0.009,
                            y,
                            f"{v:,}",
                            7.45,
                            color if v else MUTED,
                            False,
                            "left" if sign > 0 else "right",
                        )

        for x, (_, title), rows in zip((0.46, 0.802), NAMES, tables, strict=True):
            txt(x, 0.947, title, 8.7, INK, True, "center")
            net = sum(t[-1] for t in rows[:3])
            txt(x, 0.894, f"Net    {net:+,} / 4,149".replace("-", "−"), 7.9, MUTED, False, "center")
            txt(x, 0.174, f"No net change    {rows[6][-1]:,} / 1,383", 7.45, MUTED, False, "center")
        line(0.028, 0.848, 0.974, 0.848, 0.62, AXIS)
        txt(0.03, 0.79, "a   Error type", 8.8, INK, True)
        magnitude(0, 0.73, ITEMS, 0.074)
        line(0.028, 0.52, 0.974, 0.52, 0.52)
        txt(0.03, 0.464, "b   Change in wins", 8.8, INK, True)
        magnitude(3, 0.404, ("One run", "Two runs", "Three runs"), 0.073)
        line(0.028, 0.131, 0.974, 0.131, 0.62, AXIS)
        txt(
            0.03,
            0.086,
            "a   The same pair can change status in three runs. Only transitions into or out of two correct answers count.",
            7.35,
            MUTED,
        )
        txt(
            0.03,
            0.043,
            "b   Each pair counts once. Opposite changes can cancel. Bar scales match across columns within each panel.",
            7.35,
            MUTED,
        )
        save(fig, dest / "paired-changes")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=REPO / "docs/figures")
    args = p.parse_args()
    data = list(collect(REPO))
    source(
        args.out / "paired-changes.csv",
        (*COLUMNS, "neutral"),
        [(*r, "") if len(r) == 6 else r for r in data],
    )
    draw(args.out, data)
