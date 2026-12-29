"""Two independent views of the five-depth solver. Uses only the pre-judgment record."""

import argparse
from pathlib import Path
from statistics import median

from matplotlib.lines import Line2D

from .batch_redraw import BASE, FILE, check
from .figure_style import BLUE, GRID, INK, MUTED, RUST, save, sheet, source
from .io import read, require


def collect(folder):
    log = read(folder / FILE)
    summary = check(log)
    rows = []
    for g, rec in log["decisions"]["groups"].items():
        gap = rec["original"]["gap"]
        for i, (a, b) in enumerate(log["benchmark"]["paired_ns"][g]):
            rows.append([g, rec["n"], gap, i + 1, a / 1e6, b / 1e6])
    require(len(rows) == 120 and summary["batches"] == 120000, "Missing timing or redraws")
    return rows, summary


def draw(dest, rows, summary):
    with sheet(100) as fig:

        def txt(x, y, s, size=7.5, color=INK, b=False, ha="left"):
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

        def line(x0, x1, y0, y1, width=0.55, color=GRID, z=1):
            fig.add_artist(
                Line2D(
                    [x0, x1],
                    [y0, y1],
                    lw=width,
                    color=color,
                    transform=fig.transFigure,
                    zorder=z,
                    solid_capstyle="butt",
                )
            )

        def title(x, letter, s):
            txt(x, 0.945, letter, 9.3, INK, True)
            txt(x + 0.028, 0.945, s, 8.4, INK, True)

        title(0.021, "a", "CPU allocation time per forum")
        title(0.607, "b", "Repaired rows per redraw")
        ax = fig.add_axes([0.099, 0.308, 0.447, 0.529])
        ax.set_yscale("log")
        ax.set_yticks(
            [0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200],
            ["0.2", "0.5", "1", "2", "5", "10", "20", "50", "100", "200"],
        )
        ax.minorticks_off()
        ax.set_ylim(0.172, 230)
        ax.set_xlim(300, 3000)
        ax.set_xticks([500, 1000, 1500, 2000, 2500, 3000])
        ax.grid(axis="y", lw=0.45, color=GRID)
        ax.set_xlabel("Queries in the original forum batch", labelpad=4)
        ax.set_ylabel("Time (ms, logarithmic)", labelpad=3)
        for k, c, m in [(4, INK, "s"), (5, BLUE, "o")]:
            for forum, n, gap in sorted({tuple(r[:3]) for r in rows}):
                vals = [r[k] for r in rows if r[0] == forum]
                mid = median(vals)
                ax.errorbar(
                    n,
                    mid,
                    yerr=[[mid - min(vals)], [max(vals) - mid]],
                    color=c,
                    linestyle="none",
                    marker=m,
                    markersize=3.9,
                    mfc=c if k == 4 or gap else "white",
                    markeredgewidth=0.85,
                    lw=0.8,
                    capsize=1.6,
                    zorder=3,
                )
        ax.text(1730, 35, "Full DP", fontsize=7.7, color=INK, weight="bold")
        ax.text(1670, 1.43, "Price + repair", fontsize=7.55, color=BLUE, weight="bold")
        ax.text(1440, 0.42, "Price only", fontsize=7.55, color=BLUE)
        hist = summary["repair_histogram"]
        require(sum(hist) == 120000 and len(hist) == 8, "Bad repair histogram")
        txt(0.61, 0.85, "Rows", 7.1, MUTED)
        txt(0.698, 0.85, "Number of batches", 7.1, MUTED)
        for i, v in enumerate(hist):
            y = 0.784 - 0.0705 * i
            txt(0.632, y, str(i), 7.6, INK, False, "center")
            if v:
                line(0.700, 0.700 + 0.184 * v / max(hist), y, y, 5, BLUE if i else RUST, 2)
            txt(0.974, y, format(v, ","), 7.6, INK, i == 0, "right")
        txt(0.61, 0.218, "All 120,000 batches spend exactly 6N.", 7.3, MUTED)
        line(0.022, 0.978, 0.165, 0.165)
        a, b = summary["median_sweep_ms"]
        txt(
            0.023,
            0.116,
            f"Across 12 forums the median CPU time fell from {a:.2f} ms to {b:.2f} ms, including fresh setup for each solver.",
            7.4,
            INK,
        )
        txt(
            0.023,
            0.071,
            "Points show medians of 10 runs with ranges. Open circles need no repair. Times exclude retrieval and neural inference.",
            7.25,
            MUTED,
        )
        txt(
            0.023,
            0.031,
            "Panel b counts edits from the price plan within each resampled batch, before comparison to the original allocation.",
            7.25,
            MUTED,
        )
        save(fig, dest / "budget-solver")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=BASE.parents[1] / "docs" / "figures")
    out = p.parse_args().out
    records, totals = collect(BASE)
    source(
        out / "solver-clocks.csv",
        ("forum", "queries", "residual_units", "round", "dense_ms", "bounded_ms"),
        records,
    )
    source(out / "solver-repairs.csv", ("edits", "draws"), enumerate(totals["repair_histogram"]))
    draw(out, records, totals)
