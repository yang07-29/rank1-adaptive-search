"""A100 measured latency, execution shape and a third-document rank reversal."""

import argparse
from pathlib import Path

from matplotlib.lines import Line2D

from .figure_style import AXIS, BLUE, GRID, INK, MUTED, RUST, save, sheet, source
from .io import GROUPS, REPO, read, require
from .packing_cases import summarize

SCHEDULES = ("greedy", "cost")
POLICIES = ("decision_dp", "fixed6")
CASE = "gaming/101810"
LABELS = (
    "Android",
    "English",
    "Gaming",
    "GIS",
    "Mathematica",
    "Physics",
    "Programmers",
    "Statistics",
    "TeX",
    "Unix",
    "Webmasters",
    "WordPress",
)


def draw(out):
    folder = REPO / "reports/25-fields"
    trials = read(folder / "packing-metrics.json")
    results = trials["results"]
    check = summarize(folder)
    require(
        trials["primary"] == POLICIES[0] and all(results[k]["faster"] == 12 for k in POLICIES),
        "Protocol or direction changed",
    )
    active = results[POLICIES[0]]
    example = check[POLICIES[0]]["cases"][CASE]["transitions"]
    source(
        out / "batch-times.csv",
        [
            "forum",
            "policy",
            "greedy_ms",
            "optimized_ms",
            "saved_ms",
            "tokens",
            "original_slots",
            "optimized_slots",
            "original_batches",
            "optimized_batches",
        ],
        [
            (
                g,
                m,
                row["greedy"]["total_ms"],
                row["cost"]["total_ms"],
                row["saved_ms"],
                int(row["greedy"]["tokens"]),
                *(int(row[p][k]) for k in ("slots", "batches") for p in SCHEDULES),
            )
            for m in POLICIES
            for g, row in results[m]["communities"].items()
        ],
    )
    source(
        out / "batch-ranks.csv",
        ["query", "doc", "method", "front_rank", "margin", "reader_rank", "fusion", "final_rank"],
        [
            (CASE, doc, m, r["first"], r["margin"], r["reader"], r["value"], r["final"])
            for m, order in zip(SCHEDULES, example, strict=True)
            for doc, r in order.items()
        ],
    )
    with sheet(101) as fig:

        def txt(x, y, label, size=7.65, color=INK, bold=False, ha="left"):
            fig.text(
                x,
                y,
                label,
                fontsize=size,
                color=color,
                fontweight="bold" if bold else "normal",
                ha=ha,
                va="center",
            )

        def heading(x, y, n, label):
            txt(x, y, n, 10.5, INK, True)
            txt(x + 0.031, y, label, 9.2, INK, True)

        def rule(x, z, y):
            fig.add_artist(
                Line2D([x, z], [y, y], color=GRID, linewidth=0.6, transform=fig.transFigure)
            )

        heading(0.024, 0.949, "a", "Time saved per batch of 24 queries")
        for x, label, marker, c in (
            (0.163, "Adaptive depth", "o", BLUE),
            (0.359, "Fixed six", "s", RUST),
        ):
            fig.add_artist(
                Line2D(
                    [x],
                    [0.878],
                    marker=marker,
                    markersize=4,
                    markeredgewidth=0.8,
                    color=c,
                    markerfacecolor=c if marker == "o" else "white",
                    transform=fig.transFigure,
                )
            )
            txt(x + 0.016, 0.878, label, 7.75, c)
        ax = fig.add_axes([0.169, 0.184, 0.305, 0.648])
        ax.set_xlim(0, 400)
        ax.set_xticks([0, 100, 200, 300, 400])
        ax.set_ylim(13.65, -0.55)
        ax.set_yticks([*range(12), 13], [*LABELS, "Mean"])
        ax.tick_params(axis="y", length=0, pad=4.6, labelsize=7.55)
        ax.get_yticklabels()[-1].set_weight("bold")
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x", color=GRID, lw=0.58, zorder=0)
        ax.axvline(0, color=AXIS, lw=0.65)
        ax.axhline(12.1, color=GRID, lw=0.65)
        for i, group in enumerate(GROUPS):
            a, b = [results[k]["communities"][group]["saved_ms"] for k in POLICIES]
            ax.plot([a, b], [i, i], color=AXIS, lw=0.86, zorder=3)
            ax.scatter(b, i, s=16, facecolor="white", edgecolor=RUST, marker="s", lw=0.95, zorder=5)
            ax.scatter(a, i, s=19, facecolor=BLUE, edgecolor="white", marker="o", lw=0.5, zorder=6)
        for k, y, m, c in zip(POLICIES, [12.73, 13.30], ["o", "s"], [BLUE, RUST], strict=True):
            row = results[k]
            ax.plot(row["interval"], [y] * 2, color=c, lw=1.15)
            ax.scatter(
                row["saved_ms"],
                y,
                s=15,
                marker=m,
                lw=0.9,
                edgecolor=c,
                facecolor=c if m == "o" else "white",
                zorder=6,
            )
        txt(0.321, 0.082, "Original time minus optimized time (ms)", 7.4, INK, False, "center")
        txt(
            0.321,
            0.037,
            "Mean with 95% bootstrap interval over 12 forums",
            6.85,
            MUTED,
            False,
            "center",
        )

        heading(0.524, 0.949, "b", "Same inputs, less padding")
        txt(0.555, 0.88, "Adaptive depth  ·  288 queries on one A100", 7.45, MUTED)
        for x, k in ((0.82, "Original"), (0.976, "Optimized")):
            txt(x, 0.809, k, 7.55, MUTED, True, "right")
        rule(0.554, 0.975, 0.777)
        for i, (desc, k) in enumerate(
            [
                ("Tokens", "tokens"),
                ("Padding", "pad"),
                ("Microbatches", "batches"),
                ("Batch time, ms", "total_ms"),
            ]
        ):
            y = 0.739 - i * 0.063
            txt(0.555, y, desc, 7.55, INK, k == "pad")
            for x, method in zip((0.82, 0.976), SCHEDULES, strict=True):
                bill = active[method]
                value = bill[k] if k != "pad" else bill["slots"] - bill["tokens"]
                txt(x, y, f"{value:,.0f}", 7.8, BLUE if k == "pad" else INK, k == "pad", "right")
        rule(0.554, 0.975, 0.508)

        heading(0.524, 0.434, "c", "A third score changes the winner")
        txt(0.555, 0.368, "Gaming  ·  query 101810  ·  four documents read", 7.45, MUTED)
        for x, v in ((0.818, "Reader margin"), (0.97, "Final rank")):
            txt(x, 0.302, v, 7.5, MUTED, True, "right")
        rule(0.554, 0.975, 0.267)
        for i, d in enumerate(list(example[0])[:3]):
            before, after = [table[d] for table in example]
            y = 0.224 - i * 0.066
            change = before["margin"] != after["margin"]
            a, b = before["margin"], after["margin"]
            txt(0.555, y, "#" + d, 7.55, INK)
            txt(
                0.818,
                y,
                (f"{a:.4f} → {b:.4f}" if change else f"{a:.4f}"),
                7.6,
                RUST if change else INK,
                change,
                "right",
            )
            a, b = [r["final"] for r in (before, after)]
            txt(
                0.97,
                y,
                (f"{a} → {b}" if a != b else str(a)),
                7.6,
                BLUE if a != b else INK,
                a != b,
                "right",
            )
        rule(0.554, 0.975, 0.052)
        save(fig, out / "batch-execution")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=REPO / "docs" / "figures")
    draw(p.parse_args().out)
