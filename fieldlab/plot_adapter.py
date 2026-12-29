"""Render the complete single-query intervention search and the numerical stress test."""

import argparse
from math import comb
from pathlib import Path

from .adapter_numerics import MASK, TARGET, INDEX
from .adapter_precision_report import report
from .adapter_shape_report import FILE, load
from .adapter_shapes import SHAPES
from .figure_style import (
    AXIS,
    BLUE,
    GRID,
    INK,
    MUTED,
    RUST,
    number,
    save,
    sheet,
    source,
)
from .io import REPO, read, require


def data():
    summary, tables = load()
    ids = read(FILE.with_name("session.json"))["queries"][INDEX]["ids"]
    j = ids.index(TARGET)
    vectors = {}
    for w, scores in tables.items():
        values = [row[j] - max(row[:j] + row[j + 1 :]) for row in scores]
        require(
            sum(x > 0 for x in values) == summary["settings"][str(w)]["feasible"]
            and values[MASK] == summary["settings"][str(w)]["gap245"],
            "Different target",
        )
        vectors[w] = values
    pairs = report(FILE.parent)
    for w, name in ((10, "ten"), (5, "five")):
        require(
            pairs["bf16"][name]["gap"] == vectors[w][MASK],
            "Different comparison article",
        )
    require(
        summary["settings"]["10"]["masks"] == [MASK], "No unique two-group intervention"
    )
    return vectors, pairs


def strip(values, group):
    """Spread dense markers orthogonally; the numerical coordinate is unchanged."""
    lanes = {}
    points = []
    for x, k in sorted(
        (x, k) for k, x in enumerate(values) if 8 - k.bit_count() == group
    ):
        for level in (0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6, 7, -7):
            if x - lanes.get(level, -100) >= 0.0105:
                lanes[level] = x
                points.append((x, group + 0.106 * level, k))
                break
        else:
            raise ValueError("No space for a marker")
    return points


def draw(out):
    vectors, pairs = data()
    values = vectors[10]
    source(
        out / "adapter-gaps.csv",
        ["mask", "groups_removed", *(f"gap_cap_{w}" for w in SHAPES)],
        [[i, 8 - i.bit_count(), *(vectors[w][i] for w in SHAPES)] for i in range(256)],
    )
    source(
        out / "adapter-controls.csv",
        [
            "precision",
            "treatment",
            "target",
            "comparison",
            "pair_gap",
            "target_first",
            "other_first",
        ],
        [
            [mode, key, *v["probes"], v["gap"], *v["first"]]
            for mode, controls in pairs.items()
            for key, v in controls.items()
        ],
    )
    with sheet(94) as fig:

        def txt(x, y, s, size=7.6, color=INK, bold=False, align="left"):
            fig.text(
                x,
                y,
                s,
                fontsize=size,
                color=color,
                ha=align,
                va="center",
                fontweight="bold" if bold else "normal",
            )

        def heading(x, y, key, name):
            txt(x, y, key, 9, INK, True)
            txt(x + 0.029, y, name, 8.45, INK, True)

        heading(0.015, 0.952, "a", "Turn off groups of LoRA updates")
        txt(0.044, 0.89, "All 256 settings, ten documents in one batch", 7.5, MUTED)
        left = fig.add_axes([0.103, 0.16, 0.364, 0.63])
        left.set_xlim(-0.45, 0.23)
        left.set_ylim(8.65, -0.65)
        left.set_yticks(range(9))
        left.set_xticks([-0.4, -0.3, -0.2, -0.1, 0, 0.1, 0.2])
        left.set_xlabel("Lead over best alternative (logit units)", labelpad=5, fontsize=7.8)
        left.set_ylabel("Groups switched off", labelpad=5, fontsize=7.8)
        left.axvline(0, color=AXIS, lw=0.72, zorder=0)
        for i in range(9):
            left.axhline(i, lw=0.37, color=GRID, zorder=-1)
            dots = strip(values, i)
            require(len(dots) == comb(8, i), "Lost masks")
            for passed in (False, True):
                section = [
                    (x, y) for x, y, k in dots if (x > 0) == passed and k != MASK
                ]
                if section:
                    x, y = zip(*section, strict=True)
                    left.scatter(
                        x,
                        y,
                        s=4.9,
                        marker="o",
                        lw=0.52,
                        facecolor=BLUE if passed else "white",
                        edgecolor=BLUE if passed else "#687F8E",
                        zorder=2,
                    )
            count = sum(x > 0 for x, _, _ in dots)
            left.text(
                0.329,
                i,
                f"{count} / {len(dots)}",
                ha="right",
                va="center",
                fontsize=7.3,
                color=RUST if i == 2 else MUTED,
                fontweight="bold" if i == 2 else "normal",
                clip_on=False,
            )
        txt(0.522, 0.836, "First", 7.3, MUTED, False, "right")
        left.scatter(
            [values[MASK]],
            [2],
            s=21,
            marker="D",
            lw=0.6,
            facecolor=RUST,
            edgecolor="white",
            zorder=4,
        )
        left.annotate(
            "245",
            (values[MASK], 2),
            xytext=(0.112, 1.48),
            ha="left",
            va="center",
            color=RUST,
            fontsize=7.2,
            fontweight="bold",
            arrowprops={"color": RUST, "arrowstyle": "-", "lw": 0.65, "shrinkB": 4.5},
        )
        heading(0.574, 0.952, "b", "Keep setting 245, split the batch")
        txt(0.603, 0.89, "Same ten inputs, lead over best alternative", 7.5, MUTED)
        ax = fig.add_axes([0.628, 0.56, 0.221, 0.25])
        widths = list(SHAPES)
        x = [vectors[w][MASK] for w in widths]
        extent = max(0.15, max(abs(t) for t in x) * 1.09)
        ax.set_xlim(-extent, 0.025)
        ax.set_ylim(3.6, -0.6)
        ax.set_yticks(range(4), [str(w) for w in widths])
        ax.set_xticks([-0.15, -0.1, -0.05, 0], ["−0.15", "−0.10", "−0.05", "0"])
        ax.set_ylabel("Batch cap", labelpad=5, fontsize=7.8)
        ax.axvline(0, color=AXIS, lw=0.7, zorder=0)
        for i, v in enumerate(x):
            ax.plot([0, v], [i, i], lw=1.15, color=RUST, zorder=1)
            ax.scatter(
                v,
                i,
                s=19,
                marker="D",
                lw=0.65,
                edgecolor=RUST,
                facecolor=RUST if v > 0 else "white",
                zorder=3,
            )
            ax.text(
                0.025 + (0.175 * 0.54),
                i,
                number(v, 5),
                color=INK,
                clip_on=False,
                ha="right",
                va="center",
                fontsize=7.35,
            )
        heading(0.574, 0.396, "c", "Hold the padded width fixed")
        txt(0.603, 0.335, "Lead over #4004 at a width of 216 tokens", 7.5, MUTED)
        for a, label in ((0.805, "10 × 216"), (0.973, "2 × (5 × 216)")):
            txt(a, 0.252, label, 7.4, MUTED, False, "right")
        for n, (mode, title) in enumerate([("bf16", "BF16"), ("fp32", "FP32")]):
            y = 0.172 - 0.083 * n
            txt(0.603, y, title, 7.65, INK, True)
            for a, name in ((0.805, "ten"), (0.973, "padded")):
                txt(
                    a, y, number(pairs[mode][name]["gap"], 6), 7.45, INK, False, "right"
                )
        save(fig, out / "adapter-interventions")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=REPO / "docs" / "figures")
    draw(p.parse_args().out)
