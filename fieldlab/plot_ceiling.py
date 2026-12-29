"""How much of the score gap is even accessible to a reader?"""

import argparse
from math import ceil, floor, isclose
from pathlib import Path
from statistics import fmean

from matplotlib.lines import Line2D

from .ceiling_report import COLUMNS, NAME
from .figure_style import BLUE, GRID, INK, MUTED, RUST, save, sheet, source
from .io import GROUPS, REPO, digest, read, require
from .plot_budget import LABELS

POS = (
    ("observed", "Observed score"),
    ("reader", "Reader ordering"),
    ("fusion", "Fusion rule"),
    ("unread", "Reading depth"),
    ("entry10", "Top-10 cutoff"),
    ("outside20", "Top-20 coverage"),
)


def collect(folder):
    data = read(folder / NAME)
    pin = read(folder.parent / "prediction-pins.json")["main"]["sha256"]
    ref = read(folder / "metrics.json")
    require(
        digest(folder / "judgments.json.gz") == data["judgments"]
        and digest(folder / "frozen.json") == data["frozen"] == pin
        and digest(folder.parent / "examples" / "fusion-catalogue.json") == data["catalogue"],
        "Unrecognized headroom study",
    )
    result = {}
    for depth in ("6", "10"):
        macro = data["macro"][depth]
        series = data["groups"][depth]
        require(
            set(series) == set(GROUPS)
            and sum(x["n"] for x in series.values()) == macro["n"] == 12497,
            "Wrong sample",
        )
        for k in (*COLUMNS, "best"):
            require(
                isclose(
                    fmean(x["means"][k] for x in series.values()), macro["means"][k], abs_tol=1e-12
                ),
                "Invalid macro mean",
            )
        for name, entry in [*series.items(), ("macro", macro)]:
            expected = ref["metrics"]["fixed" + depth]
            actual = (expected["macro"] if name == "macro" else expected["by_forum"][name])[
                "ndcg10"
            ]
            vals = entry["means"]
            require(
                isclose(vals["observed"], actual, abs_tol=1e-12)
                and isclose(sum(vals[k] for k in COLUMNS), 1, abs_tol=1e-12)
                and isclose(vals["observed"] + vals["reader"], vals["best"], abs_tol=1e-12)
                and all(0 <= x <= 1 for x in vals.values()),
                "Invalid headroom decomposition",
            )
            result[depth, name] = entry
    return result


def draw(out, rows):
    with sheet(110) as fig:

        def txt(x, y, s, size=7.75, col=INK, b=False, align="left"):
            fig.text(
                x,
                y,
                s,
                ha=align,
                va="center",
                size=size,
                color=col,
                weight="bold" if b else "normal",
            )

        def line(x0, x1, y, color=GRID, width=0.6):
            fig.add_artist(
                Line2D([x0, x1], [y, y], color=color, lw=width, transform=fig.transFigure)
            )

        def dot(x, y, solid):
            fig.add_artist(
                Line2D(
                    [x],
                    [y],
                    marker="o" if solid else "s",
                    markersize=3.3,
                    markeredgecolor=BLUE if solid else RUST,
                    markeredgewidth=0.9,
                    markerfacecolor=BLUE if solid else "white",
                    transform=fig.transFigure,
                    zorder=8,
                )
            )

        txt(0.023, 0.952, "a", 9.4, INK, True)
        txt(0.052, 0.952, "Anatomy of the score gap", 8.7, INK, True)
        txt(0.487, 0.952, "b", 9.4, INK, True)
        txt(0.517, 0.952, "Which scores can the reader reach?", 8.7, INK, True)
        txt(0.023, 0.886, "Macro nDCG@10", 7.5, MUTED)
        xcols = (0.336, 0.444)
        for x, h in zip(xcols, ("Read 6", "Read 10")):
            txt(x, 0.886, h, 7.55, INK, True, "right")
        line(0.023, 0.444, 0.856)
        for j, (key, title) in enumerate(POS):
            y = 0.807 - j * 0.076
            color = BLUE if j == 0 else RUST if j == 1 else INK
            txt(0.023, y, title, 7.8, color, j < 2)
            for x, d in zip(xcols, ("6", "10")):
                val = rows[d, "macro"]["means"][key]
                txt(x, y, f"{val:.4f}", 7.9, color, j < 2, "right")
        line(0.023, 0.444, 0.385)
        txt(0.023, 0.337, "Sum", 7.8, INK, True)
        for x in xcols:
            txt(x, 0.337, "1.0000", 7.9, INK, True, "right")
        txt(0.023, 0.243, "What can still change?", 7.8, INK, True)
        txt(0.023, 0.192, "Only the reader ordering term can be recovered", 7.25, MUTED)
        txt(0.023, 0.149, "by changing scores alone. A higher ceiling does", 7.25, MUTED)
        txt(0.023, 0.106, "not imply that a trained model will attain it.", 7.25, MUTED)
        dot(0.527, 0.886, True)
        txt(0.547, 0.886, "Observed", 7.35, BLUE)
        dot(0.709, 0.886, False)
        txt(0.729, 0.886, "Best attainable  ·  read 10", 7.35, RUST)
        samples = [rows["10", g]["means"] for g in GROUPS]
        lo = max(0.0, 0.1 * floor(10 * min(row["observed"] for row in samples)))
        hi = min(1.0, 0.1 * ceil(10 * max(row["best"] for row in samples)))
        hi = max(hi, lo + 0.1)
        step = 0.1 if hi - lo <= 0.6 else 0.2

        def xx(x):
            return 0.651 + 0.298 * (x - lo) / (hi - lo)

        for i in range(1 + int(round((hi - lo) / step + 0.00001))):
            x = lo + i * step
            if x > hi + 0.0001:
                break
            fig.add_artist(
                Line2D(
                    [xx(x)] * 2,
                    [0.172, 0.84],
                    lw=0.45,
                    color=GRID,
                    transform=fig.transFigure,
                    zorder=0,
                )
            )
            txt(xx(x), 0.137, f"{x:.1f}", 7.0, MUTED, False, "center")
        for j, (name, row) in enumerate(
            zip((*LABELS, "Macro mean"), samples + [rows["10", "macro"]["means"]])
        ):
            y = 0.818 - j * 0.0495 if j < 12 else 0.193
            txt(0.631, y, name, 7.25, INK if j == 12 else MUTED, j == 12, "right")
            a, b = xx(row["observed"]), xx(row["best"])
            line(a, b, y, INK if j == 12 else MUTED, 1.2 if j == 12 else 0.7)
            dot(b, y, False)
            dot(a, y, True)
        line(0.49, 0.963, 0.24)
        txt(0.80, 0.077, "nDCG@10", 7.45, MUTED, False, "center")
        txt(
            0.023,
            0.035,
            "12,497 questions  ·  12 equally weighted forums  ·  fixed admission and fusion  ·  rounded entries may not sum to 1",
            7.0,
            MUTED,
        )
        save(fig, out / "reader-headroom")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=REPO / "docs/figures")
    dest = p.parse_args().out
    rows = collect(REPO / "reports/25-fields")
    source(
        dest / "reader-headroom.csv",
        ("depth", "forum", "n", *COLUMNS, "best"),
        [
            [d, k, row["n"], *(row["means"][stat] for stat in (*COLUMNS, "best"))]
            for (d, k), row in rows.items()
        ],
    )
    draw(dest, rows)
