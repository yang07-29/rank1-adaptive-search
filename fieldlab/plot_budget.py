"""Two matched reader budgets. One row per forum, in study order."""

import argparse
from math import floor, isclose, log10
from pathlib import Path
from statistics import fmean

from matplotlib.lines import Line2D

from .figure_style import AXIS, BLUE, GRID, INK, MUTED, RUST, number, save, sheet, source
from .io import GROUPS, REPO, digest, read, require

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
    "Wordpress",
)
MILLIS = 1000
CHOICES = (("decision", "decision_dp", "query"), ("stream", "bellman", "window"))


def collect(folder):
    pins = read(folder.parent / "prediction-pins.json")
    sizes = read(folder / "split.json")["groups"]
    systems = read(folder / "metrics.json")
    sizes = {g: len(sizes[g]["test"]) for g in GROUPS}
    n = sum(sizes.values())
    cost = systems["cost"]["fixed6"]
    require(
        n == 12497
        and len(sizes) == 12
        and cost["reader_calls"] == 6 * n
        and cost["front_calls"] == 10 * n,
        "Wrong comparator budget",
    )
    common = systems["metrics"]["fixed6"]
    panels = []
    for study, name, unit in CHOICES:
        report = read(folder / f"{study}-metrics.json")
        require(
            report["frozen"] == digest(folder / f"{study}-frozen.json") == pins[study]["sha256"]
            and report["pairs"]["primary"] == [name, "fixed6"]
            and report["reps"] == 10_000
            and report["common_front_pairs"] == cost["front_calls"]
            and report["common_front_tokens"] == cost["front_tokens"],
            "Incompatible study or front end",
        )
        for method in (name, "fixed6"):
            bill = report["cost"][method]
            require(bill.get("pairs", bill.get("reader_pairs")) == 6 * n, "Unequal reader budget")
        effect = report["contrasts"]["primary"]
        ref = report["metrics"]["fixed6"]
        model = report["metrics"][name]
        row = []
        require(sum(effect[k] for k in ("wins", "losses", "ties")) == n, "Unaccounted queries")
        for g in GROUPS:
            base = ref["by_forum"][g]["ndcg10"]
            curr = model["by_forum"][g]["ndcg10"]
            delta = effect["by_forum"][g]
            require(
                isclose(base, common["by_forum"][g]["ndcg10"], abs_tol=2e-12)
                and abs((curr - base) - delta) < 2e-12,
                "Inconsistent paired difference: " + g,
            )
            row.append((g, sizes[g], base, curr, delta))
        require(
            abs(fmean(x[4] for x in row) - effect["delta"]) < 2e-12
            and abs(fmean(x[2] for x in row) - common["macro"]["ndcg10"]) < 2e-12,
            "Unequal aggregation",
        )
        panels.append(
            dict(
                study=study,
                method=name,
                unit=unit,
                rows=row,
                delta=effect["delta"],
                low=effect["interval"][0],
                high=effect["interval"][1],
                cluster_low=effect["cluster_interval"][0],
                cluster_high=effect["cluster_interval"][1],
            )
        )
    return panels


def chart_data(out, panels):
    rows = []
    for p in panels:
        for g, n, base, curr, d in p["rows"]:
            rows.append([p["method"], g, n, 10 * n, 6 * n, base, curr, d, "", "", "", "", ""])
        n = sum(x[1] for x in p["rows"])
        rows.append(
            [
                p["method"],
                "macro",
                n,
                10 * n,
                6 * n,
                fmean(x[2] for x in p["rows"]),
                fmean(x[3] for x in p["rows"]),
                p["delta"],
                p["unit"],
                p["low"],
                p["high"],
                p["cluster_low"],
                p["cluster_high"],
            ]
        )
    source(
        out / "reader-budget.csv",
        (
            "method",
            "forum",
            "queries",
            "front_pairs",
            "reader_pairs",
            "fixed6_ndcg10",
            "method_ndcg10",
            "delta",
            "bootstrap_unit",
            "lower",
            "upper",
            "cluster_lower",
            "cluster_upper",
        ),
        rows,
    )


def limit(values):
    highest = max(0.001, max(map(abs, values)))
    base = 10 ** floor(log10(highest))
    return next(k * base for k in (1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10) if k * base >= highest)


def draw(out, panels):
    """Axis units are thousandths. CSV values use original nDCG units."""
    extent = limit(
        [
            v * MILLIS
            for p in panels
            for v in [
                *(x[4] for x in p["rows"]),
                p["low"],
                p["high"],
                p["cluster_low"],
                p["cluster_high"],
            ]
        ]
    )
    labeldigits = 1 if extent >= 10 else 2
    n = sum(x[1] for x in panels[0]["rows"])
    with sheet(117) as fig:

        def txt(x, y, s, size=7.8, color=INK, bold=False, align="left"):
            fig.text(
                x,
                y,
                s,
                va="center",
                ha=align,
                size=size,
                color=color,
                weight="bold" if bold else "normal",
            )

        def rule(y, width=0.55, color=GRID):
            fig.add_artist(
                Line2D(
                    [0.022, 0.976],
                    [y, y],
                    lw=width,
                    color=color,
                    transform=fig.transFigure,
                    zorder=-1,
                )
            )

        txt(0.023, 0.935, "Community", 8.15, INK, True)
        txt(0.232, 0.935, "Queries", 7.7, INK, True, "right")
        txt(0.32, 0.935, "Fixed 6", 7.7, INK, True, "right")
        txt(0.023, 0.885, "CQADupStack", 7.4, MUTED)
        txt(0.32, 0.885, "nDCG@10", 7.35, MUTED, False, "right")
        top = 0.813
        step = 0.0436
        macro = 0.256
        rule(0.848, 0.65, AXIS)
        rule(0.292, 0.65, AXIS)
        for i, (_, count, score, _, _) in enumerate(panels[0]["rows"]):
            y = top - i * step
            txt(0.023, y, LABELS[i])
            txt(0.232, y, f"{count:,}", 7.65, MUTED, False, "right")
            txt(0.32, y, f"{score:.4f}", 7.7, INK, False, "right")
        txt(0.023, macro, "Macro mean", 8, INK, True)
        txt(0.232, macro, f"{n:,}", 7.7, INK, True, "right")
        baseline = fmean(x[2] for x in panels[0]["rows"])
        txt(0.32, macro, f"{baseline:.4f}", 7.7, INK, True, "right")
        txt(0.023, 0.191, "95% interval", 7.35, INK, True)
        txt(0.023, 0.144, "Shared positives", 7.35, MUTED)
        for p, (x0, x1, end, key, name, color, marker) in zip(
            panels,
            (
                (0.357, 0.552, 0.632, "a", "Batch allocation", BLUE, "o"),
                (0.697, 0.892, 0.973, "b", "Sequential allocation", RUST, "s"),
            ),
            strict=True,
        ):
            mid = (x0 + x1) / 2

            def X(v):
                return mid + v * MILLIS * (x1 - x0) * 0.5 / extent

            def point(x, y, shape, fill, size):
                fig.add_artist(
                    Line2D(
                        [x],
                        [y],
                        marker=shape,
                        mfc=fill,
                        mec=color,
                        mew=0.85,
                        markersize=size,
                        ls="none",
                        transform=fig.transFigure,
                        zorder=3,
                    )
                )

            def stroke(a, b, y, weight, color):
                fig.add_artist(
                    Line2D(
                        [a, b], [y, y], color=color, lw=weight, transform=fig.transFigure, zorder=2
                    )
                )

            txt(x0 - 0.014, 0.936, key, 9.4, INK, True)
            txt(x0 + 0.014, 0.936, name, 8.3, INK, True)
            for fx, scale in ((x0, -extent), (mid, 0), (x1, extent)):
                txt(
                    fx,
                    0.885,
                    ("+" if scale > 0 else "−" if scale < 0 else "") + f"{abs(scale):g}",
                    7.25,
                    MUTED,
                    False,
                    "center",
                )
                fig.add_artist(
                    Line2D(
                        [fx, fx],
                        [0.230, 0.841],
                        lw=0.75 if not scale else 0.45,
                        color=AXIS if not scale else GRID,
                        ls="-" if not scale else (0, (1.8, 2.5)),
                        transform=fig.transFigure,
                        zorder=1,
                    )
                )
            txt(end, 0.885, "Δ", 7.5, MUTED, True, "right")
            for i, (_, _, _, _, delta) in enumerate(p["rows"]):
                y = top - i * step
                stroke(mid, X(delta), y, 1.0, color)
                point(X(delta), y, marker, color if key == "a" else "white", 3.9)
                txt(end, y, number(delta * MILLIS, labeldigits), 7.5, INK, False, "right")
            stroke(X(p["low"]), X(p["high"]), macro, 1.55, color)
            point(X(p["delta"]), macro, "D", color, 4.4)
            txt(end, macro, number(p["delta"] * MILLIS, 2), 7.8, color, True, "right")
            for yy, text, k1, k2 in (
                (0.191, p["unit"].capitalize() + " bootstrap", "low", "high"),
                (0.144, "Cluster bootstrap", "cluster_low", "cluster_high"),
            ):
                txt(x0 - 0.014, yy, text, 7.25, MUTED)
                ci = f"[{number(p[k1] * MILLIS, 2)}, {number(p[k2] * MILLIS, 2)}]"
                txt(end, yy, ci, 7.2, INK, False, "right")
        rule(0.109)
        txt(
            0.023,
            0.073,
            "Δ = change in nDCG@10 vs. six reads per query, in thousandths. Both arms use the same fixed front end.",
            7.45,
            MUTED,
        )
        txt(
            0.023,
            0.034,
            "Each forum receives exactly 6N reader pairs. Diamonds show equal-forum means. Intervals use 10,000 paired resamples.",
            7.45,
            MUTED,
        )
        save(fig, out / "reader-budget")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=REPO / "docs" / "figures")
    args = cli.parse_args()
    values = collect(REPO / "reports" / "25-fields")
    chart_data(args.out, values)
    draw(args.out, values)
