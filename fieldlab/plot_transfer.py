"""Dynamic minus static fusion, preserving per-study denominators and uncertainty."""

import argparse
from pathlib import Path

from matplotlib.lines import Line2D

from .figure_style import AXIS, BLUE, GRID, INK, MUTED, number, save, sheet, source
from .io import REPO, digest, read, require
from .plot_budget import limit

HEADER = (
    "sample",
    "source",
    "unit",
    "replicates",
    "questions",
    "reader_pairs_per_arm",
    "static",
    "dynamic",
    "dynamic_minus_static",
    "lower",
    "upper",
    "wins",
    "ties",
    "losses",
)


def collect(folder):
    pins = read(folder / "prediction-pins.json")
    entries = []
    for title, code in [("FiQA · FP32", "fresh"), ("FiQA · BF16", "archive")]:
        path = f"23-fusion/{code}/metrics.json"
        result = read(folder / path)
        entry = result["comparisons"]["context:static"]
        n = result["queries"]
        arms = [result["systems"][k] for k in ("static", "context")]
        require(all(x["qwen_pairs"] == 10 * n for x in arms), "Wrong historical budget")
        entries.append(
            (
                title,
                path,
                "query",
                result["bootstrap"]["resamples"],
                n,
                n * 10,
                *(x["ndcg@10"] for x in arms),
                entry["delta_ndcg@10"],
                *entry["ci95"],
                *(entry[k] for k in ("wins", "ties", "losses")),
            )
        )
    path = "24-cqa/metrics.json"
    result = read(folder / path)
    entry = result["primary"]
    n = result["overall"]["n"]
    require(10 * n == read(folder / "25-fields/old-audit.json")["shared_calls"], "Old budget")
    entries.append(
        (
            "Forums · prior",
            path,
            "within forum",
            entry["replicates"],
            n,
            n * 10,
            *(result["scores"][k]["ndcg@10"] for k in ("static", "context")),
            entry["delta"],
            *entry["stratified_ci"],
            *(result["overall"][k] for k in ("wins", "ties", "losses")),
        )
    )
    for title, directory, pin in [
        ("Forums · held out", "25-fields", "main"),
        ("SCIDOCS", "26-scholar", "scholar"),
    ]:
        path = directory + "/metrics.json"
        result = read(folder / path)
        base = folder / directory
        sha = pins[pin]["sha256"]
        require(digest(base / "frozen.json") == sha, "Wrong prediction commitment")
        if pin == "main":
            n = read(base / "split.json")["totals"]["test"]
            require(read(base / "judgments.json.gz")["frozen"] == sha, "Judgment drift")
            entry = result["contrasts"]["context_static"]
            scores = [
                result["metrics"]["prior_" + k]["macro"]["ndcg10"] for k in ("static", "context")
            ]
            unit = "forum macro"
            counts = read(base / "cost.json")["inference"]["old+joint-full-base"]["forums"]
            dev = read(base / "split.json")["totals"]["dev"]
            require(
                sum(x["pairs"] + x["reused"] for x in counts.values()) == 20 * (n + dev),
                "Wrong shared old + new reader input budget",
            )
        else:
            require(result["frozen"] == sha, "Wrong external report")
            n = result["queries"]
            require(
                read(base / "cost.json")["qwen"]["pairs"] == 10 * n, "Wrong external reader budget"
            )
            entry = result["comparisons"]["context_static"]
            scores = [result["systems"][k]["ndcg10"] for k in ("static", "context")]
            unit = "query"
        entries.append(
            (
                title,
                path,
                unit,
                10_000,
                n,
                n * 10,
                *scores,
                entry["delta"],
                *entry["interval"],
                *(entry[k] for k in ("wins", "ties", "losses")),
            )
        )
    for row in entries:
        _, _, _, _, n, pairs, base, test, delta, lo, hi, *counts = row
        require(
            n == sum(counts) and pairs == 10 * n and abs(test - base - delta) < 1e-10 and lo <= hi,
            "Inconsistent denominator or effect",
        )
    return entries


def draw(dest, entries):
    bound = limit([abs(v) * 1000 for r in entries for v in r[8:11]])
    with sheet(78) as fig:

        def txt(x, y, s, pt=7.65, c=INK, bold=False, ha="left"):
            fig.text(
                x,
                y,
                s,
                ha=ha,
                va="center",
                fontsize=pt,
                color=c,
                weight="bold" if bold else "normal",
            )

        def line(x1, x2, y0, y1, c, width=0.6, z=1, style="-"):
            fig.add_artist(
                Line2D(
                    [x1, x2],
                    [y0, y1],
                    transform=fig.transFigure,
                    color=c,
                    lw=width,
                    ls=style,
                    zorder=z,
                )
            )

        left, right = 0.317, 0.616
        mid = (left + right) / 2

        def X(v):
            return mid + 0.5 * (right - left) * v * 1000 / bound

        txt(0.023, 0.928, "Sample", 8.1, INK, True)
        txt(0.261, 0.928, "Queries", 7.8, INK, True, "right")
        txt(mid, 0.928, "Dynamic − static  ·  nDCG@10 × 1,000", 8.05, INK, True, "center")
        txt(0.708, 0.928, "Change", 7.75, INK, True, "right")
        txt(0.87, 0.928, "Individual questions", 7.8, INK, True, "center")
        for x, title in zip((0.79, 0.886, 0.976), ("Better", "Tied", "Worse"), strict=True):
            txt(x, 0.854, title, 7.25, MUTED, False, "right")
        for x, v in ((left, -bound), (mid, 0), (right, bound)):
            txt(x, 0.854, f"{v:+g}".replace("-", "−") if v else "0", 7.25, MUTED, False, "center")
            line(
                x,
                x,
                0.269,
                0.805,
                AXIS if not v else GRID,
                0.8 if not v else 0.5,
                1,
                "-" if not v else (0, (1.6, 2.7)),
            )
        line(0.022, 0.978, 0.812, 0.812, AXIS)
        line(0.022, 0.978, 0.258, 0.258, AXIS)
        for j, row in enumerate(entries):
            title, _, _, _, n, _, _, _, d, lo, hi, *counts = row
            y = 0.756 - j * 0.11
            if j in (2, 4):
                line(0.022, 0.978, y + 0.055, y + 0.055, GRID, 0.45)
            color = BLUE if j >= 3 else MUTED
            txt(0.023, y, title, 7.75, INK, j >= 3)
            txt(0.261, y, f"{n:,}", 7.55, INK, False, "right")
            line(X(lo), X(hi), y, y, color, 1.15, 2)
            for pos in (X(lo), X(hi)):
                line(pos, pos, y - 0.012, y + 0.012, color, 0.75, 2)
            fig.add_artist(
                Line2D(
                    [X(d)],
                    [y],
                    marker="D" if j >= 3 else "o",
                    ls="none",
                    mfc=color if j >= 3 else "white",
                    mec=color,
                    markersize=4.35,
                    mew=1.0,
                    zorder=3,
                    transform=fig.transFigure,
                )
            )
            txt(0.708, y, number(d * 1000, 2), 7.85, color, j >= 3, "right")
            for pos, count in zip((0.79, 0.886, 0.976), counts, strict=True):
                txt(pos, y, f"{count:,}", 7.5, INK, False, "right")
        txt(
            0.023,
            0.189,
            "Each comparison reuses the same ten reader scores per question. Lines show paired 95% bootstrap intervals.",
            7.35,
            MUTED,
        )
        txt(
            0.023,
            0.12,
            "Forum means weight all 12 communities equally. Counts at right are raw question totals, including ties.",
            7.35,
            MUTED,
        )
        txt(
            0.023,
            0.052,
            "The two FiQA rows use the same questions. No study is pooled. Diamonds mark the two new evaluations.",
            7.35,
            MUTED,
        )
        save(fig, dest / "dynamic-static")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=REPO / "docs" / "figures")
    folder = cli.parse_args().out
    entries = collect(REPO / "reports")
    source(folder / "dynamic-static.csv", HEADER, entries)
    draw(folder, entries)
