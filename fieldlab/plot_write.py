"""Locate the projection residual at the point of storage. The replay never changes training."""

import argparse
from math import floor, log10
from pathlib import Path

from matplotlib.lines import Line2D

from .contrast_data import SEEDS, PUBLIC
from .figure_style import AXIS, BLUE, GRID, INK, MUTED, RUST, save, sheet, source
from .io import REPO, digest, read, require
from .update_report import calculate

FIELDS = (
    "seed",
    "step",
    "proposal",
    "projected",
    "addition",
    "subtraction",
    "stored",
    "band",
    "before_fraction",
    "after_fraction",
    "intended",
    "unchanged",
    "shadow",
    "extra",
)


def collect(folder):
    report = read(folder / "precision-report.json")
    replay = read(folder / "precision-replay.json.gz")
    curves = read(folder / "steps.json.gz")
    base = read(folder / "frozen.json")
    require(
        report["contrast"] == digest(folder / "frozen.json")
        and report["replay"] == digest(folder / "precision-replay.json.gz")
        and all(digest(folder / k) == base["files"][k] for k in ("training.json", "steps.json.gz")),
        "Different experiment",
    )
    check = calculate(replay, read(folder / "training.json"), curves)
    require(
        check["identical"] and all(report[k] == v for k, v in check.items()), "Unmatched replay"
    )
    result = []
    for seed in SEEDS:
        k = f"step-{seed}"
        for r, d in zip(curves[k], replay["runs"][k]["diagnostics"], strict=True):
            if r["proposal"] <= 0:
                continue
            band = max(1e-8, 1e-4 * r["m_norm"] * r["proposed_norm"])
            result.append(
                dict(
                    seed=seed,
                    step=r["i"],
                    proposal=r["proposal"],
                    projected=d["projected"],
                    addition=d["addition"],
                    subtraction=d["subtraction"],
                    stored=r["stored"],
                    band=band,
                    before_fraction=abs(d["projected"]) / band,
                    after_fraction=abs(r["stored"]) / band,
                    intended=d["intended"],
                    unchanged=d["unchanged"],
                    shadow=d["shadow"]["dot"],
                    extra=d["shadow"]["extra"],
                )
            )
    require(
        len(result) == report["totals"]["projected"]
        and sum(d["after_fraction"] > 1 for d in result)
        == base["projection_check"]["failed_steps"],
        "Lost an update",
    )
    return result


def draw(out, rows):
    require(
        rows and all(0 < d[k] < 10 for k in ("before_fraction", "after_fraction") for d in rows),
        "Plot scale must include all values, including exact zeros",
    )
    with sheet(114) as fig:

        def txt(x, y, s, size=7.55, col=INK, bold=False, ha="left"):
            fig.text(
                x,
                y,
                s,
                va="center",
                ha=ha,
                size=size,
                color=col,
                weight="bold" if bold else "normal",
            )

        def rule(x, x1, y, y1, w=0.48, c=GRID):
            fig.add_artist(
                Line2D([x, x1], [y, y1], lw=w, color=c, zorder=0, transform=fig.transFigure)
            )

        def point(x, y, c, kind, size=2.7, filled=False):
            fig.add_artist(
                Line2D(
                    [x],
                    [y],
                    ls="none",
                    marker=kind,
                    ms=size,
                    mec=c,
                    mew=0.62,
                    mfc=c if filled else "white",
                    transform=fig.transFigure,
                    zorder=1,
                )
            )

        def title(x, y, tag, s):
            txt(x, y, tag, 9.7, INK, True)
            txt(x + 0.029, y, s, 8.3, INK, True)

        title(0.023, 0.947, "a", "Residual relative to the original limit")
        point(0.089, 0.871, BLUE, "o", 3.85)
        txt(0.103, 0.871, "After projection", 7.5, BLUE)
        point(0.297, 0.871, INK, "s", 3.45, True)
        txt(0.311, 0.871, "After writing FP32", 7.5)
        point(0.477, 0.871, RUST, "D", 3.6, True)
        txt(0.491, 0.871, "Outside limit", 7.5, RUST)
        x0, x1, y0, y1 = 0.087, 0.587, 0.261, 0.788
        low = 2 * floor(
            min(log10(d[k]) for d in rows for k in ("before_fraction", "after_fraction")) / 2
        )

        def X(i):
            return x0 + (x1 - x0) * i / 120

        def Y(log):
            return y0 + (y1 - y0) * (log - low) / (1 - low)

        for e in range(low, 2, 2):
            y = Y(e)
            txt(
                x0 - 0.012,
                y,
                "1" if not e else "1e−" + str(-e),
                7.15,
                RUST if not e else MUTED,
                not e,
                "right",
            )
            rule(x0, x1 + 0.006, y, y, 0.72 if not e else 0.44, RUST if not e else GRID)
        for k in (1, 20, 40, 60, 80, 100, 120):
            x = X(k)
            txt(x, 0.227, str(k), 7.2, MUTED, False, "center")
            rule(x, x, y0 - 0.008, y0, 0.6, AXIS)
        rule(x0, x1 + 0.006, y0, y0, 0.6, AXIS)
        txt((x0 + x1) / 2, 0.182, "Optimizer step", 7.75, INK, False, "center")
        for col, style, color in [("before_fraction", "o", BLUE), ("after_fraction", "s", INK)]:
            for d in sorted(rows, key=lambda t: t[col]):
                val = d[col]
                breach = val > 1
                dx = (SEEDS.index(d["seed"]) - 1) * 0.29
                point(
                    X(d["step"] + dx),
                    Y(log10(val)),
                    RUST if breach else color,
                    "D" if breach else style,
                    3.8 if breach else 2.65,
                    col == "after_fraction",
                )
        xl, xr = 0.638, 0.978
        title(xl, 0.947, "b", "Stored ratio in the last three steps")
        txt(xl, 0.872, "Seed", 7.3, MUTED)
        cols = ((0.797, 118), (0.888, 119), (xr, 120))
        for x, label in cols:
            txt(x, 0.872, label, 7.3, MUTED, False, "right")
        rule(xl, xr, 0.844, 0.844)
        for j, seed in enumerate(SEEDS):
            sample = [r for r in rows if r["seed"] == seed]
            y = 0.8 - 0.058 * j
            txt(xl, y, str(seed))
            tail = {r["step"]: r for r in sample if r["step"] >= 118}
            if not tail:
                txt(0.861, y, "No projection", 7.35, MUTED, False, "center")
            else:
                for pos, i in cols:
                    word = f"{tail[i]['after_fraction']:.3f}" if i in tail else "—"
                    highlight = i in tail and tail[i]["after_fraction"] > 1
                    txt(pos, y, word, 7.5, RUST if highlight else INK, highlight, "right")
        rule(xl, xr, 0.643, 0.643)
        row = max(rows, key=lambda d: d["after_fraction"])
        title(xl, 0.584, "c", "Largest relative residual")
        txt(
            xl, 0.523, f"Seed {row['seed']}   /   step {row['step']}   /   signed terms", 7.1, MUTED
        )
        for j, (field, name) in enumerate(
            (
                ("projected", "Projection"),
                ("addition", "FP32 addition"),
                ("subtraction", "Subtraction"),
                ("stored", "Stored total"),
                ("band", "Absolute limit"),
            )
        ):
            y = 0.454 - 0.06 * j - (0.013 if j >= 3 else 0)
            emph = j == 3
            v = row[field]
            s = f"{v:+.4e}".replace("e-0", "e-").replace("-", "−") if v else "0"
            if field == "band":
                s = "±" + s[1:]
            txt(xl, y, name, 7.5, INK, emph)
            txt(xr, y, s, 7.5, RUST if emph else INK, emph, "right")
            if j == 2:
                rule(xl, xr, y - 0.037, y - 0.037)
        rule(0.023, 0.978, 0.137, 0.137, 0.55, AXIS)
        txt(
            0.023,
            0.089,
            f"All {len(rows)} projected updates. The vertical scale is logarithmic. A ratio above 1 violates the original absolute residual test.",
            7.2,
            MUTED,
        )
        txt(
            0.023,
            0.045,
            "Seeds are slightly offset on the step axis. The six violations near step 120 are shown separately at right.",
            7.2,
            MUTED,
        )
        save(fig, out / "fp32-write")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=REPO / "docs/figures")
    args = p.parse_args()
    points = collect(REPO / PUBLIC)
    source(args.out / "fp32-write.csv", FIELDS, [[r[k] for k in FIELDS] for r in points])
    draw(args.out, points)
