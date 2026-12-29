"""Shared page size and safeguards for the research plots (all text remains editable in SVG)."""

import csv
from contextlib import contextmanager
from math import isfinite
from pathlib import Path
import warnings

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.text import Text

from .io import require

INK = "#162B3B"
MUTED = "#475D69"
AXIS = "#81929B"
GRID = "#D6DFE3"
BLUE = "#075987"
RUST = "#AD4527"
WIDTH = 183
DPI = 360


@contextmanager
def sheet(height):
    with (
        mpl.rc_context(
            {
                "figure.facecolor": "white",
                "savefig.facecolor": "white",
                "font.family": "DejaVu Sans",
                "font.size": 8,
                "pdf.fonttype": 42,
                "ps.fonttype": 42,
                "svg.fonttype": "none",
                "svg.hashsalt": "rank1-fields",
                "axes.spines.right": False,
                "axes.spines.top": False,
                "axes.linewidth": 0.6,
                "axes.labelcolor": INK,
                "axes.edgecolor": AXIS,
                "text.color": INK,
                "xtick.color": MUTED,
                "ytick.color": MUTED,
                "xtick.labelsize": 7.25,
                "ytick.labelsize": 7.25,
                "xtick.major.size": 2.6,
                "ytick.major.size": 2.6,
                "xtick.major.width": 0.55,
                "ytick.major.width": 0.55,
                "axes.unicode_minus": True,
                "lines.solid_capstyle": "round",
            }
        ),
        warnings.catch_warnings(),
    ):
        warnings.filterwarnings("error", message="Glyph .* missing from font.*")
        fig = plt.figure(figsize=(WIDTH / 25.4, height / 25.4), dpi=160)
        try:
            yield fig
        finally:
            plt.close(fig)


def number(x, digits=4):
    require(isfinite(x), "Non-finite plot value")
    return f"{x:+.{digits}f}".replace("-", "−")


def source(path, fields, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as dst:
        writer = csv.writer(dst, lineterminator="\n")
        writer.writerow(fields)
        for row in rows:
            require(len(fields) == len(row), "Figure data schema mismatch")
            writer.writerow(row)


def check_text(fig):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    labels = []
    for item in fig.findobj(Text):
        if not item.get_visible() or not item.get_text().strip():
            continue
        box = item.get_window_extent(renderer)
        require(item.get_fontsize() >= 6.5, f"Small text: {item.get_text()}")
        require(
            all(fig.bbox.contains(*p) for p in box.get_points()),
            f"Text outside page: {item.get_text()}",
        )
        for other, label in labels:
            if box.overlaps(other):
                raise ValueError(f"Text collision: {label!r} / {item.get_text()!r}")
        labels.append((box, item.get_text()))
    require(len(labels) >= 5, "No figure labels")
    return len(labels)


def save(fig, stem):
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    n = check_text(fig)
    svg = stem.with_suffix(".svg")
    fig.savefig(svg, metadata={"Date": None})
    # Preserve path commands while keeping the editable source free of line-end spaces.
    lines = svg.read_text(encoding="utf-8").splitlines()
    svg.write_text("".join(t.rstrip() + "\n" for t in lines), encoding="utf-8", newline="\n")
    fig.savefig(
        stem.with_suffix(".pdf"), metadata={"CreationDate": None, "ModDate": None}
    )
    fig.savefig(stem.with_suffix(".png"), dpi=DPI)
    print(stem.name, "labels verified", n, f"{WIDTH} mm", f"{DPI} dpi")
