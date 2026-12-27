"""Draw the frozen new-domain comparison from independently audited paired data."""
import argparse
import csv
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

from cqa_audit import BASE, audit

INK, MUTED, GRID, TEAL, RUST = "#132B3B", "#485D6C", "#C8D0D4", "#006864", "#A13C21"
WIDTH_MM, HEIGHT_MM = 183, 125


def source():
    report, _ = audit()
    p = report["primary"]
    rows = []
    for name, section in sorted(report["forums"].items(), key=lambda kv: -kv[1]["delta"]):
        rows.append((name, section["scores"]["static"]["ndcg@10"],
                     section["scores"]["context"]["ndcg@10"], section["delta"],
                     section["wins"], section["ties"], section["losses"], "", ""))
    overall = report["overall"]
    rows.append(("All forums", report["scores"]["static"]["ndcg@10"],
                 report["scores"]["context"]["ndcg@10"], p["delta"],
                 overall["wins"], overall["ties"], overall["losses"], *p["stratified_ci"]))
    return rows


def draw(rows):
    available = {f.name for f in font_manager.fontManager.ttflist}
    mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": [
        n for n in ("Arial", "Liberation Sans", "DejaVu Sans") if n in available],
        "font.size": 8, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "svg.hashsalt": "rank1-cqa", "text.color": INK, "axes.unicode_minus": True,
        "figure.facecolor": "white", "savefig.facecolor": "white"})
    fig = plt.figure(figsize=(WIDTH_MM/25.4, HEIGHT_MM/25.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 520), ylim=(355, 0))
    ax.axis("off")
    center, scale = 293, 4050

    def label(x, y, text, align="left", size=8.0, color=INK, bold=False):
        ax.text(x, y, text, ha=align, va="center", fontsize=size, color=color,
                weight="bold" if bold else "normal")

    def rule(y, a=10, b=510, c=GRID, w=0.5):
        ax.plot([a, b], [y, y], color=c, lw=w, zorder=0, solid_capstyle="butt")

    def signed(x):
        return f"{x:+.5f}".replace("-", "−")

    label(10, 12, "CQADupStack", size=10, bold=True)
    label(510, 12, "54 queries per forum   /   10 shared Qwen scores per query", "right", 8, MUTED)
    rule(24, c=INK, w=0.85)
    label(10, 37, "Forum", bold=True)
    label(126, 37, "Static", "right", bold=True)
    label(174, 37, "Dynamic", "right", bold=True)
    label(center, 37, "Dynamic − static   /   nDCG@10", "center", bold=True)
    label(438, 37, "Δ", "right", bold=True)
    label(510, 37, "W / T / L", "right", bold=True)
    rule(49)
    for tick in (-.02, -.01, 0, .01, .02):
        x = center + scale*tick
        ax.plot([x, x], [68, 298], color=MUTED if tick == 0 else GRID, lw=.85 if tick == 0 else .45,
                zorder=0, solid_capstyle="butt")
        label(x, 59, f"{tick:+.2f}".replace("-", "−") if tick else "0", "center", 7.6, MUTED)
    for i, (name, s, d, diff, w, t, loss, lo, hi) in enumerate(rows):
        total = i == 12
        y = 289 if total else 76 + 17*i
        color = INK if total else (TEAL if diff > 0 else RUST)
        label(10, y, name, bold=total)
        label(126, y, f"{s:.5f}", "right", bold=total)
        label(174, y, f"{d:.5f}", "right", bold=total)
        label(438, y, signed(diff), "right", color=color, bold=True)
        label(510, y, f"{w} / {t} / {loss}", "right", bold=total)
        x = center + scale*diff
        if total:
            ax.plot([center + scale*lo, center + scale*hi], [y, y], color=INK, lw=1.35,
                    marker="|", markersize=6, markeredgewidth=1.05)
        else:
            rule(y, center, x, color, .85)
        ax.plot(x, y, marker="D" if total else "o", color=color, ms=5.2 if total else 4.8,
                markeredgewidth=0, linestyle="none")
    rule(275, c=MUTED, w=.65)
    rule(304, c=INK, w=.85)
    low, high = rows[-1][-2:]
    label(10, 318, f"Mean difference {signed(rows[-1][3])}    95% stratified bootstrap interval  "
          f"[{signed(low)}, {signed(high)}]", size=8.1, bold=True)
    label(10, 333, "Dots show forum means. Only the pooled estimate has an interval. "
          "W / T / L count paired query wins, ties and losses.", size=7.6, color=MUTED)
    label(10, 346, "Scores and differences are rounded independently. Zero-hit queries remain in the denominator.",
          size=7.6, color=MUTED)
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=BASE/"docs"/"cqa-transfer.png")
    p.add_argument("--archive", type=Path, help="Also write editable vector files, TIFF and source CSV")
    a = p.parse_args()
    rows = source()
    fig = draw(rows)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=300)
    if a.archive:
        a.archive.mkdir(parents=True, exist_ok=True)
        stem = a.archive / "cqa-transfer"
        with stem.with_suffix(".csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["forum", "static", "context", "difference", "wins", "ties",
                             "losses", "stratified_ci_low", "stratified_ci_high"])
            writer.writerows(rows)
        fig.savefig(stem.with_suffix(".svg"), metadata={"Date": None})
        fig.savefig(stem.with_suffix(".pdf"), metadata={"CreationDate": None})
        fig.savefig(stem.with_suffix(".tiff"), dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


if __name__ == "__main__":
    main()
