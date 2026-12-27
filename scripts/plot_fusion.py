"""Paired fusion contrasts on FiQA2018 (Matplotlib, no model calls).

From the repository root: python scripts/plot_fusion.py
For an archive-only proof: python scripts/plot_fusion.py --archive-only --out artifacts
"""
import argparse
import json
from math import ceil, floor, isclose, isfinite
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
mpl.rcParams.update({"svg.fonttype": "none", "pdf.fonttype": 42, "svg.hashsalt": "rank1-fiqa-fusion"})
from matplotlib import font_manager, pyplot as plt

INK, GRAY, GRID = "#131A27", "#475462", "#DBE1E8"
BLUE, RED, SLATE = "#254CC5", "#C44320", "#627891"
RUNS = (("archive", "archived_bf16", "BF16 archive"), ("fresh", "fresh_fp32", "FP32 rerun"))
# Each contrast uses its own paired interval, including the two direct comparisons.
ROWS = (
    ("anchor:original", "50% BGE mix (primary)", 171, BLUE, "D"),
    ("feedback:original", "Qwen feedback", 214, SLATE, "o"),
    ("dense:original", "BGE + Qwen", 257, SLATE, "o"),
    ("static:original", "Static weights", 343, INK, "s"),
    ("context:original", "Query-specific weights", 386, INK, "s"),
    ("feedback:anchor", "Feedback − 50% mix", 472, RED, "o"),
    ("context:static", "Query-specific − static", 515, RED, "o"),
)


def load(root, runs):
    panels, judgments = [], set()
    for folder, source, label in runs:
        path = root / "23-fusion" / folder / "metrics.json"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Use --archive-only for a BF16 proof.")
        data = json.loads(path.read_text(encoding="utf-8"))
        if (data["source"] != source or data["queries"] != 648 or
                data["primary"] != ROWS[0][0] or
                data["bootstrap"] != {"unit": "query", "resamples": 5000, "seed": 42}):
            raise ValueError(f"Unexpected experiment or bootstrap settings in {path}")
        judgments.add(data["judgments_sha256"])
        systems, values = data["systems"], []
        for key, *_ in ROWS:
            left, right = (systems[k] for k in key.split(":"))
            result = data["comparisons"][key]
            mean, (low, high) = result["delta_ndcg@10"], result["ci95"]
            if not (left["qwen_pairs"] == right["qwen_pairs"] == 6480 and
                    all(isfinite(x) for x in (low, high, mean)) and low <= high and
                    isclose(mean, left["ndcg@10"] - right["ndcg@10"], abs_tol=1e-12) and
                    sum(result[k] for k in ("wins", "ties", "losses")) == 648):
                raise ValueError(f"Inconsistent comparison {key} in {path}")
            values.append((mean, low, high))
        panels.append((label, systems["original"]["ndcg@10"], values))
    if len(judgments) != 1:
        raise ValueError("The runs use different judgments")
    return panels


def plot(panels):
    # Match the 183 mm paper figures. The single-column proof retains the type size.
    width, height = 314 + 443 * len(panels), 648
    pt = 183 / 25.4 * 72 / 1200
    fig = plt.figure(figsize=(width*pt/72, height*pt/72), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(height, 0))
    ax.set_axis_off()
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    family = next(f for f in ("Arial", "Liberation Sans", "DejaVu Sans") if f in fonts)

    def text(x, y, s, size=21, color=INK, bold=False, ha="left", **kwargs):
        scale = 0.89 if family == "DejaVu Sans" else 1.0
        ax.text(x, y, s, size=size*pt*scale, family=family, ha=ha, va="center", color=color,
                weight="bold" if bold else "normal", **kwargs)

    def line(x, y, u, v, color=GRID, lw=1.3):
        ax.plot([x, u], [y, v], lw=lw*pt, color=color, solid_capstyle="butt")

    def signed(value, digits=5):
        return f"{value:+.{digits}f}".replace("-", "−") if value else "0"

    text(24, 33, "Mean change in nDCG@10", 27, bold=True)
    text(width-24, 34, "FiQA2018  ·  648 queries", 21, GRAY, ha="right")
    line(24, 62, width-24, 62, INK, 1.8)
    for y, heading in [(130, "Against original fusion"), (302, "With FiQA training labels"),
                       (431, "Direct comparisons")]:
        text(24, y, heading, 21, bold=True)
    for k, label, y, color, _ in ROWS:
        main = k == ROWS[0][0]
        text(35, y, label, 21, BLUE if main else GRAY, main)

    # An identical linear range for both precisions, with space to the left of zero.
    ends = [v for _, _, values in panels for triple in values for v in triple]
    lo = min(-1, floor((min(ends)-.0008)*200))
    hi = max(5, ceil((max(ends)+.0008)*200))
    for j, (label, baseline, values) in enumerate(panels):
        left = 326 + 443*j
        right = left + 302

        def pos(v):
            return left + (v*200-lo)/(hi-lo)*(right-left)

        text(left-9, 93, label, 23, bold=True)
        text(right+99, 93, f"Original {baseline:.5f}", 20, GRAY, ha="right")
        if j:
            line(left-26, 77, left-26, 572)
        for i in range(lo, hi+1):
            x = pos(i/200)
            line(x, 121, x, 543, GRAY if i == 0 else GRID, 2 if i == 0 else 1)
            if i == lo or i % 2 == 0:
                text(x, 562, signed(i/200, 3), 18, INK if i == 0 else GRAY, i == 0, "center")
        line(left, 543, right, 543, GRAY)
        for (key, _, y, color, marker), (mean, low, high) in zip(ROWS, values):
            main = key == ROWS[0][0]
            line(pos(low), y, pos(high), y, color, 3.8 if main else 3)
            for x in (pos(low), pos(high)):
                line(x, y-6, x, y+6, color, 2)
            ax.plot(pos(mean), y, marker, mfc=color, mec="white", mew=1.6*pt,
                    ms=(17 if main else 15)*pt, zorder=4)
            text(right+99, y, signed(mean), 21, color if main else INK, main, "right")
            # The short intervals can cross zero by less than half a tick.
            if not key.endswith(":original") and pos(high) < right-174:
                ci = f"[{low:.5f}, {high:.5f}]".replace("-", "−")
                text(right-3, y, ci, 18, RED, ha="right",
                     bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6})
    line(24, 589, width-24, 589)
    text(24, 616, "95% paired bootstrap CIs  ·  5,000 resamples  ·  10 Qwen scores per query", 19, GRAY)
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reports", type=Path, default=Path("reports"))
    ap.add_argument("--out", type=Path, default=Path("docs"))
    ap.add_argument("--proof", type=Path, help="Also export vector PDF/SVG and a 600 dpi TIFF")
    ap.add_argument("--archive-only", action="store_true", help="Generate a separate BF16 proof")
    args = ap.parse_args()
    panels = load(args.reports, RUNS[:1] if args.archive_only else RUNS)
    target = args.out / ("rank-fusion-archive.png" if args.archive_only else "rank-fusion.png")
    target.parent.mkdir(parents=True, exist_ok=True)
    fig = plot(panels)
    fig.savefig(target, dpi=360)
    if args.proof:
        args.proof.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.proof/f"{target.stem}.svg", metadata={"Date": None})
        fig.savefig(args.proof/f"{target.stem}.pdf", metadata={"CreationDate": None})
        fig.savefig(args.proof/f"{target.stem}.tif", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    print(target)


if __name__ == "__main__":
    main()
