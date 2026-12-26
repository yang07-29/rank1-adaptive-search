"""Render a paired effects plot from comparison reports, using only the standard library."""
from pathlib import Path
import argparse
import json
import math


def plot(root):
    rows = []
    for key, name in [("scifact", "SciFact"), ("fiqa", "FiQA2018")]:
        for path, label in [("dense-vs-bm25", "BGE vs BM25"), ("rrf-vs-bm25", "RRF vs BM25"),
                            ("rrf-vs-dense", "RRF vs BGE")]:
            obj = json.loads((root / f"02-{key}-hybrid" / path / "comparison.json").read_text())
            if obj["resamples"] != 5000 or obj["sign"] != "experiment minus reference":
                raise ValueError("Inconsistent comparison protocol")
            v = obj["metrics"]["ndcg@10"]
            rows.append((name, obj["n_queries"], label, v["delta"], *v["ci95"]))
    low = math.floor(min([0] + [a for *_, a, b in rows]) * 20) / 20
    high = math.ceil(max([0] + [b for *_, a, b in rows]) * 20) / 20
    if low == high:
        low, high = -.05, .05
    def x(v):
        return 282 + 412 * (v-low) / (high-low)
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="416" viewBox="0 0 1000 416" role="img" aria-labelledby="title desc">',
             '<title id="title">Change in first-stage nDCG@10</title>',
             '<desc id="desc">Paired 95% query bootstrap intervals for BGE and reciprocal rank fusion.</desc>',
             '<rect width="1000" height="416" rx="14" fill="#f8fafc"/>',
             '<g font-family="Inter,Segoe UI,Arial,sans-serif" fill="#0f2437">']
    def text(xx, yy, content, size=15, weight=400, color="#0f2437", anchor="start"):
        parts.append(f'<text x="{xx:.2f}" y="{yy}" font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{anchor}">{content}</text>')
    def line(x1, y1, x2, y2, color, width=1):
        parts.append(f'<path d="M{x1:.2f} {y1} L{x2:.2f} {y2}" stroke="{color}" stroke-width="{width}"/>')
    text(24, 35, "First-stage retrieval  /  Change in nDCG@10", 22, 700)
    text(24, 61, "Each row compares the same queries. Positive values favor the first method.", 15, 400, "#43596d")
    text(24, 98, "Corpus", 14, 600)
    text(134, 98, "Comparison", 14, 600)
    text(738, 98, "Change      [95% paired interval]", 14, 600)
    for tick in range(round(low * 20), round(high * 20)+1):
        u = tick / 20
        line(x(u), 113, x(u), 361, "#74869a" if tick == 0 else "#dae3eb", 1.7 if tick == 0 else 1)
        text(x(u), 98, f"{u:.2f}", 13, 400, "#43596d", "middle")
    for index, (name, count, label, delta, a, b) in enumerate(rows):
        yy = 133 + 40 * index + (10 if index >= 3 else 0)
        if index in (0, 3):
            text(24, yy+4, name, 16, 700)
            text(24, yy+26, f"n = {count}", 14, 400, "#43596d")
        if index == 3:
            line(24, yy-25, 976, yy-25, "#c4d2dc")
        color = "#116962" if a>0 else "#a73f24" if b<0 else "#4e6385"
        text(134, yy+5, label, 15)
        line(x(a), yy, x(b), yy, color, 3)
        for v in (a, b):
            line(x(v), yy-5, x(v), yy+5, color, 2)
        parts.append(f'<circle cx="{x(delta):.2f}" cy="{yy}" r="6" fill="{color}" stroke="white" stroke-width="1.5"/>')
        text(738, yy+5, f"{delta:+.4f}", 16, 700, color)
        text(820, yy+5, f"[{a:+.4f}, {b:+.4f}]", 15)
    text(24, 394, "5,000 paired resamples per comparison. Intervals are unadjusted for multiple comparisons.", 14, 400, "#43596d")
    return "\n".join([*parts, "</g>", "</svg>", ""])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reports", type=Path, default=Path("reports"))
    p.add_argument("--out", type=Path, default=Path("docs/retrieval.svg"))
    args = p.parse_args()
    args.out.write_text(plot(args.reports), encoding="utf-8", newline="\n")
