"""Draw the SciFact Rank1 score replay and matched-budget contrasts as an SVG."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from xml.sax.saxutils import escape


METHODS = {
    "fixed@20": "固定 20 篇",
    "fixed@36": "固定 36 篇",
    "adaptive": "分差路由",
    "random_expected": "随机分配期望",
    "policy": "学习路由（折外）",
    "fixed@100": "固定 100 篇",
}
CONTROLS = ("fixed@36", "adaptive", "random_expected")
INK, MUTED, RULE = "#102d42", "#485e71", "#d7e2e9"
TEAL, NEUTRAL, RUST = "#006b63", "#405f86", "#a04326"


def read_reports(reports):
    root = reports / "07-scifact-replay"
    inputs = [(root / k / "summary.json").read_bytes() for k in ("controls", "oof")]
    controls, oof = map(json.loads, inputs)
    hashes = [hashlib.sha256(b).hexdigest() for b in inputs]
    n = controls["n_queries"]
    if (not n or n != oof["n_queries"] or controls["mode"] != "rerank"
            or oof["mode"] != "rerank" or controls["policy"]["matched_uniform"] != "fixed@36"
            or any(not controls["sha256"].get(k) or controls["sha256"][k] != oof["sha256"][k]
                   for k in ("run", "scores", "qrels"))):
        raise ValueError("Replay requires the same queries, scores and judgments")
    rows = {k: (oof if k == "policy" else controls)["systems"][k] for k in METHODS}
    for key, row in rows.items():
        expected = n * int(key.split("@")[1]) if key.startswith("fixed@") else n * 36
        if (row["planned_pairs"] != expected or row["scored_pairs"] != expected
                or not 0 <= row["ndcg@10"] <= 1 or row["tokens"] is None
                or not math.isfinite(row["tokens"]) or row["tokens"] < 0):
            raise ValueError(f"Incomplete or inconsistent model replay for {key}")
    effects = {}
    counts = set()
    for key in CONTROLS:
        report = json.loads((root / f"vs-{key}" / "comparison.json").read_bytes())
        cond = report["conditions"]
        m = report["metrics"]["ndcg@10"]
        delta, (lo, hi) = m["delta"], m["ci95"]
        before, after = rows[key]["ndcg@10"], rows["policy"]["ndcg@10"]
        if (report["reference"] != key or report["experiment"] != "policy"
                or report["sign"] != "experiment minus reference" or report["n_queries"] != n
                or [report["reference_report"], report["experiment_report"]] != hashes
                or not all(cond[k] for k in ("same_run", "same_mode", "same_score_cache"))
                or cond["planned_pairs"] != [n * 36, n * 36] or report["resamples"] <= 0
                or not -1 <= lo <= hi <= 1
                or not all(math.isclose(a, b, rel_tol=0, abs_tol=1e-10)
                           for a, b in ((before, m["before"]), (after, m["after"]),
                                        (after - before, delta)))):
            raise ValueError(f"Mismatched or stale paired comparison for {key}")
        counts.add(report["resamples"])
        # Eliminate machine noise such as -7e-18, never print it as '-0.0000'.
        effects[key] = tuple(0.0 if abs(v) < 1e-12 else v for v in (delta, lo, hi))
    if len(counts) != 1:
        raise ValueError("Comparison resample counts differ")
    return n, rows, effects, counts.pop()


def axis_radius(effects):
    extent = max(abs(v) for values in effects.values() for v in values)
    if not extent:
        return 0.001
    scale = 10 ** math.floor(math.log10(extent))
    return next(k * scale for k in (1, 1.25, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10, 12)
                if k * scale >= 1.06 * extent)


def signed(value):
    if value == 0:
        return "0"
    if abs(value) < 1e-5:
        s = f"{value:+.2e}".replace("e-0", "e-")
    else:
        s = f"{value:+.5f}"
    return s.replace("-", "−")


def plot(reports):
    n, rows, effects, resamples = read_reports(reports)
    radius = axis_radius(effects)
    max_tokens = max(1, *(row["tokens"] for row in rows.values()))
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="532" '
        'viewBox="0 0 1120 532" role="img" aria-labelledby="title desc">',
        '<title id="title">SciFact 上 Rank1 等预算重排回放</title>',
        f'<desc id="desc">共 {n} 条查询。表格给出六种方案的排序质量、文档对数和生成量。'
        '右图比较学习路由相对三种等预算对照的平均差值及其 95% 配对区间。</desc>',
        '<rect x="0.5" y="0.5" width="1119" height="531" rx="15" fill="#f8fafc" stroke="#d8e2e9"/>',
        '<g font-family="Segoe UI, Microsoft YaHei, PingFang SC, Noto Sans CJK SC, sans-serif" '
        'style="font-variant-numeric:tabular-nums">',
    ]

    def text(x, y, s, size=16, color=INK, weight=400, anchor="start"):
        parts.append(f'<text x="{x:g}" y="{y:g}" font-size="{size}" fill="{color}" '
                     f'font-weight="{weight}" text-anchor="{anchor}">{escape(str(s))}</text>')

    def line(x1, y1, x2, y2, color=RULE, width=1):
        parts.append(f'<path d="M{x1:.2f},{y1} L{x2:.2f},{y2}" stroke="{color}" '
                     f'stroke-width="{width}" fill="none"/>')

    def rect(x, y, w, h, color, r=4):
        parts.append(f'<rect x="{x}" y="{y}" width="{w:.2f}" height="{h}" rx="{r}" fill="{color}"/>')

    text(30, 42, "SciFact  ·  Rank1 重排预算回放", 26, INK, 700)
    text(1090, 40, f"{n:,} 条查询   /   相同模型分数", 16, MUTED, 500, "end")
    text(30, 75, f"每种等预算方案都处理 {n * 36:,} 个查询与文档配对，平均每条查询重排 36 篇。固定 20 篇和 100 篇作为额外对照。", 17, MUTED)
    line(30, 94, 1090, 94)
    line(566, 115, 566, 425)
    text(30, 132, "排序质量与生成量", 20, INK, 700)
    text(30, 166, "重排方案", 15, MUTED, 600)
    for x, label in [(231, "文档对"), (328, "nDCG@10"), (535, "生成 token 总数")]:
        text(x, 166, label, 15, MUTED, 600, "end")
    line(30, 178, 535, 178)
    for i, (key, label) in enumerate(METHODS.items()):
        y = 201 + i * 40
        row = rows[key]
        learned = key == "policy"
        if learned:
            rect(20, y - 19, 526, 38, "#dcf2ed", 7)
        if i in (1, 5):
            line(30, y - 20, 535, y - 20)
        tone, weight = (TEAL, 700) if learned else (INK, 400)
        text(30, y + 6, label, 16, tone, weight)
        text(231, y + 6, f'{row["planned_pairs"]:,}', 16, tone, weight, "end")
        text(328, y + 6, f'{row["ndcg@10"]:.5f}', 16, tone, weight, "end")
        rect(351, y - 4, 77, 8, "#dbe5eb")
        rect(351, y - 4, 77 * row["tokens"] / max_tokens, 8, TEAL if learned else "#7490a9")
        text(535, y + 6, f'{row["tokens"]:,.0f}', 16, tone, weight, "end")

    text(595, 132, "学习路由相对各对照的 nDCG@10 差值", 20, INK, 700)
    text(595, 163, "点为平均差，横线为 95% 配对区间。正值表示学习路由更高。", 15, MUTED)
    left, right = 612, 1074
    def position(v):
        return (left + right) / 2 + (right - left) / 2 * (v / radius)

    for i, (key, (delta, lo, hi)) in enumerate(effects.items()):
        y = 223 + i * 80
        tone = TEAL if lo > 0 else RUST if hi < 0 else NEUTRAL
        text(595, y - 22, f"对照 · {METHODS[key]}", 16, INK, 600)
        text(858, y - 22, signed(delta), 16, tone, 700, "end")
        text(1090, y - 22, f"[{signed(lo)}, {signed(hi)}]", 15, MUTED, 400, "end")
        line(left, y, right, y, "#d5dfe7", 1.5)
        for factor in (-1, -0.5, 0, 0.5, 1):
            xx = position(factor * radius)
            h = 13 if factor == 0 else 5
            line(xx, y - h, xx, y + h, "#688092" if factor == 0 else "#bfced9", 1.5)
        line(position(lo), y, position(hi), y, tone, 3.5)
        for v in (lo, hi):
            line(position(v), y - 6, position(v), y + 6, tone, 2.5)
        parts.append(f'<circle cx="{position(delta):.2f}" cy="{y}" r="6.5" fill="{tone}" '
                     'stroke="#fff" stroke-width="1.8"/>')
    for factor in (-1, -0.5, 0, 0.5, 1):
        anchor = "start" if factor == -1 else "end" if factor == 1 else "middle"
        xx = 595 if factor == -1 else 1090 if factor == 1 else position(factor * radius)
        text(xx, 422, signed(factor * radius), 14, MUTED, 400, anchor)
    line(30, 444, 1090, 444)
    text(30, 476, f"按查询配对重采样 {resamples:,} 次，固定折外分配。随机分配取所有等配额抽样的解析期望，生成量四舍五入到整数。", 15, MUTED)
    text(30, 505, "文档对数相同，生成 token 数仍可不同。离线分数回放不能衡量线上延迟。", 15, MUTED)
    return "\n".join([*parts, "</g>", "</svg>", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    parser.add_argument("--out", type=Path, default=Path("docs/budget.svg"))
    args = parser.parse_args()
    svg = plot(args.reports)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(svg, encoding="utf-8", newline="\n")
