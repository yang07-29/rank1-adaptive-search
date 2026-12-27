"""Render five FiQA2018 figures from the committed reports (Python 3.10+, Matplotlib).

Run at repository root. The optional proof directory receives editable SVGs, a
multipage PDF, and losslessly compressed TIFFs. No downloads or model calls.
"""
import argparse
import csv
import json
from math import fsum, isclose
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle

mpl.rcParams.update({
    "font.family": "sans-serif", "font.size": 8, "axes.linewidth": 0.8,
    "svg.fonttype": "none", "pdf.fonttype": 42, "svg.hashsalt": "rank1-fiqa",
    "axes.spines.right": False, "axes.spines.top": False, "legend.frameon": False,
    "path.simplify": False,
})
FONTS = {f.name for f in font_manager.fontManager.ttflist}
CN = next((name for name in ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC",
                             "PingFang SC", "WenQuanYi Zen Hei") if name in FONTS), None)
LATIN = next(name for name in ("Arial", "Liberation Sans", "DejaVu Sans") if name in FONTS)
W = 1200
WIDTH_MM = 183
PT = WIDTH_MM / 25.4 * 72 / W
INK, GRAY, AXIS, GRID = "#131A27", "#475462", "#95A0AD", "#DBE1E8"
BLUE, RED, PALE, MID = "#254CC5", "#C44320", "#E5EBF3", "#627891"
LIGHTBLUE, LIGHTRED = "#DAE5FF", "#FCE4D8"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def canvas(height):
    if not CN:
        raise RuntimeError("Install Noto Sans CJK SC or another supported Simplified Chinese font.")
    fig = plt.figure(figsize=(WIDTH_MM/25.4, WIDTH_MM/25.4*height/W), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(height, 0))
    ax.set_axis_off()
    return fig, ax


def text(ax, x, y, label, size=21, color=INK, align="left", bold=False):
    font = LATIN if str(label).isascii() else CN
    ax.text(x, y, str(label), family=font, fontsize=size*PT, ha=align, va="center",
            weight="bold" if bold else "normal", color=color, zorder=8)


def line(ax, x, y, end_x, end_y, color=GRID, width=1.4, dash="-", z=2):
    ax.plot([x, end_x], [y, end_y], lw=width*PT, color=color, ls=dash,
            solid_capstyle="butt", zorder=z)


def rect(ax, x, y, width, height, color, z=1):
    ax.add_patch(Rectangle((x, y), width, height, ec="none", fc=color, zorder=z))


def mark(ax, x, y, color, marker="o", size=14, hollow=False, z=5):
    ax.plot(x, y, marker=marker, ms=size*PT, mfc="white" if hollow else color,
            mec=color if hollow else "white", mew=PT*(3 if hollow else 2),
            ls="none", zorder=z)


def panel(ax, x, letter, label):
    text(ax, x, 40, letter, 32, INK, bold=True)
    text(ax, x+36, 41, label, 25, INK, bold=True)


def key(ax, x, y, label, color, marker="o", dash="-"):
    line(ax, x, y, x+41, y, color, 3, dash)
    if marker:
        mark(ax, x+20, y, color, marker, 13)
    text(ax, x+51, y, label, 20, GRAY)


def budget(root):
    """Pair a budget curve with the actual per-query call schedule."""
    metrics = read(root/"17-partial/metrics.json")
    gates = read(root/"13-query-gate/evaluation.json")["budgets"]
    n = metrics["n_queries"]
    require(n == 648 and [g["percent"] for g in gates] == [0, 25, 50, 75, 100], "budget grid")
    fixed = [metrics["systems"][f"distill_k{k}"] for k in range(0, 21, 5)]
    require(all(g["qwen_pairs"] == f["qwen_pairs"] == n*i*5
                for i, (g, f) in enumerate(zip(gates, fixed))), "unequal budgets")
    fixed_y = [v["ndcg@10"] for v in fixed]
    gate_y = [g["ndcg@10"]["disagreement"] for g in gates]
    random_y = [g["ndcg@10"]["random_expected"] for g in gates]
    diff = metrics["comparisons"]["distill_k10:disagreement_half"]
    require(isclose(fixed_y[2]-gate_y[2], diff["delta_ndcg@10"]), "comparison mismatch")
    require(isclose(fixed_y[-1], gate_y[-1]), "full endpoints")
    fig, ax = canvas(492)
    panel(ax, 31, "a", "Qwen 评分预算与排序质量")
    panel(ax, 701, "b", "半量预算下的两种分配方式")
    key(ax, 36, 96, "每题固定篇数", BLUE)
    key(ax, 253, 96, "按分歧选整题", RED, "s", (0, (4, 2)))
    key(ax, 465, 96, "随机选题期望", MID, None, (0, (1, 1.4)))
    xs = [114, 240, 366, 492, 618]

    def y(v):
        return 405-(v-.380)*5910

    for tick in [.38, .39, .40, .41, .42]:
        line(ax, xs[0], y(tick), xs[-1], y(tick), AXIS if tick == .38 else GRID)
        text(ax, 92, y(tick), f"{tick:.2f}", 20, GRAY, "right")
    text(ax, 35, 134, "nDCG@10", 19, GRAY)
    line(ax, xs[2], 134, xs[2], y(.38), AXIS, 1.6, (0, (3, 3)))
    for i, x in enumerate(xs):
        text(ax, x, 432, f"{i*25}%", 21, INK if i == 2 else GRAY, "center", i == 2)
    text(ax, 366, 469, "允许读取的 Qwen 评分占比", 20, GRAY, "center")
    for seq, color, style in [(random_y, MID, (0, (1, 1.4))),
                              (gate_y, RED, (0, (4, 2))), (fixed_y, BLUE, "-")]:
        ax.plot(xs, [y(v) for v in seq], color=color, lw=3.7*PT, ls=style, zorder=3)
    for j, x in enumerate(xs[:-1]):
        mark(ax, x, y(gate_y[j]), RED, "s", 16)
        mark(ax, x, y(fixed_y[j]), BLUE, "o", 15)
    mark(ax, xs[-1], y(fixed_y[-1]), INK, "D", 16)
    text(ax, xs[-1]+11, y(fixed_y[-1])-26, f"{fixed_y[-1]:.5f}", 21, INK, "right", True)
    line(ax, 668, 90, 668, 445)
    # One cell represents one slot in 36 requests. Rows are ordered by disagreement.
    parts = {"distill_k10": [], "disagreement_half": []}
    for row in rows(root/"17-partial/per_query.csv"):
        if row["system"] in parts:
            parts[row["system"]].append(int(row["qwen_pairs"]))
    for idx, (x, label, color, values, score) in enumerate([
        (720, "每题各读 10 篇", BLUE, parts["distill_k10"], fixed_y[2]),
        (968, "半数题读 20 篇", RED, parts["disagreement_half"], gate_y[2]),
    ]):
        require(sorted(values) == ([10]*n if idx == 0 else [0]*(n//2)+[20]*(n//2)), "schedule")
        text(ax, x+99, 98, label, 21, INK, "center", True)
        calls = sorted(values, reverse=True)
        for r in range(n//36):
            block = calls[36*r:36*(r+1)]
            require(min(block) == max(block), "schedule cell is not homogeneous")
            count = sum(block)//36
            for col in range(20):
                rect(ax, x+col*10, 133+r*10, 8.5, 8.5, color if col < count else PALE)
        text(ax, x+99, 350, f"{score:.5f}", 36, color, "center", True)
    text(ax, 943, 399, f"各计 {gates[2]['qwen_pairs']:,} 对，每格 36 对，灰格未评分", 19, GRAY, "center")
    low, high = diff["ci95"]
    text(ax, 943, 447, f"差值 {diff['delta_ndcg@10']:+.5f}    95% CI [{low:+.5f}, {high:+.5f}]",
         19, INK, "center")
    return fig


def unread(root):
    """All positions in the fixed-ten run; a dot is a labeled query-document pair."""
    audit = read(root/"20-unread/summary.json")
    n, ranks, stats = audit["queries"], audit["by_rank"], audit["top10"]
    require([r["rank"] for r in ranks] == list(range(1, 21)), "rank sequence")
    require(all(r["read"]+r["unread"] == n for r in ranks), "incomplete ranks")
    require(sum(r["unread"] for r in ranks[:10]) == stats["unread"], "unread count")
    relevant = [r for r in ranks[:10] if r["unread_relevant"]]
    require(sum(r["unread_relevant"] for r in relevant) == stats["unread_relevant"], "labels")
    fig, ax = canvas(472)
    panel(ax, 31, "a", "各名次中 Qwen 实际评分的占比")
    panel(ax, 788, "b", "未读正例进入前十后的名次")
    rect(ax, 35, 86, 24, 16, BLUE)
    text(ax, 71, 94, "Qwen 实测", 20, GRAY)
    rect(ax, 231, 86, 24, 16, "#CBD6E6")
    text(ax, 268, 94, "学生估计", 20, GRAY)
    text(ax, 742, 94, f"每个名次共 {n} 篇", 20, GRAY, "right")
    left, top, pitch, bottom = 105, 145, 32, 385
    for tick in (0, 25, 50, 75, 100):
        y = bottom - (bottom-top)*tick/100
        text(ax, 87, y, f"{tick}%", 20, GRAY, "right")
        line(ax, left, y, left+pitch*20, y, GRID, 1.3, z=0)
    for i, r in enumerate(ranks):
        x = left + pitch*i
        h = (bottom-top)*r["read"]/n
        rect(ax, x+3, top, pitch-6, bottom-top-h, "#CBD6E6")
        rect(ax, x+3, bottom-h, pitch-6, h, BLUE)
        text(ax, x+pitch/2, 410, str(i+1), 18, GRAY, "center")
    line(ax, left+10*pitch, 129, left+10*pitch, 387, INK, 1.9, (0, (2, 2)))
    text(ax, 424, 447, "最终名次", 19, GRAY, "center")
    text(ax, 980, 94, f"进入前十的 {stats['unread_relevant']} 个标注正例", 20, GRAY, "center")
    for i, r in enumerate(relevant):
        x = 811+(i+.5)*353/len(relevant)
        count = r["unread_relevant"]
        for j in range(count):
            mark(ax, x, bottom-11-j*20, RED, "o", 19)
        text(ax, x, bottom-26-count*20, count, 24, INK, "center", True)
        text(ax, x, 410, r["rank"], 20, GRAY, "center")
    line(ax, 803, bottom, 1163, bottom, AXIS)
    text(ax, 983, 447, "最终名次", 19, GRAY, "center")
    return fig


def transitions(root):
    """Columns give final ranks. Contributions use all 648 queries as denominator."""
    src = read(root/"19-first-hits/summary.json")
    cells, groups, hits = src["matrix"], src["groups"], src["top1"]
    require(src["bands"] == ["1", "2-3", "4-10", "11-20", "miss"], "rank bands")
    require(sum(map(sum, cells)) == src["n_queries"] == 648, "matrix total")
    require(isclose(fsum(g["contribution"] for g in groups.values()), src["ndcg@10"]["delta"]),
            "contribution total")
    fig, ax = canvas(508)
    panel(ax, 31, "a", "首篇相关文档的名次变化")
    panel(ax, 623, "b", "各组对 nDCG@10 总增益的贡献")
    labels = ["1", "2–3", "4–10", "11–20", "未命中"]
    text(ax, 32, 101, "初排名次", 20, GRAY, bold=True)
    text(ax, 342, 93, "学习排序后的名次", 20, GRAY, "center")
    for i, label in enumerate(labels):
        text(ax, 124, 172+i*54, label, 20, GRAY, "right")
        text(ax, 185+i*82, 127, label, 20, GRAY, "center")
        for j, v in enumerate(cells[i]):
            x, y = 146+j*82, 147+i*54
            bg, fg = "#F6F7F9", "#9AA5B1"
            if v:
                if i == j:
                    bg, fg = "#DDE3EC", INK
                elif i > j:
                    bg, fg = LIGHTBLUE, BLUE
                else:
                    bg, fg = LIGHTRED, RED
            rect(ax, x, y, 78, 50, bg)
            text(ax, x+39, y+25, v if v else "–", 23 if v else 19, fg, "center", bool(v))
    for x, label, color in [(104, "升档", LIGHTBLUE), (237, "降档", LIGHTRED), (368, "仍在同档", "#DDE3EC")]:
        rect(ax, x, 450, 24, 18, color)
        text(ax, x+34, 459, label, 19, GRAY)
    text(ax, 624, 106, "首位命中状态", 20, GRAY)
    text(ax, 827, 106, "题数", 20, GRAY, "right")
    text(ax, 1165, 106, "贡献值", 20, GRAY, "right")
    line(ax, 623, 130, 1166, 130)
    zero = 879
    line(ax, zero, 145, zero, 412, AXIS, 1.4)
    keys = [("gained", "新增命中"), ("lost", "丢失命中"), ("retained", "两次都命中"),
            ("other", "均在第 2–20 名"), ("missed", "候选无正例")]
    for i, (key_name, label) in enumerate(keys):
        group = groups[key_name]
        v = group["contribution"]
        y = 172+i*54
        color = BLUE if v > 0 else RED if v < 0 else GRAY
        text(ax, 624, y, label, 20)
        text(ax, 827, y, group["count"], 21, GRAY, "right")
        rect(ax, zero, y-11, v*5200, 22, color)
        text(ax, 1165, y, f"{v:+.5f}" if v else "0.00000", 22, color, "right", True)
    line(ax, 623, 422, 1166, 422)
    share = hits["unchanged_contribution"]/src["ndcg@10"]["delta"]
    text(ax, 624, 458, f"首位命中状态不变的 {hits['unchanged_count']} 题贡献了 {share:.1%}", 21, INK, bold=True)
    return fig


def gains(root):
    """A cumulative hit curve and a bridge of successive, non-causal contrasts."""
    source = rows(root/"06-fiqa-rrf-bf16/eval/per_query.csv")
    control = read(root/"12-weight-control/fiqa.json")
    base = read(root/"06-fiqa-rrf-bf16/eval/summary.json")["systems"]
    values = [base["initial"]["ndcg@10"], control["two_rank_rrf"],
              control["five_equal"], control["five_fitted"]]
    require(isclose(values[-1], base["learned@20"]["ndcg@10"]), "fitted score")
    fig, ax = canvas(490)
    panel(ax, 31, "a", "前 k 名至少命中一篇的查询数")
    panel(ax, 654, "b", "更换特征和拟合权重的增益")
    keys = [("initial", "混合初排", MID, "s"), ("blend@20", "两路等权", RED, "^"),
            ("learned@20", "学习排序", BLUE, "o")]
    left, step = 96, 25.6
    for tick in (200, 250, 300, 350, 400, 450, 500):
        y = 399-(tick-200)*.86
        line(ax, left, y, left+19*step, y, z=0)
        text(ax, 78, y, tick, 19, GRAY, "right")
    top_ten = []
    for idx, (system, name, color, symbol) in enumerate(keys):
        key(ax, 37+idx*185, 97, name, color, symbol)
        part = [r for r in source if r["system"] == system]
        require(len(part) == len({r["qid"] for r in part}) == 648, "query coverage")
        ranks = [int(r["first_rank"] or 21) for r in part]
        counts = [sum(r <= k for r in ranks) for k in range(1, 21)]
        xs = [left+i*step for i in range(20)]
        ys = [399-(v-200)*.86 for v in counts]
        ax.plot(xs, ys, color=color, lw=3*PT, zorder=3)
        for x, y in zip(xs, ys):
            mark(ax, x, y, color, symbol, 11)
        top_ten.append((name, counts[9], color))
    rect(ax, 315, 245, 259, 143, "white")
    text(ax, 335, 264, "前十命中题数", 19, GRAY)
    for i, (name, count, color) in enumerate(top_ten):
        text(ax, 334, 296+i*34, name, 19, GRAY)
        text(ax, 555, 296+i*34, count, 21, color, "right", True)
    for k in [1, 5, 10, 15, 20]:
        text(ax, left+(k-1)*step, 423, k, 20, GRAY, "center")
    text(ax, 340, 460, "截断名次 k", 19, GRAY, "center")
    text(ax, 655, 97, "nDCG@10", 20, GRAY)
    text(ax, 1166, 97, "相邻方法的分差", 19, GRAY, "right")
    xcoords = (707, 835, 963, 1091)
    ycoords = [388-(v-.36)*3570 for v in values]
    for i, (x, y, name) in enumerate(zip(xcoords, ycoords, ("混合初排", "两路等权", "五项等权", "学习排序"))):
        color = BLUE if i == 3 else INK
        if i:
            prev = ycoords[i-1]
            line(ax, xcoords[i-1]+43, prev, x+37, prev, AXIS, 1.5, (0, (3, 2)))
            rect(ax, x-31, y, 62, prev-y, BLUE if i == 3 else "#91A8CD")
            text(ax, x, 457, f"{values[i]-values[i-1]:+.5f}", 20, color, "center", True)
        line(ax, x-43, y, x+43, y, color, 3.5)
        text(ax, x, y-22, f"{values[i]:.5f}", 21, color, "center", True)
        text(ax, x, 421, name, 20, color, "center", i == 3)
    return fig


def swings(root):
    """Integrating each empirical tail count gives its total gain or loss."""
    raw = rows(root/"17-partial/per_query.csv")
    outcome = read(root/"17-partial/metrics.json")["comparisons"]["distill_k10:disagreement_half"]
    methods = ["disagreement_half", "distill_k10", "mean_k10", "full"]
    results = {k: {row["qid"]: row for row in raw if row["system"] == k} for k in methods}
    scores = results["distill_k10"]
    require(all(len(part) == 648 and part.keys() == scores.keys() for part in results.values()), "case coverage")
    diffs = [float(row["ndcg@10"])-float(results["disagreement_half"][q]["ndcg@10"])
             for q, row in scores.items()]
    positive = sorted(v for v in diffs if v > 1e-12)
    negative = sorted(-v for v in diffs if v < -1e-12)
    require(len(positive) == outcome["wins"] and len(negative) == outcome["losses"], "signed counts")
    fig, ax = canvas(480)
    panel(ax, 31, "a", "分差超过各阈值的查询数")
    panel(ax, 674, "b", "三条查询的首篇相关文档名次")
    key(ax, 33, 95, f"提升 {len(positive)} 题", BLUE, None)
    key(ax, 235, 95, f"退步 {len(negative)} 题", RED, None, (0, (4, 2)))
    text(ax, 591, 95, f"持平 {outcome['ties']} 题", 20, GRAY, "right")
    left, bottom, scale = 92, 384, 631
    for tick in (0, 30, 60, 90, 120):
        y = bottom-tick*1.92
        line(ax, left, y, left+.8*scale, y, GRID if tick else AXIS)
        text(ax, 73, y, tick, 19, GRAY, "right")
    for tick in (0, .2, .4, .6, .8):
        text(ax, left+scale*tick, 411, f"{tick:.1f}", 20, GRAY, "center")
    for seq, color, stroke in [(positive, BLUE, "-"), (negative, RED, (0, (3, 1.5)))]:
        xs = [left] + [left+v*scale for v in seq]
        ys = [bottom-i*1.92 for i in range(len(seq), -1, -1)]
        ax.fill_between(xs, ys, bottom, step="post", color=color, alpha=.13, lw=0)
        ax.step(xs, ys, where="post", lw=3*PT, ls=stroke, color=color)
    rect(ax, 289, 140, 305, 96, "white", z=2.5)
    for idx, (seq, label, color) in enumerate([(positive, "平均涨幅", BLUE), (negative, "平均跌幅", RED)]):
        text(ax, 325, 173+idx*40, label, 20, GRAY)
        text(ax, 578, 173+idx*40, f"{fsum(seq)/len(seq):.4f}", 24, color, "right", True)
    text(ax, 344, 450, "单题 nDCG@10 绝对分差阈值", 20, GRAY, "center")
    text(ax, 676, 95, "数值越小，相关文档排得越靠前", 20, GRAY)
    xs = [805, 909, 1013, 1117]
    for x, name in zip(xs, ("整题分配", "固定十篇", "填均值", "全量")):
        text(ax, x, 147, name, 19, GRAY, "center")
    require({x["qid"] for x in outcome["worst"][:2]} == {"3830", "10039"}, "changed case set")
    for i, q in enumerate(("6800", "3830", "10039")):
        ranks = [int(results[k][q]["first_rank"]) for k in methods]
        y0 = 193+87*i
        text(ax, 677, y0+19, "#"+q, 21, INK, bold=True)
        ys = [y0+(r-1)*19 for r in ranks]
        line(ax, 673, y0-23, 1167, y0-23)
        ax.plot(xs, ys, color=AXIS, lw=2.3*PT, zorder=3)
        for x, y, r in zip(xs, ys, ranks):
            mark(ax, x, y, BLUE if r == 1 else RED, "o", 37)
            text(ax, x, y, r, 20, "white", "center", True)
    text(ax, 676, 450, "固定十篇与填均值使用相同的十个分数", 19, GRAY)
    return fig


CHARTS = {"flow": transitions, "gains": gains, "budget": budget, "swings": swings, "unread": unread}


def pdf_page(fig, name, index, book, root):
    """Add a short standalone caption outside the GitHub plot for the print edition."""
    hit = read(root/"19-first-hits/summary.json")["top1"]
    w = read(root/"12-weight-control/fiqa.json")
    gain = w["fitted_minus_equal"]
    stats = read(root/"17-partial/metrics.json")
    diff = stats["comparisons"]["distill_k10:disagreement_half"]
    cost = stats["comparisons"]["distill_k10:full"]
    vol = stats["systems"]["full"]["qwen_pairs"] - stats["systems"]["distill_k10"]["qwen_pairs"]
    mag = read(root/"17-partial/diagnosis.json")["magnitudes"]
    extra = read(root/"20-unread/summary.json")
    t = extra["top10"]
    require(diff["ci95"][0] < 0 < diff["ci95"][1] and diff["delta_ndcg@10"] < 0,
            "Review the comparison caption")
    titles = {
        "flow": (f"首位命中率从 {hit['before']:.2%} 升至 {hit['after']:.2%}",
                 f"混合初排与全量学习排序使用同一候选池。{hit['gained']} 题新增首位命中，{hit['lost']} 题丢失。"
                 f"配对增幅的 95% 区间为 {100*hit['ci95'][0]:.2f} 至 {100*hit['ci95'][1]:.2f} 个百分点。"),
        "gains": (f"五项等权已达 {w['five_equal']:.5f}，拟合权重再提升 {gain['delta_ndcg@10']:.5f}",
                  "两路等权同时用了混合初排与 Qwen 名次。最后一步固定全部特征，权重拟合增益的 95% 配对区间为 "
                  f"[{gain['ci95'][0]:.5f}, {gain['ci95'][1]:.5f}]。"),
        "budget": (f"每题读十篇，较全量少用 {vol:,} 对评分",
                   f"固定十篇比全量低 {-cost['delta_ndcg@10']:.5f}。同预算主对照的区间跨零。"
                   "零预算时，只有固定篇数方案仍用学生估分。随机线表示解析期望。"),
        "swings": (f"固定十篇多赢 {diff['wins']-diff['losses']} 题，平均分仍低 {-diff['delta_ndcg@10']:.5f}",
                   f"相对按分歧选整题，蓝色曲线下面积为 {mag['total_gain']:.4f}，橙色为 {-mag['total_loss']:.4f}。"
                   "右图选取一条改善与两条最大退步案例，数字表示名次。"),
        "unread": (f"前十命中从 {t['hit_before']} 题增加到 {t['hit_after']} 题",
                   f"两种方法给相同十篇打分。允许未读候选进入前十后，{t['gained']} 题新增命中，{t['lost']} 题丢失。"
                   f"双侧精确 McNemar 检验 p = {extra['paired']['p_value']:.3f}。"),
    }
    height = fig.axes[0].get_ylim()[0]
    total = 707
    fig.set_figheight(WIDTH_MM/25.4 * total/W)
    fig.axes[0].set_position([0, (total-height-115)/total, 1, height/total])
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(total, 0), frameon=False)
    ax.set_axis_off()
    title, caption = titles[name]
    text(ax, 31, 29, "RANK1    /    FiQA2018     •     648 条查询", 18, GRAY, bold=True)
    text(ax, 1166, 29, f"{index:02}   /   {len(titles):02}", 19, GRAY, "right")
    text(ax, 30, 75, title, 33, INK, bold=True)
    line(ax, 31, 110, 1166, 110, INK, 2)
    line(ax, 31, 633, 1166, 633)
    text(ax, 31, 664, caption, 17, GRAY)
    book.savefig(fig)


def save(root, out, proof):
    out.mkdir(exist_ok=True, parents=True)
    if proof:
        proof.mkdir(exist_ok=True, parents=True)
        book = PdfPages(proof/"rank-results.pdf", metadata={"CreationDate": None, "Title": "Rank1 / FiQA2018"})
    for index, (name, fn) in enumerate(CHARTS.items(), 1):
        fig = fn(root)
        fig.savefig(out/f"rank-{name}.png", dpi=360)
        if proof:
            fig.savefig(proof/f"rank-{name}.svg", metadata={"Date": None})
            fig.savefig(proof/f"rank-{name}.tif", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
            pdf_page(fig, name, index, book, root)
        plt.close(fig)
    if proof:
        book.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    parser.add_argument("--out", type=Path, default=Path("docs"))
    parser.add_argument("--proof", type=Path)
    args = parser.parse_args()
    save(args.reports, args.out, args.proof)
