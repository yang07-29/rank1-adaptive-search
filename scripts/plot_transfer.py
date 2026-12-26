"""Generate a FiQA2018 ranking and ablation plot from validated numeric reports."""
import argparse
from pathlib import Path
import math
from xml.sax.saxutils import escape
from evaluate import read_json, digest


def plot(root):
    folder = root / "10-fiqa-transfer"
    path = root / "06-fiqa-rrf-bf16/eval/summary.json"
    results = read_json(path)
    tabs = results["systems"]
    n = results["n_queries"]
    contrasts = []
    for filename, title in (("learned-vs-blend", "等权名次融合"), ("learned-vs-dense", "单路 BGE"),
                            ("learned-vs-retrieval", "仅用召回特征")):
        obj = read_json(folder / filename / "comparison.json")
        metric = obj["metrics"]["ndcg@10"]
        if not (obj["experiment_report"] == digest(path) and obj["experiment"] == "learned@20"
                and obj["n_queries"] == n == 648 and obj["resamples"] == 5000
                and math.isclose(metric["after"], tabs["learned@20"]["ndcg@10"])
                and math.isclose(metric["delta"], metric["after"] - metric["before"])):
            raise ValueError(f"Unmatched evidence: {filename}")
        contrasts.append((title, metric))
    rows = [("混合初排", tabs["initial"]["ndcg@10"]), ("仅按分类器排序", tabs["rerank@20"]["ndcg@10"]),
            ("仅用召回特征", contrasts[2][1]["before"]), ("等权名次融合", contrasts[0][1]["before"]),
            ("单路 BGE", contrasts[1][1]["before"]), ("学习全部特征", tabs["learned@20"]["ndcg@10"])]
    ink, muted, green, line = "#102d42", "#496175", "#006b63", "#d5e2e9"
    items = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 500" width="1120" height="500" role="img">',
             '<title>在 SciFact 拟合，冻结参数后迁移到 FiQA2018</title>',
             '<rect width="1120" height="500" rx="14" fill="#f7fafc"/>',
             '<g font-family="Segoe UI,Microsoft YaHei,PingFang SC,Noto Sans CJK SC,sans-serif">']

    def label(x, y, value, size=16, color=ink, bold=False, end=False):
        items.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{700 if bold else 400}" '
                     f'text-anchor="{"end" if end else "start"}">{escape(value)}</text>')

    def bar(x, y, width, height, color, radius=0):
        items.append(f'<rect x="{x:.2f}" y="{y}" width="{width:.2f}" height="{height}" rx="{radius}" fill="{color}"/>')

    label(30, 43, "学到的排序规则能否迁移到金融问答？", 26, bold=True)
    label(1090, 42, "FiQA2018    /    648 条查询", 17, muted, end=True)
    label(30, 78, "仅用 SciFact 标注拟合，冻结后评估。分类器和两种融合方法共用同一批 12,960 个分数。", 17, muted)
    bar(30, 98, 1060, 1, line)
    bar(525, 119, 1, 275, line)
    label(30, 140, "各方案的 nDCG@10", 20, bold=True)
    label(557, 140, "学习全部特征相对三个对照的差值", 20, bold=True)
    for i, (name, value) in enumerate(rows):
        y = 183 + 39*i
        highlight = i == len(rows)-1
        color = green if highlight else ink
        if highlight:
            bar(20, y-25, 483, 36, "#daf2eb", 6)
        label(30, y, name, color=color, bold=highlight)
        bar(176, y-11, 210, 9, "#dfebf0", 4)
        bar(176, y-11, 210 * value / .45, 9, green if highlight else "#7a99ac", 4)
        label(489, y, f"{value:.5f}", 17, color, highlight, True)
    lo = min([0.0] + [m["ci95"][0] for _, m in contrasts])
    hi = max([0.0] + [m["ci95"][1] for _, m in contrasts])
    lower, upper = min(-.005, lo-.002), max(.005, hi+.002)
    def x(v):
        return 565 + 510 * (v-lower)/(upper-lower)
    for i, (name, m) in enumerate(contrasts):
        y = 188 + 79*i
        a, b = m["ci95"]
        color = green if a > 0 else "#405f86"
        label(557, y, name, 16, ink, True)
        label(840, y, f'{m["delta"]:+.5f}', 17, color, True, True)
        label(1086, y, f"[{a:+.5f}, {b:+.5f}]", 16, muted, False, True)
        bar(565, y+22, 510, 2, line)
        bar(x(0), y+12, 1.6, 22, muted)
        bar(x(a), y+21, x(b)-x(a), 4, color, 2)
        for v in (a, b):
            bar(x(v)-1, y+16, 2, 14, color)
        items.append(f'<circle cx="{x(m["delta"]):.2f}" cy="{y+23}" r="6.4" fill="{color}" stroke="white" stroke-width="2"/>')
    label(round(x(0)-4), 397, "0", 14, muted)
    bar(30, 414, 1060, 1, line)
    label(30, 447, "右图为按查询配对抽样 5,000 次得到的 95% 区间。点为平均差值，零线右侧表示学习全部特征得分更高。", 16, muted)
    label(30, 476, "仅用召回特征的对照移除分类器名次和概率后重新训练。单路 BGE 使用独立候选集，其余方案共享前 20 篇。", 16, muted)
    return "\n".join([*items, "</g></svg>", ""])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reports", type=Path, default=Path("reports"))
    p.add_argument("--out", type=Path, default=Path("docs/transfer.svg"))
    args = p.parse_args()
    args.out.write_text(plot(args.reports), encoding="utf-8", newline="\n")
