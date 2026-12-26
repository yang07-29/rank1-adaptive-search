"""Silent replay of verified FiQA scores. Run with python scripts/render_demo.py --out demo.mp4.

The Chinese captions and short topic descriptions are editorial. No raw corpus text
or model output is distributed. Rankings are reconstructed by replay_transfer.py.
"""
import argparse
import math
import os
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path
from statistics import fmean

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (QColor, QFont, QFontDatabase, QFontMetricsF, QGuiApplication,
                           QImage, QPainter, QPainterPath, QPen)

from replay_transfer import reconstruct, read_json, require

ROOT = Path(__file__).resolve().parents[1] / "reports"
W, H, FPS, SECONDS = 1920, 1080, 25, 46
PAPER, INK, MUTED, FAINT = "#fdfdfc", "#172431", "#536475", "#d5dde3"
BLUE, RUST, SUBTLE = "#124f99", "#b03f20", "#96a6b4"
SYSTEMS = ("initial", "blend@20", "learned@20")
METHODS = ("混合初排", "等权融合", "学习排序")
CASES = (
    ("6800", "不住在美国，如何参与美股新股申购？", BLUE, (9.0, 13.6)),
    ("4968", "没有新消息，为什么低价股还会剧烈波动？", RUST, (22.6, 26.4)),
)
TOPICS = {
    "44461": "上市首日买入股票的价格",
    "99472": "券商提供的新股发行日历",
    "591436": "新股上市当天的公开市场交易",
    "147792": "二级市场买入价与发行价的区别",
    "243115": "投资银行在新股发行中的角色",
    "432727": "私人股权交易的合同与限制",
    "200894": "新股首日的供需与开盘价",
    "35191": "境外投资者的开户与新股申购资格",
    "118232": "预期现金流与公司股票估值",
    "387022": "微型企业的经营风险与股价波动",
    "396633": "消息公布前暂停交易的原因",
    "279169": "高频交易对市场流动性的影响",
    "121886": "买卖双方的供需如何影响股价",
    "63044": "利用微小价差交易的成本",
    "261640": "成交量对低流通股价格的影响",
    "165163": "整体市场情绪对个股的影响",
    "514500": "低股价与交易所的退市条件",
    "535613": "隔夜消息以外的股价变动因素",
}
CAPTIONS = (
    (0, "蓝色标出的是相关回答。混合检索把它排在第 14 名。"),
    (4.4, "语义检索把它排在首位，关键词检索的前 100 篇里却找不到它。"),
    (9.0, "把初排和分类器的名次等权融合，它升到了第 6 名。"),
    (13.6, "排序器综合检索名次和模型分数，把它排到了第 1 名。"),
    (18.6, "再看一个问题。橙色标出的相关回答，初排在第 2 名。"),
    (22.6, "等权融合把它推到了第 1 名。"),
    (26.4, "学习排序却把两篇未标注的回答排在了它前面。"),
    (30.8, "用科学文献构造 5,606 个偏好对，训练好排序器后固定参数。"),
    (35.8, "换到金融问答，648 条查询中有 167 条改善，100 条退步。"),
    (40.6, "复用同一批模型分数，平均 nDCG@10 从 0.3983 提升到 0.4209。"),
)


def ease(x):
    x = max(0., min(1., x))
    return x * x * (3 - 2 * x)


def mix(a, b, f):
    return a + (b - a) * f


def pos(rank):
    return mix(312, 623, (rank - 1) / 19)


def prepare():
    results = reconstruct(ROOT, "fiqa")
    aux = ROOT / "11-pairwise"
    places = read_json(aux / "fiqa/positions.json")
    fit = read_json(aux / "model.json")["full"]
    require(fit["pairs"] == 5606 and fit["queries"] == 300, "Update training caption")
    check = read_json(ROOT / "10-fiqa-transfer/learned-vs-blend/comparison.json")
    require(check["conditions"]["same_score_cache"], "Different score caches")
    for i, (q, _, _, _) in enumerate(CASES):
        orders, labels, _ = results[q]
        d, = labels
        require([orders[key].index(d)+1 for key in SYSTEMS] == [[14, 6, 1], [2, 1, 3]][i],
                "Caption no longer matches the case")
        for key in SYSTEMS:
            require(set(orders[key][:6]) <= TOPICS.keys(), "Missing document description")
    deltas = [(s[SYSTEMS[2]]["ndcg@10"] - s[SYSTEMS[1]]["ndcg@10"], q)
              for q, (_, _, s) in results.items()]
    counts = tuple(sum((v > 0) - (v < 0) == sign for v, _ in deltas) for sign in (1, 0, -1))
    stat = check["metrics"]["ndcg@10"]
    require(counts == (167, 381, 100) == tuple(stat[k] for k in ("wins", "ties", "losses")),
            "Update distribution captions")
    for key, metric in zip(SYSTEMS[1:], ("before", "after")):
        require(math.isclose(fmean(v[2][key]["ndcg@10"] for v in results.values()), stat[metric]),
                "Mean score changed")
    require(round(stat["before"], 4) == .3983 and round(stat["after"], 4) == .4209,
            "Update aggregate caption")
    return results, places, sorted(deltas, reverse=True), stat


@lru_cache(maxsize=None)
def font(size, bold, family, italic):
    f = QFont(family)
    f.setPixelSize(size)
    f.setWeight(QFont.Weight.Bold if bold else QFont.Weight.Normal)
    f.setItalic(italic)
    f.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
    return f


def txt(p, x, y, value, size=24, color=INK, bold=False, align="left", family=None, italic=False):
    value = str(value)
    face = font(size, bold, family or (LATIN if value.isascii() else CN), italic)
    if align != "left":
        x -= QFontMetricsF(face).horizontalAdvance(value) * (1 if align == "right" else .5)
    p.setPen(QColor(color))
    p.setFont(face)
    p.drawText(QPointF(x, y), value)


def box(p, x, y, w, h, color):
    p.fillRect(QRectF(x, y, w, h), QColor(color))


def line(p, x, y, x2, y2, color=FAINT, width=1.2):
    p.setPen(QPen(QColor(color), width))
    p.drawLine(QPointF(x, y), QPointF(x2, y2))


def dot(p, x, y, r, color):
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(color))
    p.drawEllipse(QPointF(x, y), r, r)
    p.setBrush(Qt.BrushStyle.NoBrush)


def chrome(p, t, scene, accent):
    txt(p, 74, 62, "Rank1", 37, INK, True, family=SERIF, italic=True)
    line(p, 213, 34, 213, 64)
    txt(p, 239, 58, "金融问答检索与重排", 23, INK, True)
    label = ("FiQA2018    /    评分回放       01    问题 6800",
             "FiQA2018    /    评分回放       02    问题 4968",
             "FiQA2018    /    全量评测       03    冻结迁移")[scene]
    txt(p, 1528, 58, label, 21, MUTED, align="right")
    line(p, 74, 89, 1528, 89, "#b7c3cc", 1.4)
    box(p, 0, 781, 1600, 119, "#f0f3f5")
    caption = next(text for start, text in reversed(CAPTIONS) if start <= t)
    txt(p, 800, 848, caption, 33, INK, True, "center")
    box(p, 0, 894, 1600, 6, "#dde4e8")
    box(p, 0, 894, 1600 * (t+1/FPS) / SECONDS, 6, accent)
    for start in (18.6, 30.8):
        box(p, 1600 * start / SECONDS, 894, 5, 6, PAPER)


def shortlist(order, d):
    return order[:5] + [d if d not in order[:5] else order[5]]


def ranking(p, stage, orders, selected, accent):
    """Move the judged answer continuously. Crossfade titles that swap rows."""
    left, right, y0, step = 74, 843, 294, 60
    cols = (148, 354, 560)
    active = round(stage)
    for j, name in enumerate(METHODS):
        txt(p, cols[j], 229, name, 26, accent if j == active else MUTED, j == active, "center")
    line(p, left, 246, right, 246)
    box(p, cols[0] + 206 * stage - 74, 243, 148, 4, accent)
    txt(p, 110, 280, "名次", 19, MUTED, align="center")
    txt(p, 166, 280, "回答主题（中文概述）", 19, MUTED)
    txt(p, right - 16, 280, "文档编号", 19, MUTED, align="right")
    for i in range(7):
        line(p, left, y0 + step*i, right, y0 + step*i, "#dfe6ea")
    j = min(1, int(stage))
    f = stage - j
    a, b = orders[SYSTEMS[j]], orders[SYSTEMS[j+1]]
    la, lb = shortlist(a, selected), shortlist(b, selected)

    def row(doc, index, rank, opacity):
        if opacity <= .001:
            return
        p.save()
        p.setOpacity(p.opacity() * opacity)
        sel = doc == selected
        y = y0 + step * index
        if not sel and abs(index-round(index)) > .05:
            box(p, left, y+8, right-left, step-16, PAPER)
        if sel:
            box(p, left, y, right-left, step, "#e5effa" if accent == BLUE else "#f9eae4")
            box(p, left, y, 5, step, accent)
            if rank == 14:
                txt(p, right-137, y+38, "跳过第 6 至 13 名", 16, MUTED, align="right")
        txt(p, 110, y+40, rank, 28, accent if sel else MUTED, sel, "center")
        txt(p, 166, y+39, TOPICS[doc], 25, accent if sel else INK, sel)
        txt(p, right-16, y+38, doc, 21, accent if sel else MUTED, sel, "right", MONO)
        p.restore()

    src, dst = la.index(selected), lb.index(selected)
    focus = mix(src, dst, f)
    # Draw each document only once, even when two rows exchange places.
    movers = []
    for doc in sorted((set(la) | set(lb)) - {selected}):
        old = la.index(doc) if doc in la else 6
        new = lb.index(doc) if doc in lb else 6
        index = mix(old, new, f)
        alpha = min(ease(6-index), ease((abs(index-focus)-.62)/.38))
        if old == 6:
            alpha *= ease((f-.42)/.4)
        if new == 6:
            alpha *= 1-ease((f-.18)/.4)
        movers.append((abs(old-new), index, doc, alpha))
    shown = []
    for _, index, doc, alpha in sorted(movers):
        for other in shown:
            alpha *= ease((abs(other-index)-.52)/.42)
        if alpha > .18:
            shown.append(index)
        if index <= 5.06 and alpha > .10:
            rank = round(index)+1 if abs(index-round(index)) < .35 else ""
            row(doc, index, rank, alpha)
    rank_a, rank_b = a.index(selected)+1, b.index(selected)+1
    number = rank_a if f < .5 else rank_b
    if src != dst and .075 < f < .925:
        number = "↑" if rank_a > rank_b else "↓"
    row(selected, focus, number, 1)


def trajectory(p, t, orders, d, stage, accent):
    xs = (1000, 1232, 1464)
    txt(p, 912, 229, "20 篇候选的名次", 25, INK, True)
    dot(p, 1323, 220, 7, accent)
    txt(p, 1343, 228, f"标注回答  {d}", 20, accent, True)
    line(p, 912, 246, 1528, 246)
    for r in (1, 5, 10, 15, 20):
        y = pos(r)
        txt(p, 949, y+7, r, 20, MUTED, align="right")
        line(p, 970, y, 1506, y, "#e0e6eb")
    for j, x in enumerate(xs):
        txt(p, x, 279, METHODS[j], 20, INK if stage >= j else MUTED, stage >= j, "center")
        for i in range(1, 21):
            dot(p, x, pos(i), 3.1, "#aebcc7")

    def path(doc, end, color, width):
        ys = [pos(orders[key].index(doc) + 1) for key in SYSTEMS]
        drawing = QPainterPath(QPointF(xs[0], ys[0]))
        for i in range(2):
            # The curve is a smoothstep in y with x linear in time.
            dx = (xs[i+1]-xs[i])/3
            drawing.cubicTo(xs[i]+dx, ys[i], xs[i+1]-dx, ys[i+1], xs[i+1], ys[i+1])
        p.save()
        p.setClipRect(QRectF(xs[0]-4, 285, 4+232*end, 374))
        p.setPen(QPen(QColor(color), width))
        p.drawPath(drawing)
        p.restore()

    reveal = 2*ease((t-.3)/2.7)
    for doc in orders["initial"]:
        if doc != d:
            path(doc, reveal, "#c3ced8", 1.6)
    path(d, stage, accent, 5.5)
    k = int(stage)
    if stage > k:
        ra, rb = [orders[key].index(d)+1 for key in SYSTEMS[k:k+2]]
        dot(p, 1000+232*stage, pos(mix(ra, rb, ease(stage-k))), 8, accent)
    for i, key in enumerate(SYSTEMS):
        if stage < i:
            continue
        rank = orders[key].index(d)+1
        x, y = xs[i], pos(rank)
        dot(p, x, y, 23, PAPER)
        dot(p, x, y, 20, accent)
        txt(p, x, y+8, rank, 23, "#ffffff", True, "center")


def query(p, t, scene, results, places):
    q, question, accent, starts = CASES[scene]
    orders, labels, metrics = results[q]
    d, = labels
    stage = sum(ease((t-start)/1.45) for start in starts)
    elapsed = t - (18.6 if scene else 0)
    txt(p, 73, 163, question, 45, INK, True)
    txt(p, 1528, 158, "Qwen2.5-1.5B  ·  LoRA 微调", 21, MUTED, align="right")
    ranking(p, stage, orders, d, accent)
    trajectory(p, elapsed, orders, d, stage, accent)
    bm25, bge = places[q][d]
    vals = (("关键词检索  BM25", f"第 {bm25} 名" if bm25 else "未进前 100"),
            ("语义检索  BGE", f"第 {bge} 名"),
            ("Qwen 分类器", f"第 {orders['rerank@20'].index(d)+1} 名"))
    line(p, 74, 679, 1528, 679, "#b7c3cc")
    for i, (name, value) in enumerate(vals):
        x = [74, 420, 729][i]
        txt(p, x, 714, name, 19, MUTED)
        txt(p, x, 752, value, 26, accent, True)
        if not scene and i < 2:
            f = ease((t - (6.3 if not i else 4.4))/.6) * (1-ease((t-8.4)/.6))
            box(p, x, 763, f * (134 if not i else 85), 3, accent)
    line(p, 1040, 699, 1040, 755)
    txt(p, 1095, 737, "本条 nDCG@10", 23, MUTED)
    score = metrics[SYSTEMS[round(stage)]]["ndcg@10"]
    txt(p, 1528, 744, f"{score:.4f}", 45, accent, True, "right")


def summary(p, t, deltas, stat):
    txt(p, 73, 163, "从科学文献到金融问答", 45, INK, True)
    txt(p, 1528, 158, "FiQA2018  ·  648 条查询  ·  12,960 个模型分数", 21, MUTED, align="right")
    txt(p, 74, 227, "SciFact", 27, INK, True)
    txt(p, 191, 227, "300 条查询", 24, MUTED)
    txt(p, 503, 227, "5,606 个偏好对", 25, INK, True)
    txt(p, 932, 227, "冻结排序器", 25, INK, True)
    txt(p, 1314, 227, "FiQA2018 评测", 25, INK, True)
    for i, (a, b) in enumerate(((352, 464), (734, 889), (1113, 1271))):
        line(p, a, 218, b, 218)
        f = ease((t-31.1-i*1.05)/.9)
        end = mix(a, b, f)
        line(p, a, 218, end, 218, BLUE, 2.4)
        if f > .1:
            for s in (1, -1):
                line(p, end-9, 218+s*7, end, 218, BLUE, 2.4)
    line(p, 74, 266, 1528, 266)
    txt(p, 74, 323, "每条查询的 nDCG@10 变化", 27, INK, True)
    txt(p, 1000, 321, "学习排序减去等权融合", 20, MUTED, align="right")
    line(p, 1040, 296, 1040, 730)
    x0, x1, y, scale = 150, 998, 527, 235
    for v, label in ((.5, "+0.5"), (0, "0"), (-.5, "−0.5")):
        yy = y-v*scale
        line(p, x0, yy, x1, yy, FAINT if v else SUBTLE)
        txt(p, 127, yy+7, label, 20, MUTED, align="right")
    # One vertical mark per query. Same-value queries remain visible on the zero line.
    w = (x1-x0) / len(deltas)
    growth = ease((t-31)/1.9)
    for j, (value, q) in enumerate(deltas):
        x = x0+(j+.5)*w
        c = BLUE if value > 0 else RUST if value < 0 else "#93a3b0"
        height = max(2.2, scale * abs(value) * growth)
        box(p, x-w/2, y-height if value > 0 else y-1 if value == 0 else y, w+.1, height, c)
        if q in ("6800", "4968") and growth > .68:
            tip = y-scale*value*growth
            dot(p, x, tip, 5, c)
            s = 1 if value>0 else -1
            line(p, x, tip, x+s*29, tip, c, 1.6)
            txt(p, x+s*39, tip+7, f"问题 {q}", 19, c, True, "left" if s>0 else "right")
    for j, (x, color, count, name) in enumerate(((164, BLUE, "wins", "改善"),
                                               (500, MUTED, "ties", "不变"),
                                               (826, RUST, "losses", "退步"))):
        txt(p, x, 728, name, 22, color, True)
        txt(p, x+63, 730, stat[count], 36, color, True)
        f = ease((t - 35.8 - j*.53)/.55)
        box(p, x, 746, 124*f, 3, color)
    txt(p, 1095, 323, "平均 nDCG@10", 27, INK, True)
    for i, (key, name, color) in enumerate((("before", "等权融合", MUTED), ("after", "学习排序", BLUE))):
        yy = 414+i*104
        txt(p, 1095, yy, name, 24, color, i == 1)
        txt(p, 1528, yy+3, f"{stat[key]:.4f}", 46, color, True, "right")
        box(p, 1095, yy+22, 433, 5, "#e4e9ee")
        box(p, 1095, yy+22, 433 * stat[key] * ease((t-32.5-i*.45)/1.1), 5, color)
    line(p, 1095, 580, 1528, 580)
    txt(p, 1095, 644, "平均提升", 24, INK, True)
    txt(p, 1528, 649, f"{stat['delta']:+.4f}", 48, BLUE, True, "right")
    lo, hi = stat["ci95"]
    txt(p, 1095, 711, "95% 配对置信区间", 19, MUTED)
    txt(p, 1528, 711, f"[{lo:+.4f}, {hi:+.4f}]", 22, INK, False, "right")
    f = ease((t-40.6)/.75)
    box(p, 1334, 665, 194*f, 3, BLUE)


def frame(t, source):
    im = QImage(W, H, QImage.Format.Format_RGB32)
    im.fill(QColor(PAPER))
    p = QPainter(im)
    try:
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        p.scale(W/1600, H/900)
        scene = 0 if t < 18.6 else 1 if t < 30.8 else 2
        chrome(p, t, scene, RUST if scene == 1 else BLUE)
        if scene < 2:
            query(p, t, scene, *source[:2])
        else:
            summary(p, t, *source[2:])
    finally:
        p.end()
    return im


def encode(path, data):
    chapters = ((0, 18600, "新股申购 · 从第 14 名到第 1 名"),
                (18600, 30800, "低价股波动 · 退步案例"),
                (30800, 46000, "648 条查询的整体表现"))
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        meta = Path(tmp) / "chapters.txt"
        meta.write_text(";FFMETADATA1\n" + "".join(
            f"[CHAPTER]\nTIMEBASE=1/1000\nSTART={start}\nEND={end}\ntitle={name}\n"
            for start, end, name in chapters), encoding="utf8")
        mux(path, data, meta)


def mux(path, data, meta):
    command = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgra",
               "-s", f"{W}x{H}", "-r", str(FPS), "-i", "pipe:0", "-f", "ffmetadata", "-i", str(meta),
               "-map", "0:v", "-map_chapters", "1", "-an", "-c:v", "libx264",
               "-pix_fmt", "yuv420p", "-threads", "5", "-preset", "veryfast", "-crf", "16",
               "-movflags", "+faststart", "-metadata", "title=Rank1 | FiQA2018", str(path)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for n in range(FPS * SECONDS):
            im = frame(n/FPS, data)
            encoder.stdin.write(im.constBits())
        encoder.stdin.close()
        require(encoder.wait() == 0, "FFmpeg encoding failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--still", type=float, help="Render one PNG at this second")
    args = parser.parse_args()
    app = QGuiApplication([])
    if os.name == "nt":
        folder = Path(os.environ["WINDIR"]) / "Fonts"
        for name in ("msyh.ttc", "msyhbd.ttc", "segoeui.ttf", "segoeuib.ttf",
                     "georgiaz.ttf", "consola.ttf", "consolab.ttf"):
            QFontDatabase.addApplicationFont(str(folder / name))
    families = set(QFontDatabase.families())
    CN = next((s for s in ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC", "PingFang SC")
               if s in families), None)
    require(CN is not None, "Install a supported simplified Chinese font")
    LATIN = "Segoe UI" if "Segoe UI" in families else CN
    SERIF = "Georgia" if "Georgia" in families else "serif"
    MONO = "Consolas" if "Consolas" in families else "monospace"
    source = prepare()
    if args.still is not None:
        require(0 <= args.still < SECONDS, "Time outside movie")
        require(frame(args.still, source).save(str(args.out)), "Cannot save frame")
    else:
        encode(args.out, source)
