"""Trace both a win and a loss through the same three rankings on FiQA2018."""
from figure import Figure, render, INK, MUTED, BLUE, RUST
from explain_ranking import contrast, ledger

CASES = [("6800", "境外投资者申购美股新股", BLUE), ("4968", "低价股在没有新消息时大幅波动", RUST)]
STAGES = [("initial", "混合初排"), ("blend@20", "等权融合"), ("learned@20", "学习排序")]


def plot(root):
    archive = ledger(root)
    data = archive[0]
    f = Figure(1000, 622, "两条金融查询的排序与分差",
               "上图跟踪标注答案的名次。下图将其相对另一篇候选的得分差分解到五项特征，横轴同尺度。")
    for i, (qid, name, color) in enumerate(CASES):
        orders, positive, _ = data[qid]
        if len(positive) != 1 or not set(positive) <= set(orders["initial"]):
            raise ValueError("This view needs a unique positive document in each candidate list")
        target = next(iter(positive))
        left = 76 + i*488
        cols = [left, left+190, left+380]
        f.text(left-42, 33, f"Q{qid}", 18, color, bold=True)
        f.text(left+31, 33, name, 19, INK, bold=True)
        def y(rank):
            return 82 + (rank-1)*12.9
        for rank in (1, 5, 10, 15, 20):
            f.text(left-22, y(rank)+5, rank, 16, MUTED, "end")
        for x, (_, title) in zip(cols, STAGES):
            f.line(x, y(1), x, y(20), "#adb5bc", 1)
            f.text(x, 361, title, 17, INK, "middle")
        def trace(d):
            return [(x, y(orders[k].index(d)+1)) for x, (k, _) in zip(cols, STAGES)]
        for d in orders["initial"]:
            if d == target:
                continue
            pts = trace(d)
            f.path(pts, "#c1cbd2", 1.1)
        points = trace(target)
        f.path(points, "white", 6.8)
        f.path(points, color, 3.5)
        for (x, yy), (key, _) in zip(points, STAGES):
            rank = orders[key].index(target)+1
            f.point(x, yy, color, 13.8)
            f.text(x, yy+5.4, rank, 15.5, "#ffffff", "middle", True)
        doc, rival, values, gap = contrast(archive, qid)
        axis = left+196
        right = left+402
        f.line(left-42, 389, right, 389, "#bfc9d0", 1)
        f.text(left-42, 420, f"文档 {doc} − {rival}", 17, INK)
        f.text(right, 420, f"分差  {gap:+.4f}".replace("-", "−"), 18, color, "end", True)
        f.line(axis, 440, axis, 599, "#73818b", 1)
        for j, (label, value) in enumerate(zip(("BM25 名次", "BGE 名次", "混合名次", "分类名次", "分类概率"),
                                               values.values(), strict=True)):
            yy = 454+j*33
            f.text(left-42, yy+5, label, 16, MUTED)
            f.line(axis, yy, axis+119*value, yy, color if value > 0 else "#788995", 10)
            f.text(right, yy+5, f"{value:+.4f}".replace("-", "−"), 16, INK, "end")
    return f.svg()


if __name__ == "__main__":
    render(plot, "transfer.svg", __doc__)
