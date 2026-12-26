"""Trace both a win and a loss through the same three rankings on FiQA2018."""
from figure import Figure, render, INK, MUTED, BLUE, RUST
from replay_transfer import reconstruct

CASES = [("6800", "境外投资者申购美股新股", BLUE), ("4968", "低价股在没有新消息时大幅波动", RUST)]
STAGES = [("initial", "混合初排"), ("blend@20", "等权融合"), ("learned@20", "学习排序")]


def plot(root):
    data = reconstruct(root, "fiqa")
    f = Figure(1000, 378, "FiQA2018 两条查询中的文档名次",
               "高亮为每个查询唯一的标注正例，其余十九篇候选以灰线表示。越靠上名次越高。")
    for i, (qid, name, color) in enumerate(CASES):
        orders, positive, _ = data[qid]
        if len(positive) != 1 or not set(positive) <= set(orders["initial"]):
            raise ValueError("This view needs a unique positive document in each candidate list")
        target = next(iter(positive))
        left = 76 + i*488
        cols = [left, left+190, left+380]
        f.text(left-35, 32, f"({chr(97+i)})", 21, INK, bold=True, serif=True)
        f.text(left+1, 32, name, 18, bold=True)
        f.text(cols[-1]+10, 32, f"Q{qid}", 17, MUTED, "end", serif=True)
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
            f.path(pts, "#c4cbd1", 1.1, opacity=.78)
            for x, yy in pts:
                f.point(x, yy, "#99a4ad", 2.6)
        points = trace(target)
        f.path(points, "white", 6.8)
        f.path(points, color, 3.5)
        for (x, yy), (key, _) in zip(points, STAGES):
            rank = orders[key].index(target)+1
            f.point(x, yy, color, 13.8)
            f.text(x, yy+5.4, rank, 15.5, "#ffffff", "middle", True)
    return f.svg()


if __name__ == "__main__":
    render(plot, "transfer.svg", __doc__)
