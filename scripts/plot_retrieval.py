"""Paired first-stage nDCG@10 effects with unadjusted 95% bootstrap intervals."""
from evaluate import read_json
from figure import Figure, render, BLUE, RUST, INK, MUTED, LIGHT


def plot(root):
    f = Figure(1000, 325, "两组检索方法的 nDCG@10 差值",
               "以第一种方法减去第二种方法。每行上方蓝色圆点表示 SciFact，下方红色方块表示 FiQA2018。")
    comparisons = (("dense-vs-bm25", "BGE", "BM25"), ("rrf-vs-bm25", "RRF", "BM25"),
                   ("rrf-vs-dense", "RRF", "BGE"))
    domains = (("scifact", "SciFact", BLUE), ("fiqa", "FiQA2018", RUST))
    def x(value):
        return 177 + (value+.08)/.28 * 492
    for j, (_, label, color) in enumerate(domains):
        xx = 216 + j*144
        f.line(xx-15, 25, xx+15, 25, color, 2)
        f.point(xx, 25, color, 6, square=bool(j))
        f.text(xx+24, 31, label, 17, INK)
    f.text(24, 31, "初排对照", 17, MUTED)
    f.text(778, 31, "Δ nDCG@10", 16, MUTED, "end")
    f.text(972, 31, "95% 配对区间", 16, MUTED, "end")
    f.line(24, 46, 974, 46, "#bfc9d0", 1)
    for tick in range(-5, 21, 5):
        xx = x(tick / 100)
        f.line(xx, 55, xx, 280, MUTED if tick == 0 else LIGHT, 1.2 if tick == 0 else 1,
               "5 4" if tick == 0 else "")
        f.text(xx, 305, "0" if not tick else f"{tick / 100:.2f}".replace("-", "−"), 16, MUTED, "middle")
    f.line(177, 280, 669, 280, MUTED, 1)
    for i, (key, a, b) in enumerate(comparisons):
        middle = 87 + i*76
        f.text(21, middle+6, f"{a} − {b}", 18, INK)
        for j, (ds, _, color) in enumerate(domains):
            report = read_json(root / f"02-{ds}-hybrid" / key / "comparison.json")
            if report["resamples"] != 5000 or report["sign"] != "experiment minus reference":
                raise ValueError("Mismatched paired comparison")
            row = report["metrics"]["ndcg@10"]
            delta, (lo, hi) = row["delta"], row["ci95"]
            if not -.08 < lo <= delta <= hi < .20:
                raise ValueError("Adjust axis for this interval")
            yy = middle + (j-.5)*25
            f.line(x(lo), yy, x(hi), yy, color, 2.1)
            for value in (lo, hi):
                f.line(x(value), yy-5, x(value), yy+5, color, 1.8)
            f.point(x(delta), yy, color, 6.4, square=bool(j))
            f.text(778, yy+5, f"{delta:+.4f}".replace("-", "−"), 16, color, "end", True)
            f.text(972, yy+5, f"[{lo:+.4f},  {hi:+.4f}]".replace("-", "−"), 16, INK, "end")
    return f.svg()


if __name__ == "__main__":
    render(plot, "retrieval.svg", __doc__)
