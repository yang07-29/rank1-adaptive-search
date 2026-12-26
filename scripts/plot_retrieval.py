"""Paired first-stage nDCG@10 effects with unadjusted 95% bootstrap intervals."""
from evaluate import read_json
from figure import Figure, render, BLUE, RUST, INK, MUTED, LIGHT


def plot(root):
    f = Figure(1000, 304, "两组检索方法的 nDCG@10 差值",
               "以第一种方法减去第二种方法。每行上方蓝色圆点表示 SciFact，下方红色方块表示 FiQA2018。")
    comparisons = (("dense-vs-bm25", "BGE", "BM25"), ("rrf-vs-bm25", "RRF", "BM25"),
                   ("rrf-vs-dense", "RRF", "BGE"))
    domains = (("scifact", "SciFact", BLUE), ("fiqa", "FiQA2018", RUST))
    def x(value):
        return 203 + (value+.08)/.28 * 739
    for j, (_, label, color) in enumerate(domains):
        xx = 216 + j*144
        f.line(xx-15, 25, xx+15, 25, color, 2)
        f.point(xx, 25, color, 6, square=bool(j))
        f.text(xx+24, 31, label, 17, INK)
    f.text(942, 31, "Δ nDCG@10   (95% CI)", 18, INK, "end", serif=True)
    for tick in range(-5, 21, 5):
        xx = x(tick / 100)
        f.line(xx, 47, xx, 261, MUTED if tick == 0 else LIGHT, 1.2 if tick == 0 else 1,
               "5 4" if tick == 0 else "")
        f.text(xx, 286, "0" if not tick else f"{tick / 100:.2f}".replace("-", "−"), 16, MUTED, "middle")
    f.line(203, 261, 942, 261, MUTED, 1)
    for i, (key, a, b) in enumerate(comparisons):
        middle = 83 + i*71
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
            right = hi <= .16 and delta > 0
            f.text(x(hi)+11 if right else x(lo)-11, yy+5, f"{delta:+.4f}".replace("-", "−"),
                   16, color, "start" if right else "end")
    return f.svg()


if __name__ == "__main__":
    render(plot, "retrieval.svg", __doc__)
