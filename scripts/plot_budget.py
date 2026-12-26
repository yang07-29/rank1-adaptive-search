"""Rank1 budget curve. Replay each fixed K from 10 to 100 using one frozen cache."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean
from evaluate import digest, load_qrels, load_scores, metrics, read_json
from figure import Figure, INK, MUTED, BLUE, RUST, LIGHT

CONTROLS = ("fixed@36", "adaptive", "random_expected")
METHODS = ("fixed@20", "fixed@100", "policy", *CONTROLS)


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


def make_offsets(reports, run, qrels):
    """Preserve candidate-order positive offsets only, including the denominator for misses."""
    cache = reports / "01-scifact-rank1"
    sha = read_json(cache / "eval/summary.json")["sha256"]
    if sha["run"] != digest(run) or sha["qrels"] != digest(qrels):
        raise ValueError("Use the original BM25 candidate run and SciFact test judgments")
    raw, labels = read_json(run), load_qrels(qrels)
    scores = load_scores(cache / "scores.jsonl", raw)
    if raw.keys() != labels.keys():
        raise ValueError("Incomplete annotation coverage")
    data = {}
    for q, values in raw.items():
        docs = sorted(values, key=values.get, reverse=True)[:100]
        if docs != list(scores[q]) or set(labels[q].values()) != {1}:
            raise ValueError("Expected ordered SciFact scores and positive-only binary judgments")
        data[q] = {"positives": len(labels[q]), "ranks": [i for i, d in enumerate(docs, 1) if d in labels[q]]}
    path = reports / "07-scifact-replay/controls/positive_ranks.json"
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")


def curve(root):
    n, rows, _, _ = read_reports(root)
    control = root / "07-scifact-replay/controls"
    labels = read_json(control / "positive_ranks.json")
    path = root / "01-scifact-rank1/scores.jsonl"
    if len(labels) != n or digest(path) != read_json(control / "summary.json")["sha256"]["scores"]:
        raise ValueError("Stale depth replay inputs")
    scores = load_scores(path, labels)
    values = {k: [] for k in range(10, 101)}
    totals = dict.fromkeys(values, 0)
    for q, group in scores.items():
        docs = list(group)
        count, hits = labels[q]["positives"], labels[q]["ranks"]
        if (len(docs) != 100 or hits != sorted(set(hits)) or any(not 1 <= i <= 100 for i in hits)
                or count < len(hits) or count < 1):
            raise ValueError("Invalid positive offsets")
        rel = {docs[i-1]: 1 for i in hits}
        rel.update({("miss", i): 1 for i in range(count-len(hits))})
        top, tokens = [], 0
        for k, d in enumerate(docs, 1):
            tokens += group[d][1]
            top = sorted([*top, d], key=lambda doc: (group[doc][0], doc), reverse=True)[:10]
            if k >= 10:
                values[k].append(metrics(top, rel)["ndcg@10"])
                totals[k] += tokens
    series = {k: (totals[k], fmean(values[k])) for k in values}
    for k in (20, 36, 100):
        ref = rows[f"fixed@{k}"]
        if ref["tokens"] != totals[k] or not math.isclose(series[k][1], ref["ndcg@10"], abs_tol=1e-12):
            raise ValueError(f"Curve differs from the fixed-depth evaluation at {k}")
    return series, rows["policy"]


def plot(root):
    data, learned = curve(root)
    f = Figure(1000, 360, "SciFact 固定候选深度与生成量",
               "蓝线为相同 300 条查询每条重排 10 至 100 篇时的 nDCG@10，方块为五折学习路由。")
    def x(t):
        return 88 + (t / 1e6 - .75)/9.25 * 875
    def y(m):
        return 286 - (m-.710)/.025 * 240
    f.text(22, 26, "nDCG@10", 18, INK, serif=True)
    for i in range(710, 736, 5):
        yy = y(i/1000)
        f.line(88, yy, 963, yy, LIGHT if i > 710 else MUTED, 1)
        f.text(74, yy+5, f"{i/1000:.3f}", 16, MUTED, "end")
    for i in range(1, 11):
        xx = x(i*1e6)
        f.line(xx, 286, xx, 292, MUTED, 1)
        f.text(xx, 311, i, 16, MUTED, "middle")
    f.text(525, 343, "生成 token 总量（百万）", 17, INK, "middle")
    f.path([(x(t), y(m)) for t, m in data.values()], BLUE, 2.6)
    for k, dx, dy in [(20, -11, 49), (36, -20, 48), (100, -18, -43)]:
        t, m = data[k]
        xx, yy = x(t), y(m)
        f.line(xx, yy, xx+dx, yy+dy-6, BLUE, 1.1)
        f.point(xx, yy, BLUE, 5.7)
        f.text(xx+dx+(6 if dx > 0 else -6), yy+dy, f"K = {k}   {m:.4f}", 16, BLUE,
               "start" if dx > 0 else "end", serif=True)
    xx, yy = x(learned["tokens"]), y(learned["ndcg@10"])
    f.point(xx, yy, RUST, 6.7, square=True)
    f.text(xx+15, yy+6, f'学习路由   {learned["ndcg@10"]:.4f}', 17, RUST)
    return f.svg()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    parser.add_argument("--out", type=Path, default=Path("docs/budget.svg"))
    parser.add_argument("--build-from", type=Path, nargs=2, metavar=("RUN", "QRELS"))
    args = parser.parse_args()
    if args.build_from:
        make_offsets(args.reports, *args.build_from)
    args.out.write_text(plot(args.reports), encoding="utf-8", newline="\n")
