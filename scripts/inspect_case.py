"""Inspect one archived FiQA query. Standard library only, no model calls."""
import argparse
import json
from pathlib import Path
from unicodedata import east_asian_width

from eval_partial import DEPTH, judgments, require
from evaluate import digest, metrics, read_json, unique_object

REPORTS = Path(__file__).resolve().parents[1]/"reports"
METHODS = {
    "initial": "混合初排 RRF",
    "retrieve_k0": "三特征准入",
    "disagreement_half": "分歧选整题",
    "cascade_k10": "十篇后拼接",
    "mean_k10": "均值补分",
    "distill_k10": "蒸馏十篇",
    "full": "全量重排",
}


def inspect_case(qid, docid=None, root=REPORTS):
    base = root/"17-partial"
    frozen, report = read_json(base/"frozen.json"), read_json(base/"metrics.json")
    plan, predictions = base/"plan.json", base/"predictions.jsonl"
    offsets = root/"10-fiqa-transfer/positive_ranks.json"
    require(digest(plan) == frozen["plan_sha256"], "准入计划与冻结记录不符")
    plans = read_json(plan)
    require(qid in plans, f"找不到查询 {qid}，请输入 FiQA 归档中的查询编号")
    spec = plans[qid]
    pool, head = spec["rrf"], spec["head"]
    require(len(set(pool)) == len(pool) == DEPTH and sorted(pool) == sorted(head), "候选集合异常")
    require(docid is None or docid in pool, f"文档 {docid} 未进入查询 {qid} 的前 {DEPTH} 篇候选")
    require(digest(predictions) == frozen["predictions_sha256"] == report["predictions_sha256"],
            "预测文件与冻结记录不符")
    require(digest(offsets) == report["judgments_sha256"], "标注文件与评测记录不符")
    # These are 1-based RRF offsets. Keep out-of-pool positives for the ideal DCG.
    labels = read_json(offsets)[qid]
    rel = judgments({qid: pool}, {qid: labels})[qid]
    if docid is None:
        docid = next((d for d in pool if d in rel), None)

    methods = {"initial": (pool, [])}
    with predictions.open(encoding="utf-8-sig") as f:
        for line in f:
            r = json.loads(line, object_pairs_hook=unique_object)
            key = r["system"]
            if r["qid"] != qid or key not in METHODS:
                continue
            order, called = r["order"], r["called"]
            require(key not in methods and sorted(order) == sorted(pool), f"排名异常或重复记录 {key}")
            if key in ("full", "disagreement_half"):
                expected = pool if key == "full" or spec["disagreement"] else []
            else:
                expected = [] if key == "retrieve_k0" else head[:10]
            require(called == expected, f"评分名单与冻结计划不符 {key}")
            methods[key] = order, called
    require(methods.keys() == METHODS.keys(), "该查询的预测记录不完整")
    rows = []
    for key in METHODS:
        order, called = methods[key]
        m = metrics(order, rel)
        rows.append(dict(system=key, rank=order.index(docid)+1 if docid else None,
                         read=docid in called if docid else None, pairs=len(called),
                         first_rank=m["first_rank"], ndcg=m["ndcg@10"]))
    return dict(qid=qid, docid=docid, positive=docid in rel,
                positives=labels["positives"], in_pool=len(labels["ranks"]), rows=rows)


def table(case):
    def pad(s, n):
        return s.ljust(n-sum(east_asian_width(c) in "FW" for c in s))

    def fields(name, rank, read, pairs, first, score):
        return f"{pad(name, 15)}{pad(rank, 10)}{pad(read, 10)}{pad(pairs, 10)}{pad(first, 12)}{score}"

    docid = case["docid"]
    status = "有相关标注" if case["positive"] else "无相关标注，不能据此判定不相关"
    print(f"FiQA2018  查询 {case['qid']}    全库标注正例 {case['positives']} 篇，候选中 {case['in_pool']} 篇")
    if docid is None:
        print("候选中没有标注正例。可用 --docid 指定一篇候选文档。")
    else:
        print(f"跟踪文档 {docid}    {status}")
    print(fields("方法", "文档名次", "读过此篇", "评分篇数", "首个正例", "nDCG@10"))
    for row in case["rows"]:
        read = {None: "-", True: "是", False: "否"}[row["read"]]
        print(fields(METHODS[row["system"]], str(row["rank"] or "-"), read, str(row["pairs"]),
                     str(row["first_rank"] or "-"), f"{row['ndcg']:.6f}"))
    print("读过此篇表示该方法使用了这篇的 Qwen 归档分数。首个正例名次和 nDCG@10 均按整题计算。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qid", required=True, help="FiQA query ID")
    parser.add_argument("--docid", help="Default: first judged positive in the initial top 20")
    parser.add_argument("--reports", type=Path, default=REPORTS)
    args = parser.parse_args()
    try:
        table(inspect_case(args.qid, args.docid, args.reports))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
