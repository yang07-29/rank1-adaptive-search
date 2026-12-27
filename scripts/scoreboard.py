"""Rebuild the public result ledger solely from validated report files."""
import argparse
from pathlib import Path
from check_reports import verify
from evaluate import digest, read_json


def cqa_results(root):
    """Recompute the matched contrast and the assignment decomposition before publishing."""
    folder = root / "24-cqa"
    if not (folder / "metrics.json").exists():
        return []
    from cqa_audit import audit
    report, routing = audit(folder)
    p = report["primary"]
    low, high = p["stratified_ci"]
    r = routing["overall"]
    info = report["overall"]
    decision = "通过" if p["stable"] else "未通过"
    return ["## CQADupStack · 金融域参数跨社区复测", "",
            "[方案和复现](cqa.md) · [逐题记录](../reports/24-cqa/paired.csv) · "
            "[汇总](../reports/24-cqa/metrics.json) · [权重重配](../reports/24-cqa/routing.json)", "",
            "| 静态 nDCG@10 | 动态 nDCG@10 | 动态减静态 | 95% 分层区间 | 胜 / 平 / 负 | 正社区 |",
            "|---:|---:|---:|---:|---:|---:|",
            f"| {r['static']:.5f} | {r['context']:.5f} | {p['delta']:+.5f} | "
            f"[{low:+.5f}, {high:+.5f}] | {info['wins']} / {info['ties']} / {info['losses']} | "
            f"{p['positive']}/12 |", "",
            f"每社区 54 题，共享 6,480 个 Qwen 评分。稳定性判据{decision}。"
            f"社区内随机重配同一批权重，精确期望 {r['uniform_reassignment']:.5f}，"
            f"原配对高 {r['assignment']:+.5f}。重配只用来诊断机制。", ""]


def fusion_results(root):
    """Check provenance and the paired aggregates before indexing a ten-call run."""
    from collections import defaultdict
    from csv import DictReader
    from math import isclose
    from statistics import fmean

    base = root / "23-fusion"
    out = []
    for label, source in (("fresh", "fresh_fp32"), ("archive", "archived_bf16")):
        folder = base / label
        if not (folder / "metrics.json").is_file():
            continue
        record = read_json(folder / "metrics.json")
        snap = read_json(folder / "frozen.json")
        scores = root / ("21-ten-forward/scores.json" if label == "fresh" else "06-fiqa-rrf-bf16/scores.jsonl")
        if not (record["source"] == snap["source"] == source and
                record["queries"] == snap["queries"] == 648 and snap["pairs_per_policy"] == 6480 and
                digest(folder / "predictions.jsonl") == record["predictions_sha256"] == snap["predictions_sha256"] and
                digest(scores) == snap["scores_sha256"] and digest(base / "model.json") == snap["model_sha256"] and
                digest(root / "17-partial/plan.json") == snap["plan_sha256"] and
                digest(root / "10-fiqa-transfer/positive_ranks.json") == record["judgments_sha256"] and
                digest(folder / "per_query.csv") == record["per_query_sha256"]):
            raise ValueError(f"Stale fusion files: {folder}")
        detail = defaultdict(dict)
        with (folder / "per_query.csv").open(encoding="utf8", newline="") as handle:
            for row in DictReader(handle):
                data = detail[row["system"]]
                if row["qid"] in data:
                    raise ValueError("Duplicated query")
                data[row["qid"]] = float(row["ndcg@10"])
        qs = set(read_json(root / "17-partial/plan.json"))
        if set(detail) != set(record["systems"]) or any(
                set(group) != qs or not isclose(fmean(group.values()), record["systems"][key]["ndcg@10"],
                                                abs_tol=1e-12, rel_tol=0) for key, group in detail.items()):
            raise ValueError(f"Stale fusion aggregate: {folder}")
        means = [f"{fmean(detail[key].values()):.5f}" for key in ("original", "anchor", "static", "context")]
        c = record["comparisons"]["anchor:original"]
        delta = [detail["anchor"][q] - detail["original"][q] for q in sorted(qs)]
        if not isclose(fmean(delta), c["delta_ndcg@10"], abs_tol=1e-12, rel_tol=0):
            raise ValueError("Wrong primary comparison")
        low, high = c["ci95"]
        out.append(f"| [{source}](../reports/23-fusion/{label}/metrics.json) | " + " | ".join(means)
                   + f" | {fmean(delta):+.5f} [{low:+.5f}, {high:+.5f}] |")
    if not out:
        return []
    return ["## FiQA2018 · 固定每题十篇之后再分配检索权重", "",
            "每行均为 648 题、6,480 对评分。按行比较 nDCG@10。静态与动态权重额外使用金融训练集和开发集。",
            "[训练、复测与失败案例](fusion.md) · [主比较与消融](fusion-protocol.md)", "",
            "| 评分来源 | 旧融合 | 固定规则 | 领域静态 | 领域动态 | 固定减旧版及 95% 区间 |",
            "|---|---:|---:|---:|---:|---:|", *out, ""]


def fiqa_diagnostics(root):
    """Rebuild both post-hoc audits, if present, before publishing their counts."""
    first = root / "19-first-hits"
    missed = root / "20-unread"
    if not first.exists() and not missed.exists():
        return []
    from audit_first_hits import audit as first_hits
    from audit_unread import audit as unread, publish

    for name, data in first_hits(root).items():
        if (first / name).read_bytes() != data:
            raise ValueError(f"First-hit audit is stale: {name}")
    top = read_json(first / "summary.json")["top1"]
    summary, rows = unread(root)
    publish(missed, summary, rows, check=True)
    t = summary["top10"]
    metrics = read_json(root / "17-partial" / "metrics.json")
    gate = read_json(root / "13-query-gate" / "evaluation.json")
    out = [
        "## FiQA2018 · 648 条查询的评分预算", "",
        "对应同一批历史候选。分数为平均 nDCG@10，预算按可读取的 Qwen 评分对数计算。", "",
        "| 预算占比 | 评分对数 | 每题固定篇数 | 固定篇数得分 | 按分歧选整题 | 随机选整题期望 |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for r in gate["budgets"]:
        pairs = r["qwen_pairs"]
        k = pairs // metrics["n_queries"]
        f = metrics["systems"][f"distill_k{k}"]
        scores = r["ndcg@10"]
        if f["qwen_pairs"] != pairs or pairs != k*metrics["n_queries"]:
            raise ValueError("Unequal budgets")
        out.append(f'| {r["percent"]}% | {pairs:,} | {k} | {f["ndcg@10"]:.5f} | '
                   f'{scores["disagreement"]:.5f} | {scores["random_expected"]:.5f} |')
    diff = metrics["comparisons"]["distill_k10:disagreement_half"]
    low, high = diff["ci95"]
    out += [
        "", f'固定十篇减按分歧选整题为 {diff["delta_ndcg@10"]:+.5f}，95% 配对区间 '
        f'[{low:+.5f}, {high:+.5f}]。零预算时固定篇数方案用学生模型，整题方案只用检索特征。', "",
        "## 两项事后诊断", "",
        f'- [全量学习排序与初排](../reports/19-first-hits/summary.json)的首位命中率分别为 '
        f'{top["after"]:.2%} 和 {top["before"]:.2%}，新增 {top["gained"]} 题，丢失 {top["lost"]} 题。',
        f'- [每题十篇与拼接对照](../reports/20-unread/summary.json)使用相同的已读名单。前十命中从 '
        f'{t["hit_before"]} 增至 {t["hit_after"]} 题，双侧精确 McNemar 检验 p = {summary["paired"]["p_value"]:.3f}。',
        "",
    ]
    return out


def page(root):
    verify(root)
    out = [
        "# 实验结果索引",
        "",
        "此页从已归档报告生成。运行中的作业和未校验的分片不计入。每个数字都能追溯到对应配置和逐查询结果。",
        "",
        "[结果图与数据来源](figures.md) · [图册 PDF](rank-results.pdf) · [逐题预算与蒸馏](partial-ranking.md) · [CPU 推理](partial-cpu.md) · [现场检索](live-index.md)",
        "",
        *cqa_results(root),
        *fusion_results(root),
        *fiqa_diagnostics(root),
        "## 初排",
        "",
        "| 数据集 | 方法 | 查询数 | nDCG@10 | MRR@10 | Recall@100 | 前百命中查询 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    paths = []
    for short, dataset in [("scifact", "SciFact"), ("fiqa", "FiQA2018")]:
        for key, method in [(f"00-{short}-bm25", "BM25"),
                            (f"02-{short}-hybrid/dense", "BGE"),
                            (f"02-{short}-hybrid/rrf", "RRF"),
                            ("02-fusion-transfer/source/oof" if short == "scifact" else "02-fusion-transfer/target/frozen",
                             "加权融合，折外" if short == "scifact" else "加权融合，迁移")]:
            path = root / key / "summary.json"
            if not path.exists():
                continue
            doc = read_json(path)
            row = doc["systems"]["initial"]
            out.append(f'| {dataset} | [{method}](../reports/{key}/summary.json) | {doc["n_queries"]} | '
                       f'{row["ndcg@10"]:.4f} | {row["mrr@10"]:.4f} | {row["candidate_recall"]:.4f} | '
                       f'{row["candidate_hit_queries"]} |')
    out += ["", "## 重排", "",
            "各行仅与同行初排配对。不同模型、设备、解码上限、候选深度和查询范围之间不能直接归因。"
            "标签模型每个分类位置按 1 个 token 计。推理模型包含额外补判。秒数按打分批次分摊，复用分数沿用原批次耗时，不能用来估计在线延迟或本次新增耗时。",
            "",
            "| 实验 | 查询数 × 深度 | 上限 | 初排 | 重排 | Δ nDCG@10 | 生成 token | 截断 / 补判 | 秒 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for path in sorted(root.glob("*/telemetry.json")):
        name, directory = path.parent.name, path.parent
        config = read_json(directory / "config.json")
        report = read_json(directory / "eval/summary.json")
        spent = read_json(path)
        k, n = config["top_k"], config["query_count"]
        before = report["systems"]["initial"]["ndcg@10"]
        after = report["systems"][f"rerank@{k}"]["ndcg@10"]
        out.append(f'| [{name}](../reports/{name}/eval/summary.json) | {n} × {k} | {config["max_tokens"]} | '
                   f'{before:.4f} | {after:.4f} | {after-before:+.4f} | {spent["tokens"]:,} | '
                   f'{spent["capped"]} / {spent["retries"]} | {spent["generation_seconds"]:.1f} |')
        paths.append(f'[{name} 配置](../reports/{name}/config.json)')
    out += ["", " · ".join(paths)]
    blends = sorted(root.glob("08-blend-*/eval/summary.json"))
    if blends:
        out += ["", "## 保留初排次序的重排实验", "",
                "把初排名次与模型名次做等权倒数排名融合，常数 60。同一行重用完全相同的候选和模型分数。各列均为 SciFact nDCG@10。",
                "", "| 候选与模型 | 深度 | 初排 | 仅按模型排序 | 融合 | 融合相对初排的差值及 95% 区间 |",
                "|---|---:|---:|---:|---:|---:|"]
        for path in blends:
            folder = path.parent.parent
            doc = read_json(path)
            k, systems = doc["top_k"], doc["systems"]
            change = read_json(folder / "vs-initial/comparison.json")["metrics"]["ndcg@10"]
            lo, hi = change["ci95"]
            out.append(f'| [{folder.name.removeprefix("08-blend-")}](../reports/{folder.name}/eval/summary.json) '
                       f'| {k} | {systems["initial"]["ndcg@10"]:.4f} | {systems[f"rerank@{k}"]["ndcg@10"]:.4f} '
                       f'| {systems[f"blend@{k}"]["ndcg@10"]:.4f} '
                       f'| {change["delta"]:+.4f} [{lo:+.4f}, {hi:+.4f}] |')
    if (root / "11-pairwise/manifest.json").exists():
        out += ["", "## 冻结后跨领域重排", "",
                "所有列报告 nDCG@10。两域模型使用同一份 BF16 权重。学习排序与去掉模型特征的对照均在 SciFact 五折生成折外结果，再冻结参数用于 FiQA2018。BGE 单路基线使用独立候选，其余方案共享每条查询的同一批 20 篇。",
                "", "| 任务 | BGE | RRF | 仅分类器 | 等权融合 | 仅学习召回特征 | 学习全部特征 |",
                "|---|---:|---:|---:|---:|---:|---:|"]
        for short, title in (("scifact", "SciFact 折外"), ("fiqa", "FiQA2018 迁移")):
            base = root / f"10-{short}-transfer"
            path = f"06-{short}-rrf-bf16/eval/summary.json"
            systems = read_json(root / path)["systems"]
            dense = read_json(root / f"02-{short}-hybrid/dense/summary.json")["systems"]["initial"]
            ctl = read_json(base / "retrieval-only/summary.json")["systems"]["initial"]
            columns = (dense, systems["initial"], systems["rerank@20"], systems["blend@20"],
                       ctl, systems["learned@20"])
            out.append(f"| [{title}](../reports/{path}) | " +
                       " | ".join(f'{entry["ndcg@10"]:.5f}' for entry in columns) + " |")
        out += ["", "[冻结规则](transfer-protocol.md) · [模型与各折参数](../reports/11-pairwise/model.json) · "
                "[金融领域分类特征消融](../reports/10-fiqa-transfer/learned-vs-retrieval/comparison.json)"]
    train = sorted(root.glob("05-*/metrics.json"))
    if train:
        out += ["", "## LoRA 训练", "",
                "开发集损失仅在同一监督目标内可比。推理版监督大量中间 token，标签版只监督答案和结束符。"
                "训练耗时不计底座加载、开发集验证和合并。",
                "", "| 实验 | 样本 | 步数 | 更新参数 | 监督 token | 开发损失，前 → 后 | 训练分钟 |",
                "|---|---:|---:|---:|---:|---:|---:|"]
        for path in train:
            name = path.parent.name
            m = read_json(path)
            out.append(f'| [{name}](../reports/{name}/metrics.json) | {m["train_pairs"]:,} | {m["steps"]} | '
                       f'{m["trainable_parameters"]:,} | {m["target_tokens"]:,} | '
                       f'{m["dev_before"]["loss"]:.4f} → {m["dev_after"]["loss"]:.4f} | '
                       f'{m["seconds_training"]/60:.1f} |')
    for key, title in [("03-budget/scifact", "SciFact 候选覆盖"), ("03-budget/fiqa", "FiQA2018 候选覆盖"),
                       ("07-scifact-replay/controls", "SciFact 实际模型分数回放")]:
        path = root / key / "summary.json"
        if not path.is_file():
            continue
        meta = read_json(path)
        replay = meta["mode"] == "rerank"
        metric = "ndcg@10" if replay else "candidate_recall"
        out += ["", f"## [{title}](../reports/{key}/summary.json)", "",
                "| 方案 | 文档对 | " + ("nDCG@10 | token |" if replay else "候选 Recall |"),
                "|---|---:|---:|" + ("---:|" if replay else "")]
        chosen = meta["policy"]["matched_uniform"]
        for method in ["fixed@20", chosen, "random_expected", "adaptive", "fixed@100"]:
            row = meta["systems"][method]
            tokens = f' {row["tokens"]:,.0f} |' if replay else ""
            out.append(f'| {method} | {row["planned_pairs"]:,} | {row[metric]:.4f} |{tokens}')
        learned = {"03-budget/fiqa": "03-budget/learned-fiqa", "07-scifact-replay/controls": "07-scifact-replay/oof"}.get(key)
        if learned and (root / learned / "summary.json").exists():
            row = read_json(root / learned / "summary.json")["systems"]["policy"]
            tokens = f' {row["tokens"]:,.0f} |' if replay else ""
            out.append(f'| [学习路由](../reports/{learned}/summary.json) | {row["planned_pairs"]:,} | {row[metric]:.4f} |{tokens}')
    return "\n".join([*out, "", "在仓库根目录运行 `python scripts/scoreboard.py` 刷新此页。", ""])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reports", type=Path, default=Path("reports"))
    p.add_argument("--out", type=Path, default=Path("docs/results.md"))
    args = p.parse_args()
    args.out.write_text(page(args.reports), encoding="utf-8", newline="\n")
