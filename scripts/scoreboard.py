"""Rebuild the public result ledger solely from validated report files."""
import argparse
from pathlib import Path
from check_reports import verify
from evaluate import read_json


def page(root):
    verify(root)
    out = [
        "# 实验结果索引",
        "",
        "此页从已归档报告生成。运行中的作业和未校验的分片不计入。每个数字都能追溯到对应配置和逐查询结果。",
        "",
        "[全量对照](rank-gains.png) · [逐题预算与蒸馏](partial-ranking.md) · [CPU 推理](partial-cpu.md) · [现场检索](live-index.md)",
        "",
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
