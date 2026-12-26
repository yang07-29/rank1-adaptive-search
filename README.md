# Rank1 Adaptive Search

**大模型把正确答案从第 1 名挤到第 13 名时，还应该完全相信它吗？**

这个项目基于 [Rank1](https://github.com/orionw/rank1/tree/30585c2f3166b3df03e3b8f2d496d6dc5db68a9b)，把检索拆成三个可单独验证的问题。候选池里是否有相关文档，哪些查询值得增加候选，以及让模型生成推理过程能否改善最终排名。实验覆盖科学论断检索 SciFact 与金融问答 FiQA2018。

[结果与逐项证据](docs/results.md) · [实验记录与失败案例](docs/experiments.md) · [完整复现指南](docs/reproduction.md) · [评测协议](docs/evaluation.md)

## 先看一个能复跑的结果

在 SciFact 全部 300 条查询上，混合召回后把前 20 篇交给自己微调的 Qwen2.5-1.5B 分类器。完全按模型分数排序时，nDCG@10 从 **0.7235 降到 0.7094**。让初排和模型各投一票，通过等权倒数排名融合保留两路信息，结果升至 **0.7472**。两种重排共用 6,000 个分数，没有增加模型调用。

| SciFact 路径 | nDCG@10 | 相对上一参照的差值 | 95% 配对区间 |
|---|---:|---:|---:|
| 公开 BM25 | 0.6870 | — | — |
| BM25 与 BGE 混合初排 | 0.7235 | 相对 BM25 +0.0365 | [+0.0158, +0.0574] |
| 混合初排 → 仅按分类器排序 | 0.7094 | 相对混合初排 −0.0141 | [−0.0418, +0.0134] |
| 混合初排 → 初排与分类器名次融合 | **0.7472** | 相对混合初排 +0.0237 | [+0.0087, +0.0385] |

融合相对[纯分类器排序](reports/08-blend-rrf-label/vs-model/comparison.json)有 69 胜、200 平、31 负。相对[公开 BM25](reports/08-blend-rrf-label/vs-bm25/comparison.json)的总差值为 +0.0602，其中包含召回和排序两处改动。方案由 SciFact 退步案例启发，属于探索性结果。FiQA2018 用于初排和候选预算迁移，尚未验证这条重排路径。

**本地演示**　只需 Python 3.10+，无需下载权重。脚本从归档分数和正例位置重新计算三种次序，核对全部 900 条查询级记录。星号标出已标注正例。

~~~bash
python scripts/replay_demo.py --qid 1292
python scripts/replay_demo.py --qid 1362
~~~

查询 1292 的正例在初排、仅按模型排序、名次融合时分别排在第 1、13、5。查询 1362 则是第 15、1、8。保留初排名次有时能纠正模型的错误，也会削弱正确的改判。[复查融合方法与逐条结果](docs/experiments.md#08--保留初排名次)

## 主要发现

| 全量测试 | BM25 | BGE | 等权 RRF | 加权 RRF¹ |
|---|---:|---:|---:|---:|
| SciFact，300 条 | 0.6870 | 0.7127 | **0.7235** | 0.7210 |
| FiQA2018，648 条 | 0.2514 | **0.4035** | 0.3619 | 0.3969 |

表内为初排 nDCG@10。¹ 加权 RRF 在 SciFact 报告五折折外结果，在 FiQA2018 使用源域冻结权重。两套数据合计 948 条查询，覆盖 62,821 篇文档。

![两套检索任务的 nDCG@10 配对差值与 95% 区间](docs/retrieval.svg)

**改善候选池有效。** SciFact 的 300 条测试查询中，BM25 和 BGE 等权融合将 nDCG@10 从 0.6870 提高到 **0.7235**，Recall@100 从 0.9127 提高到 **0.9650**。前百至少命中一个正例的查询从 275 条增至 290 条。相对 BM25 的 nDCG@10 差值为 +0.0365，配对 bootstrap 的 95% 区间为 [+0.0158, +0.0574]。相对单独使用 BGE 的区间跨零。[查看比较](reports/02-scifact-hybrid/rrf-vs-bm25/comparison.json)

**不同领域的最佳初排不同。** FiQA2018 上单独使用 BGE 的 nDCG@10 最高。等权融合比 BGE 低 0.0416。将 SciFact 选定的 BGE 权重 0.75 冻结后迁移，差距缩至 0.0065，区间跨零。[加权与等权](reports/02-fusion-transfer/target/vs-rrf/comparison.json) · [加权与 BGE](reports/02-fusion-transfer/target/vs-dense/comparison.json)

**下游候选数减半仍能保留更多正例。** 从每条 100 篇 BM25 文档换成 50 篇等权融合文档，平均候选 Recall 在 [SciFact](reports/02-fusion-transfer/scifact-half-depth/comparison.json) 从 0.9127 升至 0.9443，在 [FiQA2018](reports/02-fusion-transfer/fiqa-half-depth/comparison.json) 从 0.5593 升至 0.6358。若逐对送入重排器，待打分文档对共从 94,800 减至 47,400。两路召回仍各取 100，尚不能推断端到端时间、费用或生成 token 减半。

**按难度分配预算有时会损失覆盖。** FiQA2018 的 648 条查询共用 23,280 个候选名额。均匀分配的候选 Recall 为 0.4530，学习路由为 0.4378，按首两名分差分配为 0.4328。学习路由相对均匀分配的 95% 区间包含零。相同文档对数量也不保证生成成本相同。[查看对照](reports/03-budget/vs-balanced/comparison.json)

以上四项结论针对候选阶段。Rank1 与自行训练的 Qwen 另有[重排表](docs/results.md#重排)。样本前缀用于检查，论文 7B 模型的结果不可直接与本项目的 1.5B 复测比较。

## 大模型训练

基于 [Rank1 蒸馏数据](reports/00-data-audit/summary.json) 的 385,791 条记录，清理重复与标签冲突后保留 338,019 对。按查询分组抽样，每组训练 2,048 对，共用 256 对开发样本。用 Qwen2.5-1.5B Base 分别完成三次 LoRA 训练，每次更新 36,932,608 个参数，训练 128 步。

标签版在开发集的二分类正确数从 168 增至 221。两版推理监督的开发集 loss 分别为 0.9358 和 0.9367。两种监督覆盖的 token 不同，二分类准确率也不能代替最终检索指标。[训练设置与三组曲线](docs/experiments.md#05--三组监督微调) · [模型实测表](docs/results.md#重排)

## 方法和代码

| 环节 | 设计 | 关键实现 |
|---|---|---|
| 数据与基线 | 固定上游提交、模型和数据指纹，核验候选排序与同分规则 | [版本清单](assets.json) · [评测器](scripts/evaluate.py) |
| 混合检索 | BGE 向量归一化、分块全库检索、倒数排名融合，五折选择权重并冻结迁移 | [召回](docs/hybrid.md) · [权重迁移](docs/weighted_rrf.md) |
| 预算分配 | 固定深度、等预算随机期望、首两名分差、岭回归收益预测 | [对照](docs/policy.md) · [无目标标签迁移](docs/learned-router.md) |
| 推理重排 | 上游评分类，两阶段生成计数，按输入指纹与文档顺序校验断点 | [评分](scripts/run_rank1.py) · [兼容后端](scripts/hf_backend.py) |
| 监督微调 | Qwen2.5-1.5B，LoRA 秩 32，比较标签监督、推理监督与高重叠负例 | [数据清理和训练](train_ext/README.md) · [同候选比较](slurm/eval_merged.sbatch) |
| 排序融合 | 对同一候选集保留初排名次，固定参数后比较两种排序 | [回放任务](slurm/blend.sbatch) · [离线演示](scripts/replay_demo.py) |

**一次融合失败。** 查询 1363 的已标注相关文档排在 BM25 首位，BGE 的前 100 篇中没有它。融合时两路共同命中的文档累积分数更高，导致该正例跌到第 16 位。可对照查询 239，两路分别排在第 13、11 位的正例融合后升至第 2 位。[逐查询变化](reports/02-scifact-hybrid/rrf-vs-bm25/changes.csv)

## 如何复核

只需 Python 3.10+ 即可从归档 CSV 复算均值和候选预算，检查比较方向、配置指纹和打分完整性。

~~~bash
python scripts/check_reports.py
python scripts/scoreboard.py
~~~

要从公开候选重新计算 SciFact，另需 curl 和可用的 Hugging Face 下载通道。

~~~bash
export ROOT="$PWD/artifacts"
python scripts/fetch.py --root "$ROOT" scifact rank1-run-files
python scripts/evaluate.py --run "$ROOT/data/runs/SciFact_default_predictions.json" \
  --qrels "$ROOT/data/scifact/qrels/test.tsv" --depths 10,20,50,100 \
  --out-dir "$ROOT/results/00-scifact-bm25"
~~~

GPU、CPU 和 Slurm 的完整命令见[复现指南](docs/reproduction.md)。原始语料、模型权重、训练文本和生成原文留在计算环境。仓库保存指标、逐查询差值、数字分数、参数和训练曲线。

## 归属与范围

原模型、训练数据和提示方法来自 Orion Weller 等作者的 [Rank1 论文](https://arxiv.org/abs/2502.18418) 与 [MIT 上游仓库](https://github.com/orionw/rank1/blob/30585c2f3166b3df03e3b8f2d496d6dc5db68a9b/LICENSE)。本项目独立维护离线评测、混合检索、预算分配、训练对照和实验报告。使用的 [公开初排](https://huggingface.co/datasets/jhu-clsp/rank1-run-files)、[训练样本](https://huggingface.co/datasets/jhu-clsp/rank1-training-data)、[BGE](https://huggingface.co/BAAI/bge-small-en-v1.5) 与 [Qwen](https://huggingface.co/Qwen/Qwen2.5-1.5B) 沿用各自许可。
