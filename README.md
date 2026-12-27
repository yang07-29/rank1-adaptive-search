# Rank1 Adaptive Search

检索器和大模型对同一篇文档给出了不同的名次，该信哪一个？在 SciFact 上复测 [Rank1-1.5B](https://github.com/orionw/rank1/tree/30585c2f3166b3df03e3b8f2d496d6dc5db68a9b) 后，我用 BM25 和 BGE 召回候选，微调 Qwen2.5-1.5B 判断相关性，再用同一问题下的文档偏好学习如何组合这些信号。最后固定参数，在 FiQA2018 金融问答上验证。

[64 秒搜索实录（MP4，中文字幕）](docs/rank1-demo.mp4) · [结果与逐项证据](docs/results.md) · [实验记录与失败案例](docs/experiments.md) · [完整复现指南](docs/reproduction.md) · [评测协议](docs/evaluation.md)

**试用搜索界面**　安装 PySide6 后运行 `python scripts/search_demo.py`，Windows 可双击 `demo.cmd`。搜“新股”和“低价股”各试一次，点候选标题能查看两篇文档的五项分差。[本地操作说明](docs/reproduction.md#金融问答演示) · [发布版视频下载](https://raw.githubusercontent.com/yang07-29/rank1-adaptive-search/main/docs/rank1-demo.mp4)

界面回放已核验的离线评分，六个案例可用中文关键词检索，全部 648 条可按编号查看。实验的实际输入为英文。

## 从科学文献到金融问答

**FiQA2018 上，学习排序的 nDCG@10 达到 0.4209。** 在全部 648 条查询上，原先的等权融合得到 0.3983，低于单路 BGE 的 0.4035。新排序器把检索名次与 Qwen 相关性分数结合起来，沿用等权融合已经计算的 12,960 个分类分数。相对等权融合，167 条查询改善、381 条不变、100 条退步。

| 评测范围 | 仅按分类器排序 | 等权名次融合 | 仅学习召回特征 | 学习全部特征 |
|---|---:|---:|---:|---:|
| [SciFact 五折折外，300 条](reports/06-scifact-rrf-bf16/eval/summary.json) | 0.7038 | 0.7438 | 0.7241 | **0.7521** |
| [FiQA2018 冻结迁移，648 条](reports/06-fiqa-rrf-bf16/eval/summary.json) | 0.3668 | 0.3983 | 0.3849 | **0.4209** |

**学权重本身带来多少提升？** 原来的等权方法只看两个名次。补做[相同五项特征的等权对照](reports/12-weight-control/fiqa.json)后，直接求和已达 0.4169，拟合权重再提高 0.0040。这个事后分析区分了特征与计分规则的改变，以及固定特征下权重拟合的作用。

![金融问答中的两条标注答案。查询 6800 从第 14 名升至第 1 名，查询 4968 从第 2 名升至第 1 名又退至第 3 名。](docs/transfer.svg)

*图 1　上方每条线对应一篇文档，彩色线标出有相关性标注的回答。下方比较这篇回答与排名最高的另一篇候选。向右的条形为加分，向左为减分，五项合计等于两篇文档的模型分差。*

在问题 4968 上，标注回答排在第三。与第一名相比，它主要输在 BGE 名次上。与第二名相比，它的三项检索特征反而都占优，落后来自分类器。两次比较可以分别[逐项复算](docs/experiments.md#12-逐项复核分差)。

移除分类器名次和条件概率后重新拟合，金融问答上的 nDCG@10 从 0.4209 回落到 0.3849。完整模型相对[这组消融](reports/10-fiqa-transfer/learned-vs-retrieval/comparison.json)提高 0.0360，95% 配对区间为 [+0.0254, +0.0470]。相对[等权融合](reports/10-fiqa-transfer/learned-vs-blend/comparison.json)提高 0.0225，区间为 [+0.0135, +0.0315]。SciFact 上相对等权的区间跨零。

本轮两域均用 BF16、同一份模型和相同批量。旧版 SciFact 使用 CPU FP32，结果另列。FiQA2018 的初排指标在前一轮已知，未用其相关性标注拟合排序器或选取超参数。[实验前锁定的方案](https://github.com/yang07-29/rank1-adaptive-search/commit/2baad18) · [损失函数与防泄漏检查](docs/transfer-protocol.md) · [查询案例](docs/experiments.md#11--冻结成对排序器)

## Qwen 的计算预算

| 实验 | 观察 | 适用范围 |
|---|---|---|
| [哪些查询值得交给模型](docs/query-gate.md) | 只选 324 条时，预测重排收益得到 0.41097，随机期望 0.40285，简单检索分歧规则 0.41153 | 648 条查询的离线模拟。按计划打分 6,480 对，全量得分 0.42085 |
| [同样多的输入能否更快打完分](docs/batches.md) | A100 上，按长度组批使中位耗时从 14.116 秒降至 7.047 秒，3 条查询换了首位 | 单独抽取 48 条、960 对。只计分类打分，nDCG@10 从 0.40853 变成 0.40725 |

两项实验分别研究打分数量和单位时间的处理量，没有联合测量线上延迟。按检索分歧挑选略高于预测收益，两者差值的配对区间跨零。

**本地复核**　前两条命令只需 Python 3.10+ 标准库，可核对 4,740 组排名并解释具体文档的分差。最后一条使用 NumPy 重新拟合两套排序器及各自的五折版本。全程无需下载权重。

~~~bash
python scripts/replay_transfer.py --qid 6800
python scripts/explain_ranking.py --qid 4968 --other 165163
python scripts/replay_transfer.py --refit
~~~

## SciFact 重排对照

在 SciFact 全部 300 条查询上，混合召回后把前 20 篇交给自己微调的 Qwen2.5-1.5B 分类器。完全按模型分数排序时，nDCG@10 从 **0.7235 降到 0.7094**。让初排和模型各投一票，通过等权倒数排名融合保留两路信息，结果升至 **0.7472**。两种重排共用 6,000 个分数，没有增加模型调用。

| SciFact 路径 | nDCG@10 | 参照与差值 | 95% 配对区间 |
|---|---:|---:|---:|
| 公开 BM25 | 0.6870 | — | — |
| BM25 → 作者 Rank1-1.5B 重排前 100 篇 | 0.7127 | 相对 BM25 +0.0256 | [−0.0089, +0.0579] |
| BM25 与 BGE 混合初排 | 0.7235 | 相对 BM25 +0.0365 | [+0.0158, +0.0574] |
| 混合初排 → 仅按分类器排序 | 0.7094 | 相对混合初排 −0.0141 | [−0.0418, +0.0134] |
| 混合初排 → 初排与分类器名次融合 | **0.7472** | 相对混合初排 +0.0237 | [+0.0087, +0.0385] |

融合相对[纯分类器排序](reports/08-blend-rrf-label/vs-model/comparison.json)有 69 胜、200 平、31 负。相对[公开 BM25](reports/08-blend-rrf-label/vs-bm25/comparison.json)的总差值为 +0.0602，其中包含召回和排序两处改动。这是第一轮 CPU FP32 的探索性实验。新一轮在两个领域都使用 BF16，单独记录了[运行配置变化的影响](reports/10-scifact-transfer/bf16-vs-fp32/comparison.json)。

**本地演示**　只需 Python 3.10+，无需下载权重。脚本从归档分数和正例位置重新计算三种次序，核对全部 900 条查询级记录。星号标出已标注正例。

~~~bash
python scripts/replay_demo.py --qid 1292
python scripts/replay_demo.py --qid 1362
~~~

查询 1292 的正例在初排、仅按模型排序、名次融合时分别排在第 1、13、5。查询 1362 则是第 15、1、8。保留初排名次有时能纠正模型的错误，也会削弱正确的改判。[复查融合方法与逐条结果](docs/experiments.md#08--保留初排名次)

## 重排深度与推理成本

在 SciFact 的 300 条查询上，按作者公开的 BM25 候选文件取前 100 篇，用 vLLM 0.7.2 调用原版评分器。共生成 **9,710,688 个 token**，6 对触及长度上限并补判。上游模型重排后 nDCG@10 为 **0.7127**，相比初排有 71 条改善、176 条不变、53 条退步。[评分配置](reports/01-scifact-rank1/config.json) · [完整评测](reports/01-scifact-rank1/eval/summary.json) · [分数缓存](reports/01-scifact-rank1/scores.jsonl)

**在这批数据上，固定取前 20 篇值得优先验证。** 只回放前 20 篇，计入 1,975,632 个生成 token，比前 100 篇减少 79.66%，nDCG@10 为 0.7268。差值的[配对区间](reports/09-contrasts/shallow-vs-full/comparison.json)为 [−0.0008, +0.0288]，尚不能断言质量更好。这里测算的是离线生成量，线上延迟仍需单独测试。

同样使用 10,800 个候选对时，五折学习路由比固定取 36 篇高 0.00492，但相对三种等预算对照的区间都跨零。实际部署前应先验证简单策略。[实验设计与局限](docs/experiments.md#07--用原模型分数回放预算分配)

![SciFact 上固定深度的质量与生成量曲线，以及学习路由的实测点](docs/budget.svg)

*图 2　蓝线逐一回放固定深度 K = 10 至 100，方块表示五折学习路由。横轴只统计选中候选的生成量。曲线用于探索，不能据此确定最佳部署深度。*

## 两个领域的检索结果

| 全量测试 | BM25 | BGE | 等权 RRF | 加权 RRF¹ |
|---|---:|---:|---:|---:|
| SciFact，300 条 | 0.6870 | 0.7127 | **0.7235** | 0.7210 |
| FiQA2018，648 条 | 0.2514 | **0.4035** | 0.3619 | 0.3969 |

表内为初排 nDCG@10。¹ 加权 RRF 在 SciFact 报告五折折外结果，在 FiQA2018 使用源域冻结权重。两套数据合计 948 条查询，覆盖 62,821 篇文档。

![两套检索任务的 nDCG@10 配对差值与 95% 区间](docs/retrieval.svg)

*图 3　前一种方法减去后一种方法。横线为按查询配对抽样 5,000 次得到的 95% 区间，竖虚线表示没有差异。*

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
| 学习排序 | 查询等权的成对逻辑损失，五折预测、冻结迁移与分类特征消融 | [拟合](scripts/pairwise_rank.py) · [离线重训](scripts/replay_transfer.py) |

**一次融合失败。** 查询 1363 的已标注相关文档排在 BM25 首位，BGE 的前 100 篇中没有它。融合时两路共同命中的文档累积分数更高，导致该正例跌到第 16 位。可对照查询 239，两路分别排在第 13、11 位的正例融合后升至第 2 位。[逐查询变化](reports/02-scifact-hybrid/rrf-vs-bm25/changes.csv)

## 如何复核

只需 Python 3.10+ 即可从归档 CSV 复算均值和候选预算，检查比较方向、配置指纹和打分完整性。

~~~bash
python scripts/check_reports.py
python scripts/scoreboard.py
python scripts/plot_budget.py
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
