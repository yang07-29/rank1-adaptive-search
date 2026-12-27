# Rank1 Adaptive Search

给定 20 篇候选文档，如果每次搜索只允许 Qwen 读 10 篇，剩下的 10 篇该排在哪里？

在复测 [Rank1-1.5B](https://github.com/orionw/rank1/tree/30585c2f3166b3df03e3b8f2d496d6dc5db68a9b) 的基础上，用 LoRA 微调 Qwen2.5-1.5B 判断相关性，在 SciFact 学习融合检索与模型信号，冻结后迁移到金融问答。FiQA2018 上，**全量重排将 nDCG@10 从两路名次等权的 0.3983 提高到 0.4209。每题只读一半，得分为 0.4104。**

[64 秒搜索演示](docs/rank1-demo.mp4) · [用新问题现场检索](docs/live-index.md) · [重排方法与推导](docs/partial-ranking.md) · [实验记录](docs/experiments.md) · [结果索引](docs/results.md) · [复现指南](docs/reproduction.md)

![同一组候选分别采用混合初排、两路等权和学习排序，首位命中的查询为 218、244 和 271 条。](docs/rank-flow.png)

三列是同一批候选的三种排序。每段色带都比较相邻两列，底部的 62 条改善与 9 条退步则直接比较首尾两列。这里统计首位是否命中，nDCG@10 还会考虑其余位置和多篇相关文档。[逐条核查 648 条查询](reports/06-fiqa-rrf-bf16/eval/per_query.csv)

## 用同一道题复查两种预算

在仓库根目录使用 Python 3.10+ 和 NumPy。前三条命令依次显示原排序、调用模型的文档名单，以及读到十个分数后排出的完整列表。离线回放无需模型权重。

~~~bash
python scripts/replay_transfer.py --qid 6800
python scripts/run_partial.py --qid 6800 --k 10 --plan-only
python scripts/run_partial.py --qid 6800 --k 10
~~~

看文档 **35191**。它在初排中排第 14，截取前十就看不到它。改用只读检索特征的排序器挑十篇，它进入了 Qwen 的评分名单。[查看候选选择顺序](reports/17-partial/plan.json) · [看另一个退步的例子](docs/experiments.md#12-逐项复核分差)

- **看历史案例**　安装 PySide6，运行 `python scripts/search_demo.py` 或双击 `demo.cmd`。中文关键词可查六个案例，查询编号可查全部 648 条。点击两篇文档，逐项比较分差。[操作说明](docs/reproduction.md#金融问答演示) · [下载静音中文字幕视频](https://raw.githubusercontent.com/yang07-29/rank1-adaptive-search/main/docs/rank1-demo.mp4)
- **输入新英文问题**　[命令行](scripts/live_search.py)在 57,638 篇文档中做 BM25 和 BGE 检索，按指定篇数运行 Qwen，再对全部候选排序。需要本地模型、语料与索引。[三次真实请求](reports/18-live/trace.jsonl)使用自建 BM25，未做相关性标注。下文的指标只对应历史基准。

## 先确认提升来自哪里

用 SciFact 的 5,606 对文档偏好拟合成对逻辑损失，按查询等权。五项特征为 BM25、BGE、RRF 和 Qwen 的名次折扣，加上 Qwen 在两个标签之间归一化的 true 分数。FiQA2018 不参与参数拟合。两路等权与学习排序共用 12,960 个模型分数。

![在四种对照下分开计算学习排序带来的增益，固定相同五项特征后，单独拟合权重的提升为 0.00397。](docs/rank-gains.png)

| nDCG@10 | Qwen 单独排序 | 初排和 Qwen 名次等权 | 只拟合检索特征 | 五项特征学习排序 |
|---|---:|---:|---:|---:|
| [SciFact · 五折折外 300 题](reports/06-scifact-rrf-bf16/eval/summary.json) | 0.7038 | 0.7438 | 0.7241 | **0.7521** |
| [FiQA2018 · 冻结迁移 648 题](reports/06-fiqa-rrf-bf16/eval/summary.json) | 0.3668 | 0.3983 | 0.3849 | **0.4209** |

相对[两路等权](reports/10-fiqa-transfer/learned-vs-blend/comparison.json)的 +0.02254 同时包含特征和计分规则的改变。用[五项等权](reports/12-weight-control/fiqa.json)做事后对照，才能单独考察拟合权重的影响。SciFact 上学习排序相对两路等权的区间跨零。[查看实验设计与原版复测](docs/baselines.md) · [冻结协议](docs/transfer-protocol.md)

## 每题限十篇，和全局减半有什么区别？

1. **先选再看。** 只用检索特征选十篇交给 Qwen。未选中的文档保留竞争前十的机会。
2. **预测缺失分数。** 用 6,000 个源域教师分数训练集合网络。每篇输出 17 档分布，表示 Qwen 可能给出的分数。单个网络有 3,025 个参数。
3. **计算名次折扣的期望。** 给定一篇的分数，递推有多少篇会排在它前面。在条件独立近似下，对名次折扣取期望，再和检索特征融合。[训练](train_ext/distill_partial.py) · [名次递推](scripts/partial_rank.py) · [穷举与边界测试](tests/test_partial_rank.py)

**主对照共允许读取 6,480 个历史评分。** 每题固定读十篇为 0.41036。只给检索分歧最大的 324 题读满二十篇、其余跳过为 0.41153。平均差 −0.00117，95% 配对区间 [−0.00882, +0.00696]。每题十篇满足独立请求的硬上限，现有数据无法确认其平均质量更高或两者等效。

![相同总预算下每题十篇有 123 胜、436 平、89 负。平均损失大于平均收益，净分差为负。](docs/rank-swings.png)

用均值直接补分得到 0.41020，与递推法的差距很小。重训、均值对照、5 档预算曲线和失败样本见[完整实验](docs/partial-ranking.md)。[评测前写下的方案](docs/partial-protocol.md) · [冻结预测](https://github.com/yang07-29/rank1-adaptive-search/commit/3de6ef4) · [16 组结果](reports/17-partial/metrics.json) · [分配策略](docs/query-gate.md)

## 真正运行模型时花了多久？

| 独立测量 | 观察 | 限制 |
|---|---|---|
| [CPU · 12 题，FP32](docs/partial-cpu.md) | 全量 240 对 100.74 秒，按检索特征选 120 对 45.72 秒，初排前十 50.29 秒 | 只计评分。后两者相差的 4.57 秒中，4.43 秒来自同一道题 |
| [A100 · 48 题，BF16](docs/batches.md) | 同样 960 对，按长度组批使中位耗时从 14.12 秒降至 7.05 秒 | 3 题首位变化。未测线上端到端延迟 |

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

| 补全与排序 | 掩码蒸馏、分布推断、泊松二项递推 | [逐题回放](scripts/run_partial.py) · [对照评测](scripts/eval_partial.py) |
| 现场搜索 | 分片建库、倒排表、精确余弦检索和按预算打分 | [索引](scripts/live_index.py) · [现场调用](scripts/live_search.py) |

## 如何复核

前两条命令只需 Python 3.10+ 即可从归档 CSV 复算均值和候选预算，检查比较方向、配置指纹和打分完整性。

~~~bash
python scripts/check_reports.py
python scripts/scoreboard.py
python scripts/verify_partial_cpu.py  # 需要 NumPy
~~~

[重绘四张结果图](scripts/plot_results.py)需要 Matplotlib 与中文字体。运行 `python scripts/plot_results.py --proof artifacts/figures` 可同时导出 PDF、可编辑 SVG 和 TIFF。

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
