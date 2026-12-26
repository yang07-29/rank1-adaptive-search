# 实验记录

## 00 · SciFact 公开初排复核

**问题**　候选覆盖率是否足以支撑重排，公开初排与论文之间是否一致？

**设置**　固定 [Rank1 公开 run](https://huggingface.co/datasets/jhu-clsp/rank1-run-files/tree/2cad162c75111187ffa70fcd92522cfe22146943)，使用作者引用的 [MTEB 数据快照](https://huggingface.co/datasets/mteb/scifact/tree/0228b52cf27578f30900b9e5271d331663a030d7)。不重新建索引，不运行生成模型。每条查询按初排分数稳定截取 K 篇，评测时同分按 trec_eval 约定对文档 ID 字符串逆序打破平局。

| K | 至少命中一篇的查询数 | 平均 Recall@K | 理想重排 nDCG@10 上限 |
|---:|---:|---:|---:|
| 10 | 251 | 0.8187 | 0.8229 |
| 20 | 261 | 0.8569 | 0.8603 |
| 50 | 267 | 0.8852 | 0.8866 |
| 100 | 275 | 0.9127 | 0.9137 |

**差异排查**　前 100 篇内计算的初排 nDCG@10 为 0.687033。若最终同分依旧采用文件顺序，结果为 0.687360。查询 873 在第 10 和第 11 位存在同分，解释了这两种计算方式的差异。[论文表 6](https://arxiv.org/html/2502.18418v2) 的 BM25S 为 0.691，剩余差异暂未确定。上限假设每次重排都把已召回的标注正例排到最前，仅用作诊断。

**证据**　[机器可读摘要](../reports/00-scifact-bm25/summary.json) · [逐查询结果](../reports/00-scifact-bm25/per_query.csv)。

**下一个问题**　在相同候选上，Rank1 提升和损害排序的查询各有多少？先保留原始提示词和评分方式，再尝试改变候选来源或计算分配。

## 00b · 跨域参照和训练集抽样风险

**检索参照**　[FiQA2018 基线](../reports/00-fiqa-bm25/summary.json)覆盖 648 个查询。nDCG@10 为 0.2514，Recall@100 为 0.5593，490 个查询至少命中一个相关文档。相比 SciFact，FiQA2018 有更多相关内容在前 100 名之外，适合独立检查召回改进。两套数据的标签粒度不同，不直接比较绝对难度。

**训练分布**　逐条读取作者的[训练数据快照](https://huggingface.co/datasets/jhu-clsp/rank1-training-data/tree/912dbf0387843307cc8457bb5b54e6bfa33196f6)，按结束标签后的 true 或 false 统计。[实际共 385,791 对](../reports/00-data-audit/summary.json)，其中 136,080 个正例、249,711 个负例。开头 1,000 条全为正例。正式抽样必须覆盖完整文件并保留正负比例。训练样本按查询分组切分，评测文本仅用于排重，不读取测试标签。

```bash
python scripts/fetch.py --root "$ROOT" fiqa rank1-run-files rank1-training-data
python scripts/audit_training.py --root "$ROOT" --output "$ROOT/results/00-data-audit/summary.json"
python scripts/evaluate.py --run "$ROOT/data/runs/FiQA2018_default_predictions.json" \
  --qrels "$ROOT/data/fiqa/qrels/test.tsv" --depths 10,20,50,100 \
  --out-dir "$ROOT/results/00-fiqa-bm25"
```

## 01 · 公开模型能否从查询一直跑到指标

在 16 核 CPU 上加载 [Rank1-1.5B](https://huggingface.co/jhu-clsp/rank1-1.5b)，使用校验后的上游评分类、SciFact 任务提示和 Transformers 兼容后端。只取候选文件前 2 条查询各 10 篇，FP32 贪心生成，每对最多 512 个 token。20 个有效分数共计 7,619 个输出 token，批次生成总计 299.92 秒，截断与补判均为 0。

[逐查询表](../reports/01-cpu-check/eval/per_query.csv)显示，查询 1 的候选中没有已标注相关文档，查询 3 的首个正例从第 1 移到第 2。重排后的样本 nDCG@10 为 0.3155，低于初排的 0.5000。这个样本用于验证连通性，不支持对模型强弱作判断。[解码配置](../reports/01-cpu-check/config.json) · [分数](../reports/01-cpu-check/scores.jsonl) · [生成统计](../reports/01-cpu-check/telemetry.json)

## 02 · 从候选池中找回漏掉的相关文档

对 SciFact 全部 5,183 篇文档编码，在 300 个查询上进行精确余弦检索，分别评估 BGE-only、BM25 和两路等权 RRF。每路先截取 100 篇，融合后仍保留 100 篇。比较采用相同查询上的 5,000 次配对重采样，种子 42，区间未做多重比较校正。

[等权融合相对 BM25](../reports/02-scifact-hybrid/rrf-vs-bm25/comparison.json) 的 nDCG@10 增加 0.03649，95% 区间为 [0.01579, 0.05738]。67 条改善、210 条不变、23 条退化。至少命中一篇的查询从 275 增至 290。[相对 BGE](../reports/02-scifact-hybrid/rrf-vs-dense/comparison.json) 的增量为 0.01082，区间 [−0.01017, 0.03147] 跨零，不能断言一定胜过单独使用 BGE。

### 查看成功与失败的具体原因

| 查询 ID | 已标注相关文档 ID | BM25 排名 | BGE 排名 | 融合排名 | 现象 |
|---|---|---:|---:|---:|---|
| 1245 | 7662395 | 9 | 2 | 1 | 两路都能找到，累积分数让它升至首位 |
| 239 | 14079881 | 13 | 11 | 2 | 两路各自前十均漏掉，融合后进入前十 |
| 1363 | 8290953 | 1 | 前百未命中 | 16 | 只有词项路线支持，排在多篇双路命中的文档之后 |
| 660 | 1215116 | 1 | 59 | 5 | 稠密检索票数偏低，原本的首位丢失 |

这些例子按[逐查询差值](../reports/02-scifact-hybrid/rrf-vs-bm25/changes.csv)挑选，用于解释机制。RRF 只看排名，无法表达原始分数的置信程度。可在额外开发集测试为高置信度单路首位保留名额的规则。

### 更大权重能否改善融合

在 SciFact 选取 BGE 权重时，全体源域查询上 0.75 的 nDCG@10 为 0.72464，等权为 0.72353。固定五折后，只有四折选 0.75，另一折选 0.5。折外汇总为 0.72100，较等权低 0.00252。[折外区间](../reports/02-fusion-transfer/source/vs-equal/comparison.json) 跨零。源域全部标注已参与参数选择，应视作开发数据。将全源域选出的 [0.75 权重](../reports/02-fusion-transfer/source/weights.json) 冻结，再交给无标签目标域预测入口。

## 03 · 学习路由能否超过均匀分配

BM25 初排分数经过查询内归一化，岭回归用首位差距、头尾分布和截断边界等六个特征预测扩展候选池的 Recall 增量。训练只看 SciFact。每批选择预测收益最高的 20% 查询，向下取整。其余查询保留 20 篇。下表只统计候选池覆盖，不包含任何模型重排收益。

| 数据集 | 总文档对 | 均匀分配 | 随机分配期望 | 首两名分差 | 学习路由 |
|---|---:|---:|---:|---:|---:|
| SciFact，学习路由为五折折外 | 10,800 | 0.8802 | 0.8681 | 0.8799 | 0.8788 |
| FiQA2018，冻结迁移 | 23,280 | 0.4530 | 0.4280 | 0.4328 | 0.4378 |

SciFact 的 300 条查询中只有 22 条能从扩展候选池获得正收益。FiQA2018 用 129 条深层查询和 519 条浅层查询，均匀对照用 600 条深度 36 和 48 条深度 35。学习路由相对均匀分配的差值为 −0.01520，95% 区间为 [−0.03204, 0.00124]。相对分差规则是 +0.00495，区间 [−0.00441, 0.01411]。这些比较不足以证明学习策略更优。当前默认推荐均匀分配，真实重排后的质量和 token 代价需用完整评分缓存另行比较。

[源域折外诊断](../reports/03-budget/transfer/summary.json) · [冻结系数](../reports/03-budget/transfer/model.json) · [均匀对照](../reports/03-budget/vs-balanced/comparison.json) · [分差对照](../reports/03-budget/vs-adaptive/comparison.json) · [随机期望](../reports/03-budget/vs-random_expected/comparison.json)

## 04 · 训练数据与对照构造

规范化后识别出 47,766 条重复记录，另有 6 条记录涉及 2 个标签冲突的查询文档对。最终保留 338,019 对。对 7,753 条规范化评测查询执行精确匹配排除，不能排除语义改写或基座预训练中的重合。

两版训练样本均含 824 个正例、1,224 个负例，开发集 256 对完全一致，训练与开发查询交集为 0。高重叠采样用词集 Dice 选择一半负例，将负例均值从 0.0918 提高到 0.2432。该差异只说明词项重叠增加，是否更难仍需评测。两个真实模型各训练两步的检查确认更新生效。两组均有 36,932,608 个可训练参数，分词检查未剔除超长样本。

[标准抽样](../reports/04-data/standard/manifest.json) · [高重叠负例](../reports/04-data/hard/manifest.json) · [分词核查](../reports/04-train-check/fixture/manifest.json) · [标签训练检查](../reports/04-train-check/label/metrics.json) · [推理训练检查](../reports/04-train-check/reasoning/metrics.json)
