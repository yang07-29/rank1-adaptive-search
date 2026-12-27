# 实验结果索引

此页从已归档报告生成。运行中的作业和未校验的分片不计入。每个数字都能追溯到对应配置和逐查询结果。

[结果图与数据来源](figures.md) · [图册 PDF](rank-results.pdf) · [逐题预算与蒸馏](partial-ranking.md) · [CPU 推理](partial-cpu.md) · [现场检索](live-index.md)

## CQADupStack · 金融域参数跨社区复测

[方案和复现](cqa.md) · [逐题记录](../reports/24-cqa/paired.csv) · [汇总](../reports/24-cqa/metrics.json) · [权重重配](../reports/24-cqa/routing.json)

| 静态 nDCG@10 | 动态 nDCG@10 | 动态减静态 | 95% 分层区间 | 胜 / 平 / 负 | 正社区 |
|---:|---:|---:|---:|---:|---:|
| 0.38965 | 0.39321 | +0.00356 | [-0.00077, +0.00809] | 34 / 588 / 26 | 9/12 |

每社区 54 题，共享 6,480 个 Qwen 评分。稳定性判据未通过。社区内随机重配同一批权重，精确期望 0.38875，原配对高 +0.00446。重配只用来诊断机制。

## FiQA2018 · 固定每题十篇之后再分配检索权重

每行均为 648 题、6,480 对评分。按行比较 nDCG@10。静态与动态权重额外使用金融训练集和开发集。
[训练、复测与失败案例](fusion.md) · [主比较与消融](fusion-protocol.md)

| 评分来源 | 旧融合 | 固定规则 | 领域静态 | 领域动态 | 固定减旧版及 95% 区间 |
|---|---:|---:|---:|---:|---:|
| [fresh_fp32](../reports/23-fusion/fresh/metrics.json) | 0.41185 | 0.42235 | 0.42273 | 0.42635 | +0.01050 [+0.00299, +0.01811] |
| [archived_bf16](../reports/23-fusion/archive/metrics.json) | 0.41036 | 0.42149 | 0.42302 | 0.42591 | +0.01113 [+0.00365, +0.01853] |

## FiQA2018 · 648 条查询的评分预算

对应同一批历史候选。分数为平均 nDCG@10，预算按可读取的 Qwen 评分对数计算。

| 预算占比 | 评分对数 | 每题固定篇数 | 固定篇数得分 | 按分歧选整题 | 随机选整题期望 |
|---:|---:|---:|---:|---:|---:|
| 0% | 0 | 0 | 0.38962 | 0.38485 | 0.38485 |
| 25% | 3,240 | 5 | 0.40800 | 0.40279 | 0.39385 |
| 50% | 6,480 | 10 | 0.41036 | 0.41153 | 0.40285 |
| 75% | 9,720 | 15 | 0.41586 | 0.41491 | 0.41185 |
| 100% | 12,960 | 20 | 0.42085 | 0.42085 | 0.42085 |

固定十篇减按分歧选整题为 -0.00117，95% 配对区间 [-0.00882, +0.00696]。零预算时固定篇数方案用学生模型，整题方案只用检索特征。

## 两项事后诊断

- [全量学习排序与初排](../reports/19-first-hits/summary.json)的首位命中率分别为 41.82% 和 33.64%，新增 62 题，丢失 9 题。
- [每题十篇与拼接对照](../reports/20-unread/summary.json)使用相同的已读名单。前十命中从 430 增至 435 题，双侧精确 McNemar 检验 p = 0.302。

## 初排

| 数据集 | 方法 | 查询数 | nDCG@10 | MRR@10 | Recall@100 | 前百命中查询 |
|---|---|---:|---:|---:|---:|---:|
| SciFact | [BM25](../reports/00-scifact-bm25/summary.json) | 300 | 0.6870 | 0.6503 | 0.9127 | 275 |
| SciFact | [BGE](../reports/02-scifact-hybrid/dense/summary.json) | 300 | 0.7127 | 0.6822 | 0.9417 | 283 |
| SciFact | [RRF](../reports/02-scifact-hybrid/rrf/summary.json) | 300 | 0.7235 | 0.6875 | 0.9650 | 290 |
| SciFact | [加权融合，折外](../reports/02-fusion-transfer/source/oof/summary.json) | 300 | 0.7210 | 0.6891 | 0.9417 | 283 |
| FiQA2018 | [BM25](../reports/00-fiqa-bm25/summary.json) | 648 | 0.2514 | 0.3075 | 0.5593 | 490 |
| FiQA2018 | [BGE](../reports/02-fiqa-hybrid/dense/summary.json) | 648 | 0.4035 | 0.4879 | 0.6963 | 556 |
| FiQA2018 | [RRF](../reports/02-fiqa-hybrid/rrf/summary.json) | 648 | 0.3619 | 0.4329 | 0.6927 | 557 |
| FiQA2018 | [加权融合，迁移](../reports/02-fusion-transfer/target/frozen/summary.json) | 648 | 0.3969 | 0.4701 | 0.6963 | 556 |

## 重排

各行仅与同行初排配对。不同模型、设备、解码上限、候选深度和查询范围之间不能直接归因。标签模型每个分类位置按 1 个 token 计。推理模型包含额外补判。秒数按打分批次分摊，复用分数沿用原批次耗时，不能用来估计在线延迟或本次新增耗时。

| 实验 | 查询数 × 深度 | 上限 | 初排 | 重排 | Δ nDCG@10 | 生成 token | 截断 / 补判 | 秒 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [01-cpu-check](../reports/01-cpu-check/eval/summary.json) | 2 × 10 | 512 | 0.5000 | 0.3155 | -0.1845 | 7,619 | 0 / 0 | 299.9 |
| [01-cpu-matched](../reports/01-cpu-matched/eval/summary.json) | 10 × 20 | 512 | 0.6480 | 0.6466 | -0.0014 | 69,173 | 3 / 3 | 3739.8 |
| [01-native-rank1](../reports/01-native-rank1/eval/summary.json) | 10 × 20 | 8192 | 0.6480 | 0.6849 | +0.0369 | 69,080 | 0 / 0 | 110.4 |
| [01-scifact-rank1](../reports/01-scifact-rank1/eval/summary.json) | 300 × 100 | 8192 | 0.6870 | 0.7127 | +0.0256 | 9,710,688 | 6 / 6 | 3424.2 |
| [01-vllm-pilot](../reports/01-vllm-pilot/eval/summary.json) | 10 × 100 | 8192 | 0.6480 | 0.6195 | -0.0285 | 346,388 | 0 / 0 | 111.9 |
| [06-cpu-hard-reasoning-t512](../reports/06-cpu-hard-reasoning-t512/eval/summary.json) | 10 × 20 | 512 | 0.6480 | 0.4964 | -0.1516 | 66,357 | 3 / 3 | 2499.0 |
| [06-cpu-standard-label](../reports/06-cpu-standard-label/eval/summary.json) | 10 × 20 | 1 | 0.6480 | 0.6868 | +0.0388 | 200 | 0 / 0 | 384.0 |
| [06-cpu-standard-reasoning-t512](../reports/06-cpu-standard-reasoning-t512/eval/summary.json) | 10 × 20 | 512 | 0.6480 | 0.4246 | -0.2234 | 66,468 | 2 / 2 | 4869.9 |
| [06-fiqa-rrf-bf16](../reports/06-fiqa-rrf-bf16/eval/summary.json) | 648 × 20 | 1 | 0.3619 | 0.3668 | +0.0050 | 12,960 | 0 / 0 | 202.0 |
| [06-native-hard-reasoning-t512](../reports/06-native-hard-reasoning-t512/eval/summary.json) | 10 × 20 | 512 | 0.6480 | 0.3747 | -0.2733 | 66,293 | 3 / 3 | 103.9 |
| [06-native-standard-label](../reports/06-native-standard-label/eval/summary.json) | 10 × 20 | 1 | 0.6480 | 0.6868 | +0.0388 | 200 | 0 / 0 | 4.4 |
| [06-native-standard-reasoning-t512](../reports/06-native-standard-reasoning-t512/eval/summary.json) | 10 × 20 | 512 | 0.6480 | 0.4316 | -0.2165 | 65,823 | 0 / 0 | 100.1 |
| [06-scifact-label](../reports/06-scifact-label/eval/summary.json) | 300 × 20 | 1 | 0.6870 | 0.7058 | +0.0188 | 6,000 | 0 / 0 | 4796.3 |
| [06-scifact-rrf-bf16](../reports/06-scifact-rrf-bf16/eval/summary.json) | 300 × 20 | 1 | 0.7235 | 0.7038 | -0.0198 | 6,000 | 0 / 0 | 93.9 |
| [06-scifact-rrf-label](../reports/06-scifact-rrf-label/eval/summary.json) | 300 × 20 | 1 | 0.7235 | 0.7094 | -0.0141 | 6,000 | 0 / 0 | 4760.1 |

[01-cpu-check 配置](../reports/01-cpu-check/config.json) · [01-cpu-matched 配置](../reports/01-cpu-matched/config.json) · [01-native-rank1 配置](../reports/01-native-rank1/config.json) · [01-scifact-rank1 配置](../reports/01-scifact-rank1/config.json) · [01-vllm-pilot 配置](../reports/01-vllm-pilot/config.json) · [06-cpu-hard-reasoning-t512 配置](../reports/06-cpu-hard-reasoning-t512/config.json) · [06-cpu-standard-label 配置](../reports/06-cpu-standard-label/config.json) · [06-cpu-standard-reasoning-t512 配置](../reports/06-cpu-standard-reasoning-t512/config.json) · [06-fiqa-rrf-bf16 配置](../reports/06-fiqa-rrf-bf16/config.json) · [06-native-hard-reasoning-t512 配置](../reports/06-native-hard-reasoning-t512/config.json) · [06-native-standard-label 配置](../reports/06-native-standard-label/config.json) · [06-native-standard-reasoning-t512 配置](../reports/06-native-standard-reasoning-t512/config.json) · [06-scifact-label 配置](../reports/06-scifact-label/config.json) · [06-scifact-rrf-bf16 配置](../reports/06-scifact-rrf-bf16/config.json) · [06-scifact-rrf-label 配置](../reports/06-scifact-rrf-label/config.json)

## 保留初排次序的重排实验

把初排名次与模型名次做等权倒数排名融合，常数 60。同一行重用完全相同的候选和模型分数。各列均为 SciFact nDCG@10。

| 候选与模型 | 深度 | 初排 | 仅按模型排序 | 融合 | 融合相对初排的差值及 95% 区间 |
|---|---:|---:|---:|---:|---:|
| [bm25-label](../reports/08-blend-bm25-label/eval/summary.json) | 20 | 0.6870 | 0.7058 | 0.7230 | +0.0359 [+0.0228, +0.0497] |
| [bm25-rank1](../reports/08-blend-bm25-rank1/eval/summary.json) | 100 | 0.6870 | 0.7127 | 0.7292 | +0.0422 [+0.0224, +0.0626] |
| [rrf-label](../reports/08-blend-rrf-label/eval/summary.json) | 20 | 0.7235 | 0.7094 | 0.7472 | +0.0237 [+0.0087, +0.0385] |

## 冻结后跨领域重排

所有列报告 nDCG@10。两域模型使用同一份 BF16 权重。学习排序与去掉模型特征的对照均在 SciFact 五折生成折外结果，再冻结参数用于 FiQA2018。BGE 单路基线使用独立候选，其余方案共享每条查询的同一批 20 篇。

| 任务 | BGE | RRF | 仅分类器 | 等权融合 | 仅学习召回特征 | 学习全部特征 |
|---|---:|---:|---:|---:|---:|---:|
| [SciFact 折外](../reports/06-scifact-rrf-bf16/eval/summary.json) | 0.71271 | 0.72353 | 0.70377 | 0.74385 | 0.72406 | 0.75209 |
| [FiQA2018 迁移](../reports/06-fiqa-rrf-bf16/eval/summary.json) | 0.40347 | 0.36187 | 0.36682 | 0.39831 | 0.38485 | 0.42085 |

[冻结规则](transfer-protocol.md) · [模型与各折参数](../reports/11-pairwise/model.json) · [金融领域分类特征消融](../reports/10-fiqa-transfer/learned-vs-retrieval/comparison.json)

## LoRA 训练

开发集损失仅在同一监督目标内可比。推理版监督大量中间 token，标签版只监督答案和结束符。训练耗时不计底座加载、开发集验证和合并。

| 实验 | 样本 | 步数 | 更新参数 | 监督 token | 开发损失，前 → 后 | 训练分钟 |
|---|---:|---:|---:|---:|---:|---:|
| [05-hard-reasoning](../reports/05-hard-reasoning/metrics.json) | 2,048 | 128 | 36,932,608 | 502,630 | 1.6431 → 0.9367 | 62.8 |
| [05-standard-label](../reports/05-standard-label/metrics.json) | 2,048 | 128 | 36,932,608 | 4,096 | 3.2677 → 0.1629 | 22.5 |
| [05-standard-reasoning](../reports/05-standard-reasoning/metrics.json) | 2,048 | 128 | 36,932,608 | 505,041 | 1.6431 → 0.9358 | 61.4 |

## [SciFact 候选覆盖](../reports/03-budget/scifact/summary.json)

| 方案 | 文档对 | 候选 Recall |
|---|---:|---:|
| fixed@20 | 6,000 | 0.8569 |
| fixed@36 | 10,800 | 0.8802 |
| random_expected | 10,800 | 0.8681 |
| adaptive | 10,800 | 0.8799 |
| fixed@100 | 30,000 | 0.9127 |

## [FiQA2018 候选覆盖](../reports/03-budget/fiqa/summary.json)

| 方案 | 文档对 | 候选 Recall |
|---|---:|---:|
| fixed@20 | 12,960 | 0.3954 |
| balanced | 23,280 | 0.4530 |
| random_expected | 23,280 | 0.4280 |
| adaptive | 23,280 | 0.4328 |
| fixed@100 | 64,800 | 0.5593 |
| [学习路由](../reports/03-budget/learned-fiqa/summary.json) | 23,280 | 0.4378 |

## [SciFact 实际模型分数回放](../reports/07-scifact-replay/controls/summary.json)

| 方案 | 文档对 | nDCG@10 | token |
|---|---:|---:|---:|
| fixed@20 | 6,000 | 0.7268 | 1,975,632 |
| fixed@36 | 10,800 | 0.7217 | 3,529,607 |
| random_expected | 10,800 | 0.7240 | 3,522,643 |
| adaptive | 10,800 | 0.7241 | 3,534,823 |
| fixed@100 | 30,000 | 0.7127 | 9,710,688 |
| [学习路由](../reports/07-scifact-replay/oof/summary.json) | 10,800 | 0.7266 | 3,559,736 |

在仓库根目录运行 `python scripts/scoreboard.py` 刷新此页。
