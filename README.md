# Rank1 Adaptive Search

[试两道自由搜索和六题预算实验](docs/laptop.md) · [切换八组 LoRA](docs/adapter-probe.md) · [训练与评测方案](docs/fields-protocol.md) · [复现指南](docs/fields-reproduce.md)

```bash
python -S -m fieldlab.desktop --examples
```

同一批十篇，打开和关闭 LoRA 会把哪篇推到第一？桌面工具可以从原始分差重算排名，再手动分配一批问题的 36 次阅读。自写的中文题意只在评分后展示。自由提问不估计准确率。下面保留此前公开的跨社区结果。

**每题 20 篇候选，Qwen 只读 10 篇。把十份分数固定下来，检验末端排序到底改好了多少。**

## 金融域学到的动态权重，换一批题还占优吗？

在新数据集 **CQADupStack** 上，冻结 FiQA 训练的两套权重。12 个社区各抽 54 题，在海陆通共享 6,480 个真实 Qwen 评分。动态 nDCG@10 为 **0.39321**，静态为 **0.38965**。平均差 **+0.00356**，分层 95% 区间 **[−0.00077, +0.00809]**。9 个社区提高，去掉任一社区后总体差仍为正。区间跨零，未达到事先约定的稳定性门槛。

![社区内比较，右侧为提高，左侧为下降。合计 34 胜、588 平、26 负。](docs/cqa-transfer.png)

**权重与问题的对应有用吗？** 在每个社区保留原有的 54 份动态权重，让每道题试遍全部 54 份。共 34,992 次轻量重排，没有新增 Qwen 评分。正确配对比随机重配的期望高 0.00446。随机重配又比静态低 0.00090。两个参照回答不同问题。固定语义混合和读后反馈的样本均值也高于动态版，保留原默认策略。

[跨社区报告和复现](docs/cqa.md) · [事先写下的门槛](docs/cqa-protocol.md) · [先提交预测](https://github.com/yang07-29/rank1-adaptive-search/commit/c187c3c) · [逐题结果](reports/24-cqa/paired.csv) · [重配矩阵](reports/24-cqa/assignment.json)

~~~bash
python -S scripts/cqa_audit.py --case mathematica/15734  # 标准库即可复查所有题
python scripts/cqa_trace.py english/66453 119303 169505  # 加 NumPy，逐项解释一次榜首反转
~~~

## 回到 FiQA，一条固定规则能提高多少？

在海陆通用微调后的 Qwen2.5-1.5B 重新打了 **6,480 对**分数。固定 FiQA2018 的 648 道题、候选、评分名单和分类证据，把原检索得分的一半改成同等权重的 BGE 名次分。**nDCG@10 从 0.41185 提高到 0.42235**，首位命中从 273 题增至 277 题。按题配对的差值为 +0.01050，95% 配对区间 [+0.00299, +0.01811]。

[实验设计与复现](docs/fusion.md) · [逐题结果](reports/23-fusion/fresh/per_query.csv) · [64 秒原版搜索演示](docs/rank1-demo.mp4) · [英文现场检索](docs/live-index.md) · [所有实验](docs/results.md)

| 同一批十篇 | 原融合 | 固定规则 | 额外金融监督 · 静态 | 额外金融监督 · 动态 |
|---|---:|---:|---:|---:|
| [FP32 实际重跑](reports/23-fusion/fresh/metrics.json) | 0.41185 | **0.42235** | 0.42273 | 0.42635 |
| [BF16 历史回放](reports/23-fusion/archive/metrics.json) | 0.41036 | **0.42149** | 0.42302 | 0.42591 |

两行都是平均 nDCG@10，使用相同查询，各行内比较。固定规则不增加训练数据。另在 FiQA 训练集构造 49,549 对偏好，用八个检索统计量预测每题的三路权重。动态版比有同样监督的静态版高 0.00361，95% 区间 [+0.00007, +0.00722] 刚好在零以上。历史 BF16 的同项区间包含零。上方跨社区复测沿用相同训练参数，把动态与静态设为主比较。

![同等评分预算下各策略的增益和不确定性](docs/rank-fusion.png)

**收益来自哪里？** 在固定规则下去掉分类分数与名次折扣两项，nDCG@10 为 0.40872。加回十篇实测和十篇学生估计后达到 0.42235。[匹配检索权重的消融](reports/23-fusion/audit.json) · [先确定主比较](docs/fusion-protocol.md) · [检查成对损失](scripts/train_fusion.py)

用 Python 3.10+ 和 NumPy 复查两道走向相反的题。也可在[离线界面](scripts/search_demo.py)点“同预算”，切换 FP32 与 BF16。命令默认读 BF16 存档。

~~~bash
python scripts/explain_fusion.py --qid 10039  # 相关回答第三升至第一
python scripts/explain_fusion.py --qid 1948   # 第一退至第三
~~~

评分数量相同不保证端到端耗时相同。历史结果参与了假设形成，两轮是同一基准上的迭代。以下五张图保留**改权重之前**的实验，解释为什么要先限制评分次数、再学习未读文档的分布。[原实验图册 PDF](docs/rank-results.pdf) · [绘图与数据来源](docs/figures.md)

## 每题十篇，还是一半题各读二十篇？

![在五档评分预算下比较三种分配方法。每题十篇和半数题读满各用 6480 对，前者 nDCG@10 为 0.41036，后者为 0.41153。](docs/rank-budget.png)

两种方法都能把允许读取的 Qwen 评分从 12,960 对减到 6,480 对。**若每个请求最多读十篇，就要逐题分配。** 如果可以统筹一批请求，按 BM25 与 BGE 的分歧选 324 题读满，平均分略高。两者之差的 95% 配对区间跨零，无法确认谁更优。

全量五项融合的 nDCG@10 为 **0.42085**。改成每题十篇后降至 **0.41036**，绝对差 −0.01049。以上比较使用同一批历史分数，评分对数减少一半不能直接换算成两倍加速。[预先写下的方案](docs/partial-protocol.md) · [冻结预测](https://github.com/yang07-29/rank1-adaptive-search/commit/3de6ef4) · [全部 16 组结果](reports/17-partial/metrics.json)

## 没读的十篇怎么排序

1. **先挑选。** 在混合初排的 20 篇内，只看 BM25、BGE 和融合名次，选出十篇交给微调后的 Qwen2.5-1.5B。
2. **再估分。** 用 SciFact 的 6,000 个历史教师分数训练[集合网络](train_ext/distill_partial.py)。每个网络有 3,025 个参数，输出未读文档在 17 个分数档上的概率。
3. **排回同一张榜。** 对已读文档也要考虑尚未打分的对手。在条件独立近似下，计算有多少篇可能排在它前面，取名次折扣的期望，再和检索信号一起排序。[泊松二项递推](scripts/partial_rank.py) · [推导和消融](docs/partial-ranking.md)

![每题读十篇时，前三名全部实际打过分。进入前十的未读文档中有 25 个标注正例，分别落在第 7、8、9、10 名。](docs/rank-unread.png)

**对照固定为同样的十篇评分。** 将未读文档直接接在末尾，430 题在前十命中。允许全部二十篇竞争后，435 题命中。新进入前十的 1,307 个问题与文档对里有 25 个标注正例，被挤出去的有 13 个。按题算净增 5 题，双侧精确 McNemar 检验 p = 0.302。这项事后分析尚不足以证明命中率稳定提升。[逐题换入换出记录](reports/20-unread/per_query.csv) · [核验代码](scripts/audit_unread.py)

## 复查一次成功和一次失败

在仓库根目录运行，Python 3.10+ 标准库即可。每行对应一种排序方法，可以同时看到目标文档、是否获得真实模型分数、首篇相关文档的名次和本题 nDCG@10。

~~~bash
python -S scripts/inspect_case.py --qid 5616 --docid 391291
python -S scripts/inspect_case.py --qid 42 --docid 331981
~~~

| 查询与文档 | Qwen 读过吗 | 只重排已读十篇 | 二十篇共同排序 | 结果 |
|---|---|---:|---:|---|
| 5616 · 391291 | 否 | 11 | **8** | 找回一条原本在前十之外的标注回答 |
| 42 · 331981 | 是 | 9 | **19** | 即使已拿到模型评分，也可能被挤出前十 |

继续看 [3830 和 10039](docs/figures.md#四两次退步的原因相同吗)。两题的相关文档都从首位掉到第三。前者改用均值即可回到第一，后者给二十篇全部打分也只能排第三。

## 全量重排的提升从哪里来

从 [Rank1-1.5B 复测](docs/baselines.md)开始，用 LoRA 微调 Qwen2.5-1.5B。在 SciFact 构造 5,606 对文档偏好，按查询等权拟合成对逻辑损失，再冻结参数迁移到 FiQA2018。五项特征包括 BM25、BGE、RRF 和 Qwen 的名次折扣，以及 true 在两个标签间的条件概率。

![前十命中数从初排 417 题升至学习排序 451 题。同样的五项特征直接等权已有 0.41688，拟合权重提高 0.00397。](docs/rank-gains.png)

| nDCG@10 | 仅按 Qwen 排序 | 初排与 Qwen 名次等权 | 只拟合检索特征 | 五项学习排序 |
|---|---:|---:|---:|---:|
| [SciFact · 300 题，五折折外](reports/06-scifact-rrf-bf16/eval/summary.json) | 0.7038 | 0.7438 | 0.7241 | **0.7521** |
| [FiQA2018 · 648 题，冻结迁移](reports/06-fiqa-rrf-bf16/eval/summary.json) | 0.3668 | 0.3983 | 0.3849 | **0.4209** |

从两路名次等权到学习排序的 +0.02254 同时包含特征和计分规则的变化。固定相同五项后，单独拟合权重的增益为 +0.00397，95% 配对区间为 [+0.00201, +0.00615]。[同特征对照](reports/12-weight-control/fiqa.json)

相对原始混合初排，首位命中率从 33.64% 升至 41.82%。**约一半的 nDCG@10 净增益来自首位命中状态未变的查询。** 例如 6146 号查询的第一篇一直是 160125，后续排名变化却让得分从 0.61315 升到 1。[名次转移与贡献分解](docs/figures.md#一首位命中与前十质量)

## 运行演示

- **看历史案例。** 安装 PySide6 后运行 `python scripts/search_demo.py` 或双击 `demo.cmd`。六个主题可用中文检索，也能按编号查看全部 648 题。搜索 IPO，定位 35191 号文档，对照初排第 14、两路等权第 6、学习排序第 1。[离线操作](docs/reproduction.md#金融问答演示) · [静音中文字幕视频](https://raw.githubusercontent.com/yang07-29/rank1-adaptive-search/main/docs/rank1-demo.mp4)
- **输入新英文问题。** [命令行](scripts/live_search.py)在 57,638 篇文档中做 BM25 和 BGE 检索，按指定预算调用 Qwen。需另备本地模型、语料和索引。[三次实际请求](reports/18-live/trace.jsonl)使用自建 BM25，尚无标注。上文成绩只适用于历史基准。

## 真正运行模型时花了多久？

| 独立测量 | 观察 | 限制 |
|---|---|---|
| [CPU · 12 题，FP32](docs/partial-cpu.md) | 全量 240 对 100.74 秒，按检索特征选 120 对 45.72 秒，初排前十 50.29 秒 | 只计评分。后两者相差的 4.57 秒中，4.43 秒来自同一道题 |
| [A100 · 48 题，BF16](docs/batches.md) | 同样 960 对，按长度组批使中位耗时从 14.12 秒降至 7.05 秒 | 3 题首位变化。未测线上端到端延迟 |

## 大模型训练

基于 [Rank1 蒸馏数据](reports/00-data-audit/summary.json) 的 385,791 条记录，清理重复与标签冲突后保留 338,019 对。按查询分组抽样，每组训练 2,048 对，共用 256 对开发样本。用 Qwen2.5-1.5B Base 分别完成三次 LoRA 训练，每次更新 36,932,608 个参数，训练 128 步。

标签版在开发集的二分类正确数从 168 增至 221。两版推理监督的开发集 loss 分别为 0.9358 和 0.9367。两种监督覆盖的 token 不同，二分类准确率也不能代替最终检索指标。[训练设置与三组曲线](docs/experiments.md#05--三组监督微调) · [模型实测表](docs/results.md#重排)

## 方法和代码

[实验记录](docs/experiments.md) · [结果索引](docs/results.md) · [评测协议](docs/evaluation.md) · [复测与早期对照](docs/baselines.md)

| 环节 | 设计 | 关键实现 |
|---|---|---|
| 数据与基线 | 固定上游提交、模型和数据指纹，核验候选排序与同分规则 | [版本清单](assets.json) · [评测器](scripts/evaluate.py) |
| 混合检索 | BGE 向量归一化、分块全库检索、倒数排名融合，五折选择权重并冻结迁移 | [召回](docs/hybrid.md) · [权重迁移](docs/weighted_rrf.md) |
| 预算分配 | 固定深度、等预算随机期望、首两名分差、岭回归收益预测 | [对照](docs/policy.md) · [无目标标签迁移](docs/learned-router.md) |
| 推理重排 | 上游评分类，两阶段生成计数，按输入指纹与文档顺序校验断点 | [评分](scripts/run_rank1.py) · [兼容后端](scripts/hf_backend.py) |
| 监督微调 | Qwen2.5-1.5B，LoRA 秩 32，比较标签监督、推理监督与高重叠负例 | [数据清理和训练](train_ext/README.md) · [同候选比较](slurm/eval_merged.sbatch) |
| 排序融合 | 对同一候选集保留初排名次，固定参数后比较两种排序 | [回放任务](slurm/blend.sbatch) · [离线演示](scripts/replay_demo.py) |
| 学习排序 | 查询等权的成对逻辑损失，五折预测、冻结迁移与分类特征消融 | [拟合](scripts/pairwise_rank.py) · [离线重训](scripts/replay_transfer.py) |
| 补全与排序 | 掩码蒸馏、分布推断、泊松二项递推 | [逐题回放](scripts/run_partial.py) · [对照评测](scripts/eval_partial.py) |
| 现场搜索 | 分片建库、倒排表、精确余弦检索和按预算打分 | [索引](scripts/live_index.py) · [现场调用](scripts/live_search.py) |

**一次融合失败。** 查询 1363 的已标注相关文档排在 BM25 首位，BGE 的前 100 篇中没有它。融合时两路共同命中的文档累积分数更高，导致该正例跌到第 16 位。可对照查询 239，两路分别排在第 13、11 位的正例融合后升至第 2 位。[逐查询变化](reports/02-scifact-hybrid/rrf-vs-bm25/changes.csv)

## 如何复核

在仓库根目录运行。前四条命令只需 Python 3.10+ 标准库。区间、样本口径及各图的数据文件见[读图说明](docs/figures.md)。

~~~bash
python scripts/check_reports.py
python scripts/audit_first_hits.py --check
python scripts/audit_unread.py --check
python scripts/scoreboard.py
python scripts/verify_partial_cpu.py  # 需要 NumPy
~~~

[重绘五张结果图](scripts/plot_results.py)需要 Matplotlib 与中文字体。运行 `python scripts/plot_results.py --proof artifacts/figures` 可同时导出 PDF、可编辑 SVG 和 TIFF。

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
