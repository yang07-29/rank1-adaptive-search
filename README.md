# Rank1 Adaptive Search

给一个问题二十篇候选，只让 Qwen 读其中十篇。正例没排到第一，是检索漏了、读者看错了，还是融合规则限制了名次？

[观看 3 分 04 秒搜索演示](docs/rank1-search-v8.mp4) · [中文字幕](docs/rank1-search-v8.srt) · [实验结果与消融](docs/holdout.md) · [复现指南](docs/fields-reproduce.md) · [逐项指标 CSV](reports/scorecard.csv)

![在相同候选上，读六篇和十篇时由覆盖、准入、未读、融合、读者造成的分数缺口](docs/figures/reader-headroom.png)

在 CQADupStack 的 12 个社区、457,199 篇帖子上，先拿 648 个历史问题做开发，再对 12,497 道留出题评估。读十篇的完整系统 nDCG@10 为 **0.42857**。即使能预知答案，在现有候选和融合规则下也只能到 **0.53462**。最大的限制来自前二十篇的覆盖。上界使用测试标注作事后分析，不能拿它给新请求分配预算。[逐题推导和独立枚举](docs/fusion-ceiling.md)

## 先操作，再核对结果

~~~bash
git clone https://github.com/yang07-29/rank1-adaptive-search.git
cd rank1-adaptive-search
python -S -m fieldlab.desktop --examples
~~~

需要带 Tk 的 Python。回放直接读仓库里的英文任务分数与名次，不下载模型。中文题意供阅读，不参与计算。自由输入需要单独准备本地语料、索引和权重，见[实机运行](docs/laptop.md)。

- **对照读者**　切换八组 LoRA，在完全相同的输入上比较原模型和适配后的分差。[256 种组合](docs/adapter-probe.md) · [前向形状与数值](docs/adapter-shape.md)
- **交换阅读预算**　在“实验复盘”切到 `gaming/57601`，把十篇改回六篇。另一题会从四篇改为八篇。先看预测，再揭示标注。控制器预计两题变差，实测合计却上升 0.23814。[复查全部 62,485 个条件](docs/budget-exchange.md)
- **替换一篇分数**　`gaming/101810` 的前两篇分数都没动，第三篇改变了它们的相对位置。[38 秒演示](docs/rank1-third-document.mp4) · [为什么会发生](docs/rank-stability.md)
- **追一个训练步**　用 `python -S -m fieldlab.step_view` 打开 2,160 步记录。对比梯度、AdamW 提议与 FP32 写回。[51 秒演示](docs/rank1-write-v8.mp4) · [独立回放和再训练](docs/write-steps.md)

## 什么改进了，什么没有

下表的论坛指标按社区等权。差值始终为新方法减表中参照。每行限定自己的输入和预算。标题系统是预定主比较，其他实验保留各自的预设与补充分析身份。

| 只回答这一行的问题 | 观测结果 | 判断 |
|---|---|---|
| 最初的标题系统能否替代原有方案 | 0.41451 → 0.31162 | 主比较失败，12 个社区都下降 |
| 全文检索，学习融合能否超过等权 RRF | 0.37324 → **0.41190** | 另用了开发标注，711 题找回正例，322 题失去命中 |
| 同一标题池，Qwen 分组损失能否超过逐点 BCE | 三种子平均 **+0.00358**，95% 区间 [+0.00240, +0.00481] | 每种子对齐 27,309 对输入和 210 步 |
| 完整系统与旧固定混合各让 Qwen 读十篇 | 0.41451 → **0.42857** | 另有每题十次前级交叉编码，未控制总时延 |
| 共 74,982 次阅读，五档整批分配能否超过固定六篇 | +0.00068，区间 [−0.00041, +0.00175] | 换成重抽后重新分配，区间仍跨零 |

[从 Qwen 最后一个位置推到多正例损失](docs/one-forward.md) · [负例筛查和适配器减半](docs/holdout.md) · [五档分配的精确加速](docs/batch-resampling.md) · [A100 分批实测](docs/packing-observed.md)

## 学过的权重能不能换一个领域继续用

固定 FiQA 上训练的两组权重，在每个查询上共用相同的候选和十份 Qwen 分数。只改 BM25、向量检索与 RRF 的混合系数。与上表中的五档阅读深度分配分开比较。

![相同打分预算下，FiQA、论坛和论文引用任务中的动态减静态差值与区间](docs/figures/dynamic-static.png)

在论坛留出题上，动态从 0.40808 提至 0.41036，12 个社区方向一致，但仍低于旧固定混合的 0.41451。转到 **SCIDOCS 的 1,000 道论文引用题**，从 0.19899 到 0.20035，差值区间 [−0.00016, +0.00286]。暂不支持稳定跨域优势。[拖动权重查看首位变化](docs/weight-path.md) · [迁移方案](docs/scholar-protocol.md)

## 模型能否分清两条相反的要求

在 NevIR 里，一组问题针对相同的两篇文章，需要两次都选对。每次推理只看一问一文。普通成对目标继续训练后，1,383 组的严格准确率从 35.94% 到 54.09%，这是对初始模型的辅助比较。

更难的问题是能否同时保住旧检索任务。梯度投影和实际位移投影的比较没有通过预定条件。再训练三个种子，核对 FP32 写回后的 360 步全部满足采样梯度的一阶约束，但两项任务都没有得到可靠的额外改善。[看答错的题去了哪里](docs/paired-review.md) · [训练方案](docs/contrast-protocol.md) · [写回误差来源](docs/update-rounding.md)

## 不用 GPU，独立复核

~~~bash
python -S -m fieldlab.scorecard
python -S -m fieldlab.pair_review --case 1
python -S -m fieldlab.verify --git
python -m pip install -r requirements-audit.txt
python -m fieldlab.verify --deep --git
~~~

快速路径检查 25 项，深度路径扩展到 46 项，包含从公开中间结果重拟合、重采样与独立枚举。`--git` 需要完整历史。[先登记 11 份预测清单](https://github.com/yang07-29/rank1-adaptive-search/commit/7c9abef)，[再加入评测结果](https://github.com/yang07-29/rank1-adaptive-search/commit/aeec539)。历史可以复核提交次序，无法排除预训练重叠。[更正过的核对条件](docs/budget-exchange.md)也一并保留。

[早期 SciFact、FiQA 和 648 题实验](EARLIER.md) · [上游 Rank1](https://github.com/orionw/rank1) · [原论文](https://arxiv.org/abs/2502.18418) · [初始模型训练](train_ext/README.md)

本仓库在上游基础上实现混合检索、分组训练、预算分配与评测。模型、语料、索引及训练样本不随代码发布，各项资料沿用其来源许可。
