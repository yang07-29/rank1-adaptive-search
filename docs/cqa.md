# 金融域学到的权重，离开金融问答还能用吗

**均值有改善，稳定性证据不足。** 冻结 FiQA 上训练的静态与动态融合器，在 CQADupStack 的 12 个社区各取 54 道重复提问。海陆通 CPU FP32 上每题共用同样十个真实评分。平均 nDCG@10 为 0.38965 和 0.39321。差值 +0.00356 的分层 95% 区间为 [−0.00077, +0.00809]。9 个社区平均提高，移除任意一个社区后总体均值仍为正，区间下界没有越过零。三项条件须同时成立，因此没有通过[预定判据](cqa-protocol.md)。也没有检验两种方法是否等效。

![12 个社区和整体 nDCG@10 的配对差值，9 个提高、3 个下降，合计 34 胜、588 平、26 负。](cqa-transfer.png)

横轴为动态减静态的绝对差。数字各自独立四舍五入。只有最后一行展示置信区间，单个社区的点仅作描述。每一行最右侧是逐查询胜、平、负。

## 怎么复查

在仓库根目录运行。使用 Python 3.10+。第一条命令只需标准库，按原始名次和二值标注独立重算全部 648 题，核对预算、分组和重配矩阵汇总。其余复查需要 NumPy，原环境为 2.3.5，绘图另需 Matplotlib。无需下载任何模型或原文。

~~~bash
python -S scripts/cqa_audit.py --case mathematica/15734
python scripts/cqa_predict.py verify
python scripts/cqa_evaluate.py verify
python scripts/cqa_routing.py verify
python scripts/cqa_trace.py mathematica/15734 47935 27785
python scripts/cqa_trace.py english/66453 119303 169505
python scripts/plot_cqa.py --out artifacts/cqa.png --archive artifacts/cqa
~~~

- [实验方案 7f99465](https://github.com/yang07-29/rank1-adaptive-search/commit/7f99465)先明确抽样、主对照和判据。[重配诊断 57e36aa](https://github.com/yang07-29/rank1-adaptive-search/commit/57e36aa)在检索后、评测前另行提出。
- [预测提交 c187c3c](https://github.com/yang07-29/rank1-adaptive-search/commit/c187c3c908d6696792233ad13a86446a3f3645fd)包含每道题的十二套完整排序。核实远端提交后才把测试标注移入计算端并评测。对照[输入与预测指纹](../reports/24-cqa/frozen.json)，预测文件 SHA-256 为 `24d2c6aeda10f8ec0cfd5fcdfee8024f0c5acca4e96796680aecc30377114e78`。
- [逐题 CSV](../reports/24-cqa/paired.csv)包含正例数、候选内正例数、首篇名次、差值及 BGE 系数。空名次表示候选内没有标注正例。[标注](../reports/24-cqa/judgments.json)保存入选题的全部正例编号，包括候选之外的正例。[完整均值和切片](../reports/24-cqa/metrics.json)可独立核对。

## 为什么把静态放在主对照里

两者都用过相同的金融训练监督。静态学习全局偏移，动态根据检索分歧、两路重叠、首篇折扣、分数间隔和分散程度等八个统计量，给每道题分配 BM25、BGE、RRF 三项系数。三项总量不变。二十篇候选、准入名单、Qwen 评分、学生分布与两个分类系数相同。[融合实现](../scripts/fusion.py) · [学生的名次期望](partial-ranking.md) · [训练集与开发集构造](fusion.md)

| 方法 | nDCG@10 | MRR@10 | Recall@10 | 首位命中 |
|---|---:|---:|---:|---:|
| 纯检索准入顺序 | 0.37750 | 0.35711 | 0.49391 | 176 |
| 静态权重 | 0.38965 | 0.37243 | 0.50131 | 187 |
| 动态权重 | 0.39321 | 0.37654 | 0.50339 | 190 |
| 固定语义混合 | 0.39434 | 0.37838 | 0.50142 | 192 |
| 利用十篇读后反馈 | 0.39730 | 0.38256 | 0.50242 | 196 |

纯检索仅使用候选生成阶段的信息。其余四种共用十份评分。反馈版和固定语义混合的样本均值都高于动态方案，它们是解释性对照。没有按此次最高分重选主对照或默认策略。无分类证据时，动态权重本身得到 0.37787。加回分类名次期望和分数后为 0.39321。

## 总均值掩盖了什么

- 全部 648 题中，只有 44 题的二十篇完整排名相同，129 题的前十顺序相同，588 题的 nDCG@10 打平。互换未标注的文档可能完全不改变指标。只保留不平的 60 题会把均值放大到 +0.03845。
- 有 257 题在候选里没有标注正例。352 题在 Qwen 已读名单里有正例，另有 39 题只在未读区有正例。已标注正例覆盖率为 391/648，按每题正例比例平均的候选 Recall 为 0.54816。若在原候选中按标注做理想排列，平均 nDCG@10 上界为 0.56185。
- 两种方法前十都命中 355 题，都未命中 287 题，仅动态命中 4 题，仅静态命中 2 题。30 题换了榜首，其中新增 6 次首位命中，失去 3 次。换榜首与命中变化是不同的计数。
- **上升样本** `mathematica/15734`。唯一正例 47935 的 BM25 和 BGE 名次是 1 和 38，竞争者 27785 为 23 和 1。正例减竞争者的分差从 −2.222633 变为 +1.035144。正例由第 9 升至首位，本题 +0.698970。
- **下降样本** `english/66453`。正例 119303 从首位退到第二，竞争者 169505 被送到首位。分差由 +0.027294 变为 −0.477360。BM25、BGE、RRF 对分差的改变量约为 −0.03616、−0.21116、−0.25734。两篇都获得真实评分，两个分类特征的贡献没有变化。[逐项回放](../scripts/cqa_trace.py)还能检查八项标准化输入。

## 两种随机化分别说明什么

**抽题。** 先在同一道题上算差，每个社区内有放回地抽 54 个差，再把十二个均值等权平均。重复 10,000 次，种子 42，取 2.5% 与 97.5% 分位数。固定社区的结果见页首。若改抽社区均值，区间为 [−0.00059, +0.00795]。逐个删除一个社区，结果介于 +0.00205 与 +0.00482。每个社区 54 题，不能据此概括全部行业或全量测试集。

**换权重。** 在同一社区内，固定题、学生和教师分数，额外算完 54 × 54 种“题与权重向量”配对。正确分配是矩阵对角线。均匀随机重配允许拿回自己的权重，每行拿到每一列的概率相等，期望恰好是全矩阵的平均。12 个矩阵合计 34,992 格，无新增教师前向。

| 对照 | nDCG@10 或绝对差 |
|---|---:|
| 正确分配 | 0.393207 |
| 随机重配的精确期望 | 0.388749 |
| 正确分配减随机重配 | +0.004457 |
| 随机重配减静态 | −0.000897 |
| 两项之和，即动态减静态 | +0.003560 |

原配对在 8 个社区高于随机重配期望。各社区独立随机排列 10,000 轮，种子 314159，中央 95% 参考范围为 [0.38581, 0.39170]，12 轮达到或超过实际动态结果。此分布描述已观测权重的重新分配。**它不能替代主比较的置信区间**。将每个论坛的系数先平均、再统一排序得 0.39005，改变了使用目标域统计量的条件，也与对排序结果取期望不同。[方案](cqa-routing-plan.md) · [分解结果](../reports/24-cqa/routing.json) · [矩阵](../reports/24-cqa/assignment.json)

## 从原始输入重新跑

[十二个固定版本和文件摘要](../assets/cqadupstack.json)来自 MTEB 的 [CQADupStack](https://huggingface.co/datasets/mteb/cqadupstack-android) 系列。原文与模型按各自来源和许可另取。项目此前没有在这套数据上选参或训练。对照历史查询和实际微调训练、开发问题，规范化精确去重未跳过入选候选。未做语义去重，不能排除基础模型预训练曾见网上内容。

按[复现指南](reproduction.md)准备 FiQA 与 SciFact 的查询、`results/04-data/standard/label_{train,dev}.jsonl`、`models/bge-small-en-v1.5`、`results/05-standard-label/merged`、`upstream/rank1` 和 `env/native`。在仓库父目录、空的 `results/24-cqa` 下执行下列 Slurm 流程。下载在可联网机器完成，计算节点使用本地文件。集群分区名和资源额度可按部署修改。

~~~bash
set -eu
mkdir -p logs
py=env/native/bin/python
$py repo/scripts/cqa_setup.py texts
$py repo/scripts/cqa_setup.py select
sbatch --wait repo/slurm/cqa_retrieve.sbatch
sbatch --wait repo/slurm/cqa_forward.sbatch
sbatch --wait repo/slurm/cqa_report.sbatch predict
sig=$($py -c 'import json; print(json.load(open("results/24-cqa/frozen.json"))["predictions_sha256"])')
echo "$sig"
# Archive predictions and this digest before the next stage.
$py repo/scripts/cqa_setup.py labels
sbatch --wait repo/slurm/cqa_report.sbatch evaluate "$sig"
sbatch --wait repo/slurm/cqa_routing.sbatch
~~~

每社区单独建库，共 457,199 条帖子。从 13,145 道查询中按固定规则抽 648 题。检索排除查询自身。BM25 与 BGE 各取 100，RRF 常数为 60，保留二十篇。六个 CPU 分片各打 1,080 对，共 3,240 批、1,587,838 个有效输入词元、1,594,318 个补齐后位置，未预热、未截断。十次评分指十个查询文档对，不等于十个批次。[评分实现](../train_ext/cqa_forward.py) · [六份记录](../reports/24-cqa/telemetry)

重跑时每次封存自己的预测指纹。平台和浮点差异可能改变序列化字节，跨环境另查逐题名单和顺序。标准库审计工具有意固定到此次已公开的预测摘要。评分预算不含检索、训练、分析和模型加载，不能据此推导等时、同成本或线上收益。任务从金融问答换成了重复问题检索，检索实现和语料分布也有变化，不把两套数据的绝对分数直接相减当作领域效应。
