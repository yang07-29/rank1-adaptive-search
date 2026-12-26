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

### 200 对同候选小样本

再将范围扩至 SciFact 文件顺序的前 10 条查询，各取 20 篇，在 FP32 兼容后端上保持每对 512 token 上限。共生成 69,173 个 token，3 次达到长度限制，3 次调用补判。原初排与 Rank1 的 nDCG@10 分别为 0.6480 和 0.6466。逐查询 1 胜、7 平、2 负，差值区间 [−0.1107, +0.1093]，样本太小，不能判断模型的整体效果。[重排结果](../reports/01-cpu-matched/eval/summary.json) · [完整分数](../reports/01-cpu-matched/scores.jsonl)

[使用相同分数回放](../reports/03-scifact-pilot/summary.json)，给 10 个查询各 12 篇的固定策略与给 2 个查询 20 篇、其余 8 个查询 10 篇的分差策略都用了 120 对，nDCG@10 都为 0.6480。前者消耗 41,653 个生成 token，后者为 42,287 个。同样的调用对数并未带来相同 token 开销。下列命令在实验根目录执行。

~~~bash
python3 repo/scripts/policy.py --run data/runs/SciFact_default_predictions.json \
    --qrels data/scifact/qrels/test.tsv --scores results/01-cpu-matched/scores.jsonl \
    --low-k 10 --high-k 20 --fraction 0.2 --limit 10 --out-dir results/03-scifact-pilot
~~~

### 在 A100 上使用作者原版 vLLM 评分器

先用 SciFact 的前 10 条查询逐条打分前 100 篇，校验 [1,000 对先导分数](../reports/01-vllm-pilot/telemetry.json)以及输入、权重、硬件和版本信息。全量任务[复用这 1,000 个分数](../reports/01-scifact-rank1/provenance.json)，再计算剩余 29,000 对。120 个分片各有 250 对，每条查询恰好有 100 篇不同文档。最终只计算一次每对的代价。

| 同一批 300 条查询 | nDCG@10 | MRR@10 | Recall@10 |
|---|---:|---:|---:|
| BM25 原始次序 | 0.6870 | 0.6503 | 0.8180 |
| Rank1-1.5B 重排前 100 篇 | 0.7127 | 0.6833 | 0.8314 |

上游模型带来的 nDCG@10 差值为 +0.02562，71 胜、176 平、53 负，95% 配对区间 [−0.00892, +0.05787] 跨零。所有样本保留在分母中，包括前百没有标注正例的 25 条查询。共生成 9,710,688 个 token，平均每对 323.69 个，有 6 对触及上限并补判。包含先导批次的评分批次总耗时为 3,424.2 秒，未计排队、下载和加载。

使用 NVIDIA A100 80GB PCIe、FP16、vLLM 0.7.2、Torch 2.5.1、Transformers 4.48.2 与作者固定的 MTEB 子模块。上游类负责提示构造和评分，候选从固定文件离线加载。这里复测公开 1.5B 权重在单一任务上的表现，不能外推到论文 7B 模型或完整评测套件。

[原始配置](../reports/01-scifact-rank1/config.json) · [指标及配对区间](../reports/01-scifact-rank1/eval/summary.json) · [30,000 个分数](../reports/01-scifact-rank1/scores.jsonl) · [生成统计](../reports/01-scifact-rank1/telemetry.json)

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

### 冻结迁移与一个容易忽略的边界

在读到 FiQA2018 融合结果之前，[提交 3bf8c95](https://github.com/yang07-29/rank1-adaptive-search/commit/3bf8c95) 已保存从 SciFact 选出的权重。FiQA2018 的 57,638 篇文档全部参与 BGE 精确检索。等权 RRF 的 nDCG@10 为 0.3619，低于 BGE 的 0.4035。使用冻结权重后达到 0.3969，相对等权提升 0.03507，95% 区间 [0.02581, 0.04440]。与 BGE 的差值为 −0.00654，区间 [−0.01900, 0.00618]。该区间不足以说明两者等效。

**为什么加权版和 BGE 的 Recall@100 完全相同？** 两路都先取 100，融合常数为 60。BGE 第 100 位的单路贡献为 `1.5 / 160 = 0.009375`，已大于仅在 BM25 第 1 位出现时的 `0.5 / 61 ≈ 0.008197`。所以在这个权重下，任何 BGE 前百文档都排在所有仅由 BM25 召回的文档之前。对 648 条查询逐一核验，前百集合全部一致，其中 643 条的前十有序列表发生了变化。要找回 BGE 前百以外的正例，需要改变权重、候选深度或合并方式。

[冻结预测指纹](../reports/02-fusion-transfer/target/transfer_config.json) · [与等权的比较](../reports/02-fusion-transfer/target/vs-rrf/comparison.json) · [与单路 BGE 的比较](../reports/02-fusion-transfer/target/vs-dense/comparison.json)

### 候选减半的对照

把两路各 100 篇做等权融合，只送前 50 篇给下游。参照组是原发布文件中的 BM25 前 100 篇。这个对照衡量送入重排器前的候选数和已标注相关文档覆盖。两路召回带来的额外成本未计入。

| 数据集 | BM25 前百 Recall | RRF 前五十 Recall | 配对差值及 95% 区间 |
|---|---:|---:|---|
| [SciFact](../reports/02-fusion-transfer/scifact-half-depth/comparison.json) | 0.9127 | 0.9443 | +0.0317 [0.0100, 0.0567] |
| [FiQA2018](../reports/02-fusion-transfer/fiqa-half-depth/comparison.json) | 0.5593 | 0.6358 | +0.0765 [0.0564, 0.0969] |

这组探索性分析是在看过 SciFact 各深度的覆盖后提出的。最终 nDCG@10 仍取决于重排模型。若更换候选来源，需要补算新增文档，不能直接复用 BM25 的整张得分表。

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

## 05 · 三组监督微调

Qwen2.5-1.5B Base 共享输入与输出词向量。为两个推理标签注册可学习的行，在注意力与 MLP 的七类投影应用秩 32 的 LoRA。每组独立从相同基座出发，种子 12345，初始学习率参数 1e−4，余弦衰减，每步 2 × 8 对样本，运行 128 步。按每个累积组的有效目标 token 数归一化损失。三组均使用 20 个 CPU 核心和 FP32 参数，均完成适配器保存与权重合并。

| 训练条件 | 监督 token | 前 16 步平均 loss | 后 16 步平均 loss | 开发集 loss，前 → 后 |
|---|---:|---:|---:|---:|
| [标签监督](../reports/05-standard-label/metrics.json) | 4,096 | 1.0085 | 0.1765 | 3.2677 → 0.1629 |
| [推理监督](../reports/05-standard-reasoning/metrics.json) | 505,041 | 1.3193 | 0.9110 | 1.6431 → 0.9358 |
| [推理监督，高重叠负例](../reports/05-hard-reasoning/metrics.json) | 502,630 | 1.3107 | 0.9056 | 1.6431 → 0.9367 |

标签版在相同 256 个开发样本上的二分类正确数从 168 增至 221。这里的准确率只比较空格开头的 true 和 false 两个词元，开发集类别分布为 104 正、152 负。标签监督与推理监督的损失不可横向比较。两版推理监督使用同一份开发文件，最终开发损失差值不足 0.001。单次运行无法证明高重叠负例更好。

**影响归因的因素**　训练数据对数相同，但目标 token 数和训练耗时不同。对比两个推理版本可更直接地观察训练负例构成的影响。两版都固定正例和负例数量，负例替换也会改变查询分布。评估监督方式还要看同一候选、同一精度和同一生成限制下的排序分数，另行记录生成代价。

## 06 · 从二分类到整套查询的检索效果

使用已经合并的标签版 Qwen2.5-1.5B，对 SciFact 的每条查询取 BM25 前 20 篇。将 true 和 false 两个词元的 logit 归一化为概率，按相关概率降序排列。保留所有 300 条查询，包括前 20 篇完全没有正例的查询。主比较在全部 6,000 个候选对上进行。

| 初排与重排 | nDCG@10 | MRR@10 | Recall@10 |
|---|---:|---:|---:|
| BM25 原始次序 | 0.6870 | 0.6503 | 0.8180 |
| BM25 前 20 篇用标签版重排 | 0.7058 | 0.6768 | 0.8288 |

按 nDCG@10 统计，64 条查询改善，187 条不变，49 条退步。平均差值 +0.01876，95% 配对区间 [−0.00852, +0.04668] 跨零。用 4 条一批进行全量打分，与先前 20 条一批的 200 对小样本相比，最大分数差约 4.41 × 10⁻⁶，10 条查询的文档次序均相同。结果为项目自行训练的分类器表现，不能归为上游 Rank1 生成模型的复现指标。

[模型参数](../reports/06-scifact-label/config.json) · [配对区间](../reports/06-scifact-label/vs-initial/comparison.json) · [逐查询排名变化](../reports/06-scifact-label/vs-initial/changes.csv) · [完整分数](../reports/06-scifact-label/scores.jsonl)

### 文档数相同时扩大哪部分查询

复用上述 6,000 个分数，比较固定取前 12 篇与按相对分差挑 60 条查询取前 20 篇、其余 240 条取前 10 篇。两者各消耗 3,600 个分类位置，nDCG@10 分别为 0.71451 与 0.71363。分差策略相对固定策略的差值为 −0.00088，区间 [−0.01207, +0.01040]，14 胜、267 平、19 负。扩大到 20 篇会引入更靠后的候选，模型可能同时把干扰项提到前排。基于同一份数据观察不同深度的表现属于探索性分析。[回放记录](../reports/03-label-budget/summary.json)

~~~bash
sbatch --wait repo/slurm/label_full.sbatch
python3 repo/scripts/policy.py --run data/runs/SciFact_default_predictions.json \
    --qrels data/scifact/qrels/test.tsv --scores results/06-scifact-label/scores.jsonl \
    --low-k 10 --high-k 20 --fraction 0.2 --out-dir results/03-label-budget
SOURCE=rrf sbatch --wait repo/slurm/label_full.sbatch
~~~

### 将同一个分类器接到更强的初排上

换用混合初排后仍保留前 20 篇，共 6,000 对。其中 3,464 对已在 BM25 实验中计算，校验文本、权重、精度和分批配置后，按查询 ID 与文档 ID 复用。只新增 2,536 对。[复用记录](../reports/06-scifact-rrf-label/provenance.json)中保存了原始分数文件的校验值。批次耗时包含按比例分摊的历史时间。

混合初排的候选 Recall@20 达到 0.8869，高于 BM25 的 0.8569。分类器却把混合初排的 nDCG@10 从 0.7235 降至 0.7094，54 胜、182 平、64 负。差值的 95% 区间 [−0.0418, +0.0134] 跨零。比较两组分类器的最终排序，混合候选仅比 BM25 候选高 0.00360，区间 [−0.01292, +0.02057]。这些结果引出了一个问题，重排时是否应保留初排中已有的证据？

[相对混合初排](../reports/06-scifact-rrf-label/vs-initial/comparison.json) · [相对 BM25 加分类器](../reports/06-scifact-rrf-label/vs-bm25-label/comparison.json) · [变化最大的查询](../reports/06-scifact-rrf-label/vs-initial/changes.csv)

### 在相同的 200 个候选对上比较监督方式

在 A100 上固定 SciFact 文件顺序的前 10 条查询，每条 20 篇。标签模型使用 BF16，按 true 和 false 两个词元打分。另两个微调模型都用 FP16、512 token 上限。以下结果用于检查生成行为及其代价。小样本、单次训练和不同的推理配置都限制了可以作出的推断。

| 模型 | nDCG@10 | 计入的 token 或分类位置 | 截断 / 补判 |
|---|---:|---:|---:|
| [Rank1-1.5B，兼容后端，8,192 上限](../reports/01-native-rank1/telemetry.json) | 0.6849 | 69,080 | 0 / 0 |
| [标签监督](../reports/06-native-standard-label/telemetry.json) | 0.6868 | 200 | 0 / 0 |
| [推理监督](../reports/06-native-standard-reasoning-t512/telemetry.json) | 0.4316 | 65,823 | 0 / 0 |
| [推理监督，高重叠负例](../reports/06-native-hard-reasoning-t512/telemetry.json) | 0.3747 | 66,293 | 3 / 3 |

**改动是否稳定**　在相同的 200 对上换用 CPU 和 FP32，两个推理版本都保留 512 个 token 上限。标准版 nDCG@10 为 0.4246，高重叠版为 0.4964。相对标准版，[CPU 的差值](../reports/06-cpu-hard-reasoning-t512/vs-standard/comparison.json)是 +0.0718，区间 [−0.2185, +0.3569]。[GPU 的差值](../reports/06-native-hard-reasoning-t512/vs-standard/comparison.json)是 −0.0568，区间 [−0.3145, +0.1679]。两次观察的方向相反，区间都很宽，尚无证据把高重叠采样作为默认策略。这里的硬件与数值精度同时变化，无法单独归因。

**运行记录**　CPU 标准推理版的首次运行在完成 140 对后达到作业时限。重新提交时逐一校验已有 7 个完整分片，补齐余下 60 对。最终的 [200 个分数](../reports/06-cpu-standard-reasoning-t512/scores.jsonl)经过 ID、顺序和完整性检查。标签版的一次前向计算也要处理全部输入 token，不能用生成位置数的比值估算部署加速倍数。

## 07 · 用原模型分数回放预算分配

用同一份完整的 Rank1 分数回放不同候选深度。固定 36 篇与三种分配策略均用 10,800 对。分差路由挑选最小相对分差的 60 条查询取 100 篇，剩余 240 条只取 20 篇。随机对照对同配额的均匀随机分配取解析期望。学习路由使用初排的六个分数特征，以从 20 扩到 100 篇后 nDCG@10 的增量为目标，拟合岭回归。每折用 240 条查询训练，只对留出的 60 条预测，其中 12 条获得扩展。

![Rank1 在 SciFact 上的固定深度曲线与折外学习路由](budget.svg)

蓝线为每个查询从前 10 篇到前 100 篇逐篇增加候选的 91 次离线回放，橙色方块为学习路由。所有点都使用同一份分数，按原始候选次序截取后重排。曲线属于探索性分析，不能把在同一测试集上选择的最高点当作独立评测成绩。

学习路由的 nDCG@10 为 0.72660，固定 36 篇为 0.72168。差值 +0.00492，95% 区间 [−0.00526, +0.01482]。学习路由相对分差和随机期望的差值分别为 +0.00247 和 +0.00263，区间也都跨零。配对区间以已有的折外分配为条件，没有在每次重采样时重新拟合。这里仅使用 SciFact 的模型分数。生成的 FiQA2018 分配表还没有对应的 Rank1 分数。

**更值得追问的对照**　每条只重排 20 篇，候选 Recall 从 0.9127 降至 0.8569，但 nDCG@10 从 0.71265 变为 0.72679。相对前百重排，45 条查询改善、242 条不变、13 条退步。差值的区间 [−0.00077, +0.02884] 包含零，不能据此断言缩小候选一定更好。6,000 对对应 1,975,632 个生成 token，比全部 30,000 对少 79.66%。这些是同一次打分中被选中的输出 token，没计输入计算、建索引成本或单独部署的运行时间。完整回放实验已经支付全量推理成本。

[完整对照](../reports/07-scifact-replay/controls/summary.json) · [五折分配](../reports/07-scifact-replay/fit/oof_predictions.csv) · [等预算固定深度](../reports/07-scifact-replay/vs-fixed@36/comparison.json) · [分差](../reports/07-scifact-replay/vs-adaptive/comparison.json) · [随机期望](../reports/07-scifact-replay/vs-random_expected/comparison.json) · [固定 20 对比 100](../reports/09-contrasts/shallow-vs-full/comparison.json) · [学习路由对比 100](../reports/09-contrasts/learned-vs-full/comparison.json)

## 08 · 保留初排名次

**假设**　如果分类器对靠后的某些干扰项过度自信，完全覆盖初排会抹掉一个仍然有用的信号。将两路名次融合，可以让某一路的异常分数影响变小。代价是另一路的正确改判也会被削弱。

**做法**　[先固定规则](https://github.com/yang07-29/rank1-adaptive-search/commit/5bcb49c)，再回放相同的候选和分数。对同一查询的前 K 篇文档分别计算两套从 1 开始的名次。新分数为 `1/(60 + 初排名次) + 1/(60 + 模型名次)`。两路内部得分相同时按文档 ID 字符串逆序排列，融合分数相同时保留初排次序。第一道融合发生在 BM25 与 BGE 的候选并集上，第二道融合限定在同一批模型已打分的文档上。后者不能找回掉出前 K 的正例。

| 候选来源 | 初排 | 纯标签模型 | 保留初排 | 相对纯模型的 95% 区间 |
|---|---:|---:|---:|---:|
| [BM25 前 20 篇](../reports/08-blend-bm25-label/vs-model/comparison.json) | 0.6870 | 0.7058 | 0.7230 | [−0.0033, +0.0384] |
| [混合初排前 20 篇](../reports/08-blend-rrf-label/vs-model/comparison.json) | 0.7235 | 0.7094 | 0.7472 | [+0.0179, +0.0583] |

以上为全部 300 条 SciFact 查询的 nDCG@10。混合初排加名次融合的 MRR@10 为 0.7171，Recall@10 为 0.8646。[相对混合初排](../reports/08-blend-rrf-label/vs-initial/comparison.json)，56 条改善，220 条持平，24 条退步。[相对 BM25 的总差值](../reports/08-blend-rrf-label/vs-bm25/comparison.json)为 +0.0602，区间 [+0.0391, +0.0827]，同时包含初排与重排改动。虽未扫描参数，但规则由同一套查询的误差分析启发。区间仅描述固定规则在这批查询上的重采样波动，不包含选方案的影响。

| 查询 | 正例 ID | 初排 → 纯模型 → 融合 | 可以验证的现象 |
|---|---|---|---|
| 1292 | 56893404 | 1 → 13 → 5 | 融合把掉出前十的正例带回前十，仍未恢复首位 |
| 1362 | 8290953 | 15 → 1 → 8 | 模型本来已经找准，保留初排名次损失了部分收益 |

运行 `python scripts/replay_demo.py --qid 1292` 或传入 1362，逐篇查看初排名次、模型名次、融合名次与条件概率。演示用的标注文件只归档二元正例总数和前 20 篇内的正例位置。计算 nDCG 和 Recall 时保留候选外正例对分母的影响。

**把同一规则用于作者模型**　对 BM25 的前 100 篇和 Rank1 的重排名次做同样的等权融合，nDCG@10 从 0.71265 升至 0.72923。[相对原模型的差值](../reports/08-blend-bm25-rank1/vs-model/comparison.json)为 +0.01658，区间 [−0.00711, +0.04117]。方向与标签版相同，但证据较弱。

## 09 · 如何解释两条完整检索路径的差异

公开 BM25 → Rank1 前百重排得到 0.71265。混合检索 → 标签版前 20 篇 → 保留初排名次得到 0.74724。[按相同查询配对](../reports/09-contrasts/hybrid-label-vs-rank1/comparison.json)，差值为 +0.03459，区间 [+0.00270, +0.06843]。两条路径的候选来源、深度、模型、监督方式和最终排序规则都变了。该结果只能比较整条路径。要单独判断最后一步的价值，应看第 08 节复用同一分数文件的对照。

## 10 · 复核跨领域迁移

上一轮的名次融合是在分析 SciFact 失误后提出的。为了解它能否迁移，本轮在查看金融重排指标之前[固定比较规则](https://github.com/yang07-29/rank1-adaptive-search/commit/2baad18)。沿用相同的 Qwen2.5-1.5B 标签版权重，在同一张 A100 上按 BF16、批量 16 分别打分 6,000 和 12,960 对。加载合并模型时，分词器发出正则表达式告警。为排除输入差异，将原始 Qwen 分词器加两个训练标签后逐条与合并版比较，[18,960 个实际输入的 token 序列完全相同](../reports/10-prompt-audit/summary.json)，两个候选答案 ID 也一致。

同一组 300 条科学检索查询，名次融合由 CPU FP32 的 0.74724 变为 GPU BF16 的 0.74385。[差值区间](../reports/10-scifact-transfer/bf16-vs-fp32/comparison.json)为 [−0.00838, +0.00165]。硬件、精度和批量均有变化，下面以同一运行配置的结果为准。

在 648 条金融查询上，固定的等权名次融合将混合初排从 0.36187 提到 0.39831。[配对差值](../reports/10-fiqa-transfer/vs-rrf/comparison.json)为 +0.03645，区间 [+0.02473, +0.04782]。但和[单路 BGE](../reports/10-fiqa-transfer/vs-dense/comparison.json)的 0.40347 相比，等权融合低 0.00516，区间跨零。对于检索器本来就能排好的查询，保留更多原始信号可能更有价值。

## 11 · 冻结成对排序器

训练集的每条查询提供同一候选集内的正负文档差分。SciFact 有 269 条查询提供 5,606 对，其余 31 条无法构造偏好，评测时仍然保留。每条有效查询对训练目标贡献的总权重相同。使用五折预测检查源域表现。最终从全部源域拟合、写出模型并重新加载，先完成金融查询预测和清单，再打开目标标注。[训练目标与消融](transfer-protocol.md) · [全部模型系数](../reports/11-pairwise/model.json) · [输入与输出指纹](../reports/11-pairwise/manifest.json)

| 比较 | 完整模型 nDCG@10 | 对照 | 平均差 | 95% 配对区间 |
|---|---:|---:|---:|---:|
| [SciFact 折外，等权融合](../reports/10-scifact-transfer/learned-vs-blend/comparison.json) | 0.75209 | 0.74385 | +0.00825 | [−0.00517, +0.02175] |
| [FiQA2018，等权融合](../reports/10-fiqa-transfer/learned-vs-blend/comparison.json) | 0.42085 | 0.39831 | +0.02254 | [+0.01352, +0.03147] |
| [FiQA2018，单路 BGE](../reports/10-fiqa-transfer/learned-vs-dense/comparison.json) | 0.42085 | 0.40347 | +0.01738 | [+0.00281, +0.03244] |
| [FiQA2018，去掉两项分类器特征后重新拟合](../reports/10-fiqa-transfer/learned-vs-retrieval/comparison.json) | 0.42085 | 0.38485 | +0.03600 | [+0.02539, +0.04699] |

![FiQA2018 两条查询中 20 篇文档的名次变化](transfer.svg)

两幅图各跟踪同一条查询下的 20 篇文档。彩色线表示已标注的相关文档，其他候选以灰线显示。这里的名次为三种方法各自的结果。

在金融问答中，学习全部特征相对等权融合有 167 胜、381 平、100 负。MRR@10 从 0.47248 升到 0.50428，Recall@10 从 0.47680 升到 0.49183。两种方法的候选 Recall@20 均为 0.52730。648 条查询中有 176 条的候选不含任何已标注正例，排序器对它们无能为力。新方法只处理原有特征，不增加分类器调用次数。图中的 95% 区间按查询抽样，未校正多重比较。金融初排结果在上一轮已经见过，尚不能推断对其他领域普遍有效。

### 两条可现场复查的金融问答

- **查询 6800** 的唯一正例 35191 在 BGE 排第 1，BM25 的前百中没有它，混合初排只排第 14。标签模型也把它放在第 1。等权投票得到第 6，学习排序把它提回第 1。这个例子说明，单独保留每一路的名次可以找回被混合初排压低的信息。
- **查询 4968** 的唯一正例 387022 原本被等权融合排到第 1，新模型却把它放到了第 3。BGE 排在第 1 的未标注文档 118232 占据了新首位。提高单路强信号的影响也有代价。

运行 `python scripts/replay_transfer.py --qid 6800` 或换用 4968，即可查看每篇文档的五个名次。运行 `python scripts/replay_transfer.py --refit` 可复核 4,740 条排序记录以及 12 组源域拟合系数。
