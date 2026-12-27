# 用一句新英文问题检索 FiQA 全库

**十篇预算的新版默认值。** CLI 使用 `--fusion anchor`，只改最终三项检索权重，显示的 original 列是原融合器的名次。用 `--fusion original` 可复查下文的旧版三条记录。另支持 `feedback`、`dense`、`static` 和 `context`，后两种需要金融训练参数。十篇以外仅支持 original。Python 函数 search 默认沿用 original 以兼容旧调用。[比较六种策略](fusion.md)

给没有查询编号的问题找候选，例如「跟踪同一指数的两只基金，回报为什么会不同？」[现场检索脚本](../scripts/live_index.py)接受英文原文，在 57,638 篇 FiQA 文档里做两路检索，返回同一批 20 篇的名次和原始分数。检索阶段只需要语料、BGE 模型和本地索引，不读取相关性标注、历史查询得分或 Qwen 分数。

建好索引后，用[交互搜索](../scripts/live_search.py)让 Qwen 实际读其中 10 篇，再给全部 20 篇重新排序。下文列出三条新问题的[逐篇记录](../reports/18-live/trace.jsonl)。没有语料和模型也能在本地[复核排序](#不建全库也能检查什么)。

**实验边界**　历史评测的 BM25 排名来自上游预先计算的查询文件，无法直接处理任意新问题。现场版用自己的英文分词和 BM25 实现。词频、同分次序和候选池都可能变化。已有的 FiQA nDCG@10、配对区间和历史分数蒸馏结果只对应原实验。对新问题跑出一组候选只能证明流程能运行，不能把历史指标当成这条新检索路径的效果。

## 一次建库

按[复现指南](reproduction.md)准备 `env/native`、`data/fiqa/corpus.jsonl` 和 `models/bge-small-en-v1.5`。下列命令从 `repo` 的父目录执行，需要 Python 3.10+、NumPy、CPU 版或可使用 CPU 的 PyTorch、Transformers 和本地权重。建库脚本核对[历史 BGE 配置](../reports/02-fiqa-hybrid/config.json)中的语料与模型哈希，未读取其中所列的历史查询文件。

在 Slurm 上使用四个 CPU 分片。以下提交方式与[作业脚本](../slurm/live_index.sbatch)配套。数组下标从 0 开始且连续，合并任务等待全部分片成功。默认分区为 `normal`，每个编码任务申请 16 个 CPU 核。合并完成后再运行查询。

~~~bash
mkdir -p logs
job=$(sbatch --parsable --array=0-3 repo/slurm/live_index.sbatch)
sbatch --wait --dependency="afterok:${job%%;*}" --kill-on-invalid-dep=yes \
    --cpus-per-task=4 repo/slurm/live_index.sbatch
~~~

单机可以只用一个分片。下面这组命令与上面的 Slurm 方案二选一。

~~~bash
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
env/native/bin/python repo/scripts/live_index.py --root . --parts 1 --shard 0
env/native/bin/python repo/scripts/live_index.py --root . --parts 1 --merge
~~~

每个分片处理原语料按行号等间隔抽出的文档，例如第 0 片处理第 0、4、8 行。合并时按原始行号回填，逐片检查语料顺序、配置摘要、向量维度、类型和长度。若个别分片作业中断，可使用原分片总数重跑缺失的 `--shard`，再执行 `--merge`。不同分片总数不能混用。

`results/18-live-index/` 位于实验目录，只在本机或集群保存。仓库不分发语料、索引或模型权重。

| 文件 | 用途 |
|---|---|
| `ids.json` | 第 i 行文档对应的字符串 ID |
| `dense.npy` | 57,638 × 384 的 FP32 单位向量 |
| `bm25.npz` | 英文词表、文档长度、倒排表偏移和文档词频 |
| `manifest.json` | 检索参数、文档数、输入与输出文件摘要 |
| `parts/` | 分片中间结果，合并后查询不再读取 |

## 跑一次检索

~~~bash
env/native/bin/python repo/scripts/live_index.py --root . \
    --query "Why can two index funds tracking the same benchmark deliver different returns?"
~~~

只输出文档编号、名次和原始分数。需要在程序里连续提问时，可以复用同一个索引对象。下面的代码仍从 `repo` 的父目录执行。

~~~python
from pathlib import Path
import sys
sys.path.insert(0, "repo/scripts")
from live_index import LiveIndex
from partial_rank import inputs

index = LiveIndex(Path("."))
positions, evidence = index.retrieve("Does paying off my car loan early change my mortgage application?")
assert list(positions) == list(evidence)
features = inputs(positions, evidence)
assert features.shape == (20, 9)
for docid in list(positions)[:3]:
    print(docid, positions[docid], evidence[docid])
~~~

返回的两份字典按融合名次排列。`positions[docid]` 给出 BM25 和 BGE 两个名次，从 1 开始。`evidence[docid]` 依次给出 BM25 原始分数和 BGE 余弦相似度。某路没进前百，该路名次记 0，分数记 `None`。真实的余弦 0 分保留为数字。只在一条路径有结果时，另一条也可独立产生候选。

## 仅验证召回

四个 CPU 分片合并后，向量矩阵形状为 `(57638, 384)`，词表有 77,956 项，倒排表有 4,816,502 条文档词频记录。上面两条英文问题各自从原始文本生成了 20 行、每行 9 个有限值的检索特征。下面列出本次 RRF 首位，便于检查新建的本地索引。分数保留五位小数。

| 示例问题 | 首位文档 ID | BM25 名次 / 原始分 | BGE 名次 / 余弦 |
|---|---:|---:|---:|
| 跟踪同一指数的两只基金回报不同 | 206744 | 3 / 28.26184 | 1 / 0.82271 |
| 提前还清车贷对房贷申请的影响 | 243065 | 3 / 24.43258 | 1 / 0.80830 |

同一进程重查第一题，两份字典都与首次返回一致。额外输入词表外字符串 `zzxfqaunmatchedterm` 时，20 篇候选的 BM25 名次均为 0，分数均为空，由 BGE 单独召回。这个边界测试也说明无意义输入仍可能返回向量近邻。检索结果需要另行判断相关性。

## 交互搜索与批处理

下面的命令都从 `repo` 的父目录运行。除索引外，正预算还需要[复现指南](reproduction.md)中的 `upstream/rank1` 和 `results/05-standard-label/merged`。脚本会按[训练后归档配置](../reports/06-fiqa-rrf-bf16/config.json)核对合并权重与分词器文件摘要。另行训练的模型若摘要不同，不能直接作为同一份权重运行。排序器权重和学生网络参数随仓库提供。

~~~bash
env/native/bin/python repo/scripts/live_search.py --root . --budget 10
~~~

出现 `FiQA >` 后输入一条英文问题并回车。每次显示前五篇的文档 ID、原始 RRF 名次、分类分数和正文片段。输入空行退出。预算可选 0 到 20 的整数，表示每条查询最多让 Qwen 读多少篇。使用 `--budget 0` 会跳过 Qwen 加载和打分，仍使用 BGE 与学生网络，所有分类分数都由小模型估计。

下面的批处理命令在同一个进程里依次跑三题，复用加载好的索引和模型。

~~~bash
env/native/bin/python repo/scripts/live_search.py --root . --budget 10 --fusion original \
    --query "Why can two index funds tracking the same benchmark deliver different returns?" \
    --query "How does a bond's duration affect its price when interest rates rise?" \
    --query "Does paying a credit card before the statement date change the reported utilization?" \
    --out results/18-live-example/trace.jsonl
~~~

`--out` 可省略。它只配合显式 `--query` 使用，保存问题原文、调用名单、全部 20 篇的数值记录和耗时，不保存文档正文。再次执行时换用新文件名，程序拒绝覆盖已有文件。在 Slurm 上可直接执行 `sbatch --wait repo/slurm/live_search.sbatch`，这份[批处理脚本](../slurm/live_search.sbatch)写入 `results/18-live-作业号/trace.jsonl`。

## 三个现场问题里，哪些文档换了位置

本次 CPU 实测使用[这份索引配置](../reports/18-live/index.json)。每题的候选池始终是 RRF 前 20 篇。先由三项检索特征选出 10 篇，调用 Qwen 得到 10 个分数。其余 10 篇由[学生模型](partial-ranking.md)预测分数分布。最后把三项检索特征、分类分数期望和分类名次折扣期望送入五特征排序器。三题合计实际打分 30 对。

| 问题 | RRF 首篇 → 最终首篇 | 一篇文档的名次变化 | 最终前十中未直接打分的篇数 |
|---|---|---|---:|
| 同一指数的基金回报为何不同 | 206744 → 206744 | 408524 从第 7 升到第 2，Qwen 给出 0.90094 | 2 |
| 利率上升时，久期怎样影响债券价格 | 394702 → 401952 | 401952 从第 2 升到第 1，原首篇退到第 2 | 2 |
| 账单日前还信用卡会影响上报的额度使用率吗 | 550166 → 550166 | 65982 从第 8 升到第 2，Qwen 给出 0.91335 | 1 |

基金问题里，RRF 第 11 的 242992 获准打分，第 10 的 470687 没有。最终前者排第 20，后者排第 8。未读的 395842 也从第 14 进入第 9。这个例子能检查两件事。选择名单与截取 RRF 前十有区别，且未读文档仍有机会进入最终前十。

终端标记 `Qwen` 表示直接观测到的分数，标记 `estimated` 表示学生预测的均值。JSONL 的 `observed` 为空代表未调用，`expected_score` 保存观测值或估计值，`expected_discount` 保存分类名次的期望折扣。终端打印的数字只是其中一项特征。例如基金问题中 206744 的直接分数为 0.54287，低于 408524，却凭借其他特征仍排第一。

### 计时范围

[逐题实测](../reports/18-live/trace.jsonl)使用 CPU FP32，Qwen 按提示长度排序，每批最多两篇。以下单位均为秒，分别四舍五入。

| 问题 | 检索和选文 | 分类阶段 | 融合与结果构造 | 请求总计 |
|---|---:|---:|---:|---:|
| 指数基金 | 0.1343 | 9.0439 | 0.0020 | 9.1802 |
| 债券久期 | 0.0788 | 4.3172 | 0.0015 | 4.3974 |
| 信用卡额度 | 0.0825 | 4.3572 | 0.0016 | 4.4413 |

`request` 从调用索引前开始，到构造完 20 行结果为止。`classify` 包括取文、拼接提示、分词、模型前向与核对观测值。三次请求合计约 18.019 秒，其中分类阶段约占 98.3%。模型和索引启动时间由终端的 `Ready in` 单独显示。建库、排队、用户输入、终端打印和写文件都在请求计时之外。

三次单独请求未做重复计时或并发压测，不能据此估计生产环境的延迟分位数，也未在同题上实测全量 20 篇的速度。三题没有人工相关性标注。表中的升降描述模型行为，无法据此判断新排名更好或计算 nDCG@10。

## 核心计算

1. **关键词检索。** 英文转小写，使用正则 `[a-z0-9]+(?:'[a-z0-9]+)?`，保留单词内部的直撇号。连字符会拆开，不做词干化或停用词过滤。文档词频按实际出现次数计算，同一查询词只计一次。以总文档数 N、包含词 t 的文档数 df、词频 tf、文长 L 和平均文长 avgL 计算每个命中词的贡献，再求和。未命中文档不补入列表。

~~~text
idf = ln(1 + (N - df + 0.5) / (df + 0.5))
贡献 = idf × tf × (k1 + 1) / (tf + k1 × (1 - b + b × L / avgL))
k1 = 1.2，b = 0.75
~~~

2. **向量检索。** 复用 [hybrid.py](../scripts/hybrid.py) 的文本拼接和编码协议。文档按标题、空格、正文拼接，只有查询添加 BGE 查询前缀。输入最多 512 个词元，取最后一层 CLS 向量做 L2 归一化。CPU 上用 FP32 点积精确搜索全部文档。分片和凑批边界与原评测可能不同，未假定浮点数逐位相同。
3. **融合。** 两路各取最多 100 篇，按 `1/(60+rank)` 累加，某路缺席时该路贡献为 0。各路和融合列表都按分数降序，同分按文档 ID 的字符串降序。保留融合前 20 篇。`partial_rank.inputs` 按这个顺序生成九项检索特征，下游才能据此决定哪些文档值得让 Qwen 读。

## 不建全库也能检查什么

在仓库根目录运行 `python -m unittest discover -s tests -p test_live_index.py -v`。[测试](../tests/test_live_index.py)手算词频和长度归一化，检查同分、短列表、第 101 名、分片错位和文件被改动的情况。小型端到端测试用人工单位向量替代神经网络，实际执行分片合并、倒排检索、精确向量搜索和下游九维输入构造，需要 PyTorch。

若只想核对三条现场记录，在 `repo` 的父目录运行下面的命令。Python 3.10+ 和 NumPy 即可，无需模型或语料。

~~~bash
python -m unittest discover -s repo/tests -p test_live_search.py -v
~~~

[回放测试](../tests/test_live_search.py)按两路名次重算 RRF 次序，给 `search` 提供相同的名次和检索分数。替身分类器只能返回归档的实测值，访问未打分文档会失败。测试用仓库里的冻结参数重新计算每题的十篇调用名单、全部二十篇的最终次序、分数期望和折扣期望，并核对三个阶段耗时之和。这个步骤不会重新编码语料、运行 Qwen 或复测耗时。
