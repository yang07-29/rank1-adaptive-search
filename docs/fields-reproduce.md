# 如何复核或重训

先选一个问题。想核对论文式结果表，做第一节即可。想复查选模型、负例处理和预算控制，做第二节。想在自己的语料或机器上运行实际模型，从第三节开始。

## 先选一条复核路径

下面都从仓库根目录运行。想用自己的机器重训，先看第 3 节。只想检查公开数字，不用下载模型或原始语料。先拿一行结果对照原始分数，再考虑跑全量。

| 目标 | 命令 | 检查到哪一层 |
|---|---|---|
| 看主要差值 | `python -S -m fieldlab.scorecard` | 把登记实验的关键差值、区间、单位及来源与 CSV 对齐 |
| 跟一对问题 | `python -S -m fieldlab.pair_review --case 1` | 两问四个原始分数、平局、对错变化，随后核对论坛回归集 |
| 跟一个训练步 | `python -S -m fieldlab.step_view` | 在 Tk 窗口里对比梯度、优化器提议、写回与最终检查 |
| 只核对预测 | `python -S -m fieldlab.verify --pins-only --git` | 预测摘要、本地文件、当时的源文件和提交顺序 |
| 逐项对账 | `python -S -m fieldlab.verify --git` | 加上离线重排、成本、案例与诊断等 25 项检查 |
| 重新计算 | `python -m fieldlab.verify --deep --git` | 在前一项基础上重新拟合、重抽样和独立枚举，共 46 项 |

`--git` 需要完整提交历史。下载 ZIP 时请去掉这个选项，历史的先后关系将无法在本地核对。深度检查使用 CPU，需先运行 `python -m pip install -r requirements-audit.txt`。测试与重新训练的依赖更多，分别见[自动检查配置](../.github/workflows/check.yml)和第 3 节。

### 怎么读登记表

[预测登记表](../reports/prediction-pins.json)的每一项都有 Git 提交号和 SHA-256。前者指向一份历史版本，后者指向那个版本里清单文件的原始字节。清单又列出模型或训练记录、预测与代码的摘要。`--git` 检查有关文件在最后一份预测提交里是否齐全，也检查三个新增目录的标准标注和主报告路径在此之前是否已经进入 Git 历史。这个检查无法知道本地人员看过什么数据，也无法推断预训练语料是否与测试内容重叠。

重新训练时，自己生成的清单需要单独留档。不要直接拿仓库里的摘要验证一次新的训练。第 3–16 节按主题排列，涉及多项对照时要先完成所有预测留档，再运行任何接入对应测试标注的步骤。复算已经公开的分数可以验证实现，不能作为一次新的盲测。

## 1 · 用仓库里的排序独立重算指标

在 Git 仓库根目录运行，建议 Python 3.11–3.13。无需安装任何包，也不读取训练文件或在线 API。

```bash
python -S -m fieldlab.audit
```

程序逐一校验冻结清单中的文件，解包每个问题的候选顺序，检查自匹配、重复文档和预算约束，独立重算主要 nDCG@10 与人工评测结果。要追问某一道，可从 [paired.csv](../reports/25-fields/paired.csv) 取前两列组成 `forum/qid`，例如以下命令自动取第一行。

```bash
KEY=$(python -c 'import csv; r=next(csv.DictReader(open("reports/25-fields/paired.csv"))); print(r["forum"]+"/"+r["qid"])')
python -S -m fieldlab.audit --case "$KEY"
```

一次通过可以证明这些已保存的数字互相吻合。无法据此证明模型一定生成了这些输出，或预训练时一定没见过该文本。保留 Git 历史和冻结摘要是为了可追溯。

## 2 · 不加载模型，重新拟合和评估

```bash
python -m pip install -r requirements-audit.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m fieldlab.replay --refit --statistics
PIN=$(python -c 'import hashlib,pathlib; print(hashlib.sha256(pathlib.Path("reports/25-fields/index-frozen.json").read_bytes()).hexdigest())')
python -m fieldlab.index_report --expected "$PIN"
```

- `--refit` 从 648 题四路候选及其分数出发，重建 12 折与全开发集上的两套排序器。用历史模型重新计算旧系统，核对开发集之外的完整前二十名。
- 两个开关都省略时，仍会从挖掘记录重建四套负例，复选读者与权重，重拟合增益回归器，再重建分配和排序。
- `--statistics` 还会重做按题和共享正例簇的配对重采样、两个人工评测子集及逐题表。用单线程 BLAS 可以避免大量小矩阵的线程调度开销。不同版本的线性代数库有细微浮点差异，代码容许系数小幅偏差，但要求最终 ID 排序一致。
- `index_report` 单独检查 [CPU 近似索引试验](index-protocol.md)。上面的 PIN 是针对本地副本的一致性校验。需要外部锚点时，使用结果发布前已提交的摘要，切勿只信任待核验文件自己。

## 3 · 从原始材料开始

以下是 Linux + Bash 例子。在新目录执行。将仓库放在 `repo/`，大文件都在同一级的私有目录，避免将数据、权重和日志一并提交。Slurm 模板使用 normal 和 A100 分区，按本地环境调整分区、GPU 型号和时限。没有 Slurm 时可在合适的计算节点上运行同样的 Python 命令。完整训练和全量前向需要 CUDA。原实验使用 Python 3.13、PyTorch 2.8、A100 80 GB。

```bash
git clone https://github.com/yang07-29/rank1-adaptive-search.git repo
export ROOT="$PWD"
mkdir -p logs env
python3.13 -m venv env/native
source env/native/bin/activate
export PYTHONPATH="$ROOT/repo"
python -m pip install -r repo/requirements-fields.txt
# 下行仅在使用 API、图索引、在线路径计时时需要
python -m pip install -r repo/requirements-api.txt -r repo/requirements-index.txt
python repo/scripts/fetch.py --root "$ROOT" scifact fiqa bge-small-en-v1.5 Qwen2.5-1.5B rank1-training-data
python repo/scripts/cqa_setup.py texts --root "$ROOT"
python -m fieldlab.fetch_extra qqp ask quora bge --root "$ROOT"
python -m fieldlab.qqp data/qqp/train.parquet --root "$ROOT" --out data/qqp
```

[基础清单](../assets.json)、[额外交叉编码器](../fieldlab/cross-encoders.json)、[AskUbuntu](../fieldlab/ask-manifest.json) 和 [QQP](../fieldlab/qqp.py) 都校验文件。下载阶段需要 curl。已有同名文件校验不一致时先查版本，不要禁用检查。AskUbuntu 原始 TSV 同行包含标注列，建候选只保留问题、候选和原始分数，评估函数才解析标注值。CQA 的新相关性文件可延迟到提交预测后再取。公开仓库中另有已发表的旧开发标注和封存后的测试快照，完全重跑时不要用测试快照做选择。

### 重建旧模型

```bash
sbatch --wait repo/slurm/prepare.sbatch
MODE=label VARIANT=standard sbatch --wait repo/slurm/finetune_cpu.sbatch
python -m fieldlab.provenance --register-retrain --root "$ROOT"
```

初始检查点是 [旧的标签监督实验](../train_ext/README.md) 合并后的模型，来自 2,048 对样本。注册步骤校验配方、分词词表、训练清单和模型结构，写入当前复现实验的指纹。只有在 `results/25-fields` 尚无产物时才能注册。用已验证过、与原始归档逐字节相同的检查点时略过注册。不发布模型权重，重新训练后的数值可能随硬件和库版本波动。

### 一次跑到冻结，或按阶段分开

```bash
python -m fieldlab.workflow all --root "$ROOT"      # 只打印命令
sbatch --wait repo/slurm/fields.sbatch workflow all --run
sha256sum results/25-fields/release/frozen.json
```

`all` 顺序执行下表的阶段，不包含评估。实际实验分开调度 CPU 和单卡任务以减少占用。用 `python -m fieldlab.workflow 阶段名 --root "$ROOT" --run` 可以单独执行一段。不要在已有训练目录中重复执行整段。`matrix` 会跳过已经全部写出完成标记的模型组合。

| 阶段 | 输入与实际操作 | 校验点 |
|---|---|---|
| source | 新旧查询分离，清洗 AskUbuntu 训练样本 | 每个查询只出现一次，人工面板相关 ID 不进入训练 |
| index | BM25、原始 BGE，标题与全文，四种前缀组合诊断，拟合双路与四路排序器，旧入围方案 | 候选 ID 行序、语料指纹、旧调用名单 |
| encoders | 批内负例、显式负例、屏蔽同分量负例三次全参优化并重建索引 | hard 与 shielded 的批次指纹相同 |
| qqp | 三个种子的逐点与屏蔽目标，加单种子多正例 softmax | 每对实验的参数、步数、输入和顺序相同 |
| mining | 挖邻居、交叉编码器筛查、匹配回退、四次训练 | 第二负例以外的部分一致 |
| tokens | 生成五套候选与字段的提示缓存 | 重复评分先核对问题、文档及 token 序列 |
| scores | 17 个模型与字段组合，覆盖主实验及独立人工面板 | 物理前向成本与每个策略所需成本分开 |
| freeze | 汇集数字证据、开发选型、预算决策、完整前二十名 | 固定所有文件与预测代码摘要 |

近似索引和实测延迟可选。前两条 CPU 命令测开发集并在本机建索引。第三条在新题上实测完整检索，保存独立的排序摘要。最后一条需要实际 GPU 模型，测按需前向，不访问标注。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m fieldlab.ann --root "$ROOT"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m fieldlab.index_trial build --root "$ROOT"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m fieldlab.index_trial pair --root "$ROOT"
sha256sum results/25-fields/release/index-frozen.json
sbatch --wait repo/slurm/fields.sbatch benchmark
```

请在评估前把摘要另存到可追溯的版本记录。原始实验在 GitHub 发布了这一步。下面的环境变量应来自该记录，不要拿别人的摘要验证自己重新训练的模型。

```bash
python repo/scripts/cqa_setup.py labels --root "$ROOT"
python -m fieldlab.report --root "$ROOT" --expected "${FROZEN_SHA256:?provide the recorded study digest}"
python -S -m fieldlab.audit --folder results/25-fields/release
python -m fieldlab.replay --folder results/25-fields/release --refit --statistics
# 如果执行了独立图索引试验
python -m fieldlab.index_report --folder results/25-fields/release --record \
  --expected "${INDEX_SHA256:?provide the recorded index digest}"
```

## 4 · 自由输入问题

服务只绑定本机，单个进程同时接纳一个请求。初始化一次社区和模型。以下假设已生成自己的索引、模型和 `release`。

```bash
python -m fieldlab.server --root "$ROOT" --release results/25-fields/release \
  --forum unix --device cuda --check
python -m fieldlab.server --root "$ROOT" --release results/25-fields/release \
  --forum unix --device cuda --port 8765
```

在另一终端执行以下命令。示例保留两道题以触发批内再分配。

```bash
curl -sS http://127.0.0.1:8765/health
curl -sS -H 'Content-Type: application/json' http://127.0.0.1:8765/v1/search \
  -d '{"queries":["Which process is listening on port 8080?","How can a command survive SSH disconnection?"],"policy":"probe6","limit":3}'
```

- 仅检索时加 `--retrieval-only`，请求策略改为 `retrieval`，无需 Qwen。`--device cpu` 使用 CPU。可选 `--backend flat` 或 `--backend hnsw`，默认精确矩阵乘法。图索引要在本地从可信向量构建，加载前核对图文件、行序、向量和倒排表。哈希只检查一致性，不能为不可信文件背书。
- 完整读者模式支持 `fixed0`、`fixed2`、`fixed6`、`fixed10`、`probe6` 和 `token_cap`。`fixed0` 仍可能有交叉编码器成本。`probe6` 的额度只在当前批次内共享，只有一个问题时固定读六篇。`token_cap` 先分词再分配，可能留有余量。
- `reader_pairs`、`reader_tokens`、`front_pairs`、`front_tokens` 和 `passes` 是这次实际发生的调用。程序不允许提交测试题号或自带相关性。非法输入返回 422，单设备忙返回 429，只有检索器却请求读者返回 409。服务不含持久队列、身份系统或多租户限流。
- 需要更小的本地副本时，`python -m fieldlab.portable --root "$ROOT" --export` 导出冻结基座的 BF16 版本。逐张量与原文件转 BF16 的结果比较，不合并适配器。将输出目录的 `portable.json` 另存到可信的 `release`，CUDA 服务加 `--portable`。训练权重、原文与本地索引都应留在私有目录。

## 5 · 复核补充试验

公开副本在仓库根目录运行下列命令。摘要从冻结记录核对后填入。第一条只读历史 648 题标注，重训两套多档分配器并替换每题未读的八个分数。第二条才使用新题标签，并把理想分配置于单独一列。第三条重建三份学习排序权重及压力测试统计。

```bash
python -m fieldlab.decision_run --folder reports/25-fields --verify
python -m fieldlab.decision_report --expected "${DECISION_SHA256:?use published decision digest}"
python -m fieldlab.body_report --expected "${BODY_SHA256:?use published body digest}"
python -S -m fieldlab.cases
```

重训时，第四节的服务使用自己的私有工作目录。以下命令在同一个工作目录运行。主流程的 freeze 阶段会额外生成 decision-frozen.json。在读取新题标注前也请记录它，和隐藏正文实验的 body-frozen.json。两次重建 BM25 都需要 CPU 和额外磁盘。图索引、隐藏正文、按需实测可分别执行。

```bash
python -m fieldlab.contamination --root "$ROOT"
python -m fieldlab.no_banner all --root "$ROOT"
sha256sum results/25-fields/release/{body,decision}-frozen.json
sbatch --wait repo/slurm/fields.sbatch decision_live --benchmark
# 主报告已经按第三节生成，且摘要已单独存档时
python -m fieldlab.body_report --record --folder results/25-fields/release --expected "$BODY_SHA256"
python -m fieldlab.decision_report --record --folder results/25-fields/release --expected "$DECISION_SHA256"
python -S -m fieldlab.cases --record --folder results/25-fields/release
```

可以在本机输入一批英文问题，验证两次真实打分的账单。每多一个问题，整批增加六次读者打分。单题没有可跨题转移的额度。

```bash
python -m fieldlab.decision_live --root "$ROOT" --forum unix --policy decision_dp \
  --questions "Which program is using port 8080?" "How do I count lines?" "How can I detect my shell?"
```
## 6 · 可以中途暂停的桌面实验

**先试两道可以看懂的英文问题**。有 Python 3.10+ 和 Tk 就可以打开，不需要模型。读者对照使用本机 RTX 5060 Laptop 的真实记录，可以从分差重算排名。命令从仓库根目录执行。

```console
python -S -m fieldlab.desktop --examples
```

- 先看查找监听 8080 端口的进程。基座把同端口的 Apache 配置帖排第一，适配器把反查进程的帖子排第一。
- 再看停止命令并保留终端。基座把终止命令排第一，打开适配器后，排在前面的问题变成关闭终端但保持命令运行。词很像，要留下的对象却反了。
- “只比分差”按十篇的原始分差排，同分保留初排。“前级”与各百分比根据两张榜的名次折扣重新计算，同分保留前级顺序。变动权重只改变本地显示，不会改写主实验配置。点任意一行会继续跟随对应的文章。

从同一轮 12 条自由输入中选出两条说明差异，5 条在纯读者对照中换了首位。**没有人工标注**，看过分数再挑例子，不用它们估计准确率。两例各有 10 对前级、10 对原始读者和 10 对开启适配器的读者。每一对读者复用相同输入编号。只保留 [问句、数值和自行撰写的中文题意](../reports/examples/reader-pairs.json)，原帖可从 [Unix & Linux](https://unix.stackexchange.com/) 对应的文档号访问。原始输入不含中文解说，切换示例不会重新发起推理。实时代码使用 `--brief` 时，中文题意也只在前向完成之后加入视图。此开关仅用于单题搜索，不能用来隐藏其他页面的数据。


运行环境需要带 Tk 的 Python 3.11 或更高版本。Linux 可能需系统包 python3-tk 和本地图形会话。在本地克隆的仓库根目录运行。

```bash
python -S -m fieldlab.desktop
```

**公开版**直接进入实验复盘。选择社区、输入形如 unix/123 的实际题号，或从筛选菜单选择重排丢掉首位的例子。点击行锁定一篇帖子，切换方案时尽量保持选中同一篇。未获准读取的分差会隐藏。公开版只有 ID、少量自写主题和数字，有本地原文时可先运行 `python -m fieldlab.catalog --root "$ROOT"` 生成私有标题表。查原帖按钮会在浏览器打开站外链接。

**批次实验**允许输入 2 至 6 个题号。先按每题五个冻结的预测值和总预算求解，再点揭晓，核对每题的实际排序及全批输入 token。此处用独立的纯 Python 动态规划，测试对照生产求解器和小规模穷举。自选批次的预算在这一批内平衡。原报告按整社区平衡，因此同一题可能分到不同的篇数。均额 4 和 8 只用于观察预算变化，未重新训练。挑选小样本不估计总体效果。

**实时模式**需要自行准备本地数据、索引、模型和配置，不要把数据目录或私有文件写进 Git。命令默认使用公开数值记录，若使用自己的训练产物需指向整套匹配的 release。

```bash
python -m fieldlab.desktop --root "$ROOT" --forum unix --device cpu --retrieval-only
python -m fieldlab.desktop --root "$ROOT" --forum unix --device cuda --portable --replay
```

切到实时搜索，输入自由英文问题。选择 0、6 或 10 篇后按回车，切回初排只改变视图，账单始终是这次真实调用的成本。需要跨问题分配时，进入批次实验，选择用本机模型实测。每题先读两篇，显示前两篇分差和计划，等待用户继续，第二次只读尚未计算的获批项。关闭或改写问题会放弃未提交的计划。每批平均六篇，前级开销单计。自由问题没有人工标注。

同一五档求解器也可通过第四节的接口调用。健康检查返回 `decision_dp=true` 时将请求中的 `policy` 改为 `decision_dp` 即可。请求返回两段实际打分对数，未配套控制器时返回 409。

**同文档对照**检查 LoRA 究竟改变了什么。实验复盘里点“同文档对照”，在 Qwen 基座和 Qwen + LoRA 之间切换。每题从同一组十篇的两份原始分差分别排序，分数相同则保留学习召回的顺序，后十篇不动。两份完整顺序均须与公布的预测逐项一致。右栏始终跟随当前选中的同一篇文档，可以看到它的两个名次、两项分差和实际输入长度。两条路线都不混入交叉编码器的分数。

本地 `--portable` 模式使用已选中的适配器查十篇后，点“对照基座 +10 篇”。保留同一批输入的词元编号，临时关闭适配器，再算十对，随后恢复。原请求加额外对照共算二十对 Qwen，另有十对前级。来回切换复用本次结果。短预算不提供这个按钮。`--baseline` 省掉了前级并改变融合方式，不能用于单独归因适配器。实现与测试见 [reader_pair.py](../fieldlab/reader_pair.py) 和 [配对测试](../tests/test_fields_reader_pair.py)。

## 7 · 梯度裁剪对照

[实验条件及记录规则](clip-protocol.md)包含训练脚本的历史指纹和四个模型格子的对照关系。默认流程不会额外启动这六次训练。在原来的私有目录完成主实验打分与冻结后，按下列顺序运行。

```bash
sbatch --wait repo/slurm/fields.sbatch clip_trial run
python -m fieldlab.clip_trial freeze
sha256sum results/25-fields/release/clip-frozen.json
# 先存档摘要，再生成主实验的 judgments.json.gz
python -m fieldlab.clip_report --folder results/25-fields/release --record --expected "$CLIP_SHA256"
```

公开仓库省去训练步骤，在仓库根目录执行 `python -m fieldlab.clip_report --expected "$CLIP_SHA256"`。它同时检查裁剪开关两侧的分词、训练次序、评分批次与梯度记录，再从未混入检索分的前十篇名次复算交互差。

## 8 · 半参数适配器

[秩分配方案](rank-protocol.md)还需要三份 masked 适配器、QQP 训练组、冻结的标题输入以及人工候选顺序。GPU 命令先生成四份可实际加载的压缩文件，再训练直接学习秩 4 的对照并打分。输出都在私有目录内。按种子和方案记录已完成的步骤，中断后从完整记录处恢复。

```bash
sbatch --wait repo/slurm/fields.sbatch rank_trial run
python -m fieldlab.rank_trial freeze
sha256sum results/25-fields/release/rank-frozen.json
# 存档所有预定摘要，主实验生成 judgments.json.gz 后再执行
python -m fieldlab.rank_report --folder results/25-fields/release --record --expected "$RANK_SHA256"
```

公开复核只需 `python -m fieldlab.rank_report --expected "$RANK_SHA256"`，会从每个投影的方向能量重建 196 个秩，检查各类投影、参数数目、校准与检查残差、同批打分开销、逐题排序和社区区间。要复核实际 PEFT 加载与物理压缩，需要在原始环境重跑训练阶段。
## 9 · 逐题用预算与批内分配

[流式规则](stream-protocol.md)规定第 1 题到来前知道窗口长度，看不到第 2 题及以后请求的分数。下面四条命令分别固定八种顺序的动作、对真实查询逐条计时、复算动作和在取到主报告标注后评估。第一条要先有 decision-frozen.json。请在评估前存档 stream-frozen.json。逐题请求的实测用时和整批调度的缓存回放分开记录。

```bash
python -m fieldlab.stream_run
sbatch --wait repo/slurm/fields.sbatch stream_live --benchmark
python -m fieldlab.stream_run --folder results/25-fields/release --verify
# 仅在存档并得到主报告标注之后
python -m fieldlab.stream_report --folder results/25-fields/release --record --expected "$STREAM_SHA256"
```

按[推理分批方案](packing-protocol.md)复测时要准备真实模型、开发数据、前级索引和 decision-model.json。运行会在 12 个社区上各做 4 轮，每轮包含 4 个方案。不要用测试标签挑选分批参数。

```bash
sbatch --wait repo/slurm/fields.sbatch packing_trial
python -m fieldlab.packing_report --record --folder results/25-fields/release
```

公开读者可直接在仓库根目录运行 `python -m fieldlab.packing_report`，核对每批计费、分段回溯、交叉顺序、计时、数值偏移和区间。复核测量记录不需要 GPU，重新测时需要。

## 10 · 论文引用检索

[SCIDOCS 方案](scholar-protocol.md)沿用早期 FiQA 权重。准备步骤会检查 25 的训练材料与全文检索模型，先准备正文和查询，标签单独下载。以下命令从第三节的私有工作目录运行。若使用提交前已经存在的独立预测记录，请使用那次发布的摘要。

```bash
python -m fieldlab.scholar_data
python -m fieldlab.scholar prepare
sbatch --wait repo/slurm/fields.sbatch scholar score
FOLDER=results/26-scholar/release
sha256sum "$FOLDER/frozen.json"
# 对外记录预测摘要，填入 SCHOLAR_SHA256
python -m fieldlab.scholar_report --folder "$FOLDER" --expected "$SCHOLAR_SHA256" --blind
# 等所有计划中的预测都已存档，再取标签
python -m fieldlab.scholar_data --labels --folder "$FOLDER" --expected "$SCHOLAR_SHA256"
python -m fieldlab.scholar_report --folder "$FOLDER" --record-from data/scidocs/qrels/test.tsv --expected "$SCHOLAR_SHA256"
```

同一篇查询在同一批十篇中试用完全相同的实际模型得分。矩阵的每一列只改变借用的权重，计算整张表不会增加模型的前向次数。公开复算用 `python -m fieldlab.scholar_report --expected "$SCHOLAR_SHA256"`。
## 11 · 从自己训练出的适配器继续做两问两文实验

[继续微调的方案](contrast-protocol.md)固定初始读者、旧任务窗口和新任务的两个方向。先分清两种复现。

**复核已发布结果。** 在仓库根目录运行下列命令，摘要取自登记表。第一条不读测试标签。第二条读取评分与公布的对应关系，重算旧任务和新任务的主比较、逐臂指标与重采样区间。

```bash
python -S -m fieldlab.contrast_proof --expected "$CONTRAST_SHA256" --receipt reports/examples/step-receipt.json
python -m fieldlab.contrast_report --expected "$CONTRAST_SHA256"
```

**用自己的新训练重新做一次。** 即便设备相同，主实验里的实际计时也会改变发布摘要。直接套用原始实验 27 的摘要，会把新实验当作历史实验而报错。下面的命令在第三节的私有目录运行。先完成实验 25，保存自己的结果摘要，暂不评估。要求开发集仍然选中同一组前级、读者与权重。如果选择变了，已不满足此次条件，应单独定义并报告新的对照。

```bash
python -m fieldlab.contrast_data fetch-train
python -m fieldlab.contrast_data audit-train
python -m fieldlab.replica27 prepare --expected "$FROZEN_SHA256"
# 把 run/replica27/lineage.json 的摘要保存在单独的版本记录中，保留当次代码版本
sha256sum run/replica27/lineage.json
# REPLICA_SHA256 为上一步保存的独立记录
sbatch --wait repo/slurm/fields.sbatch replica27 smoke --lock "$REPLICA_SHA256"
sbatch --wait repo/slurm/fields.sbatch replica27 train --lock "$REPLICA_SHA256"
```

[复现实验登记程序](../fieldlab/replica27.py)从已冻结的前级榜单和词元缓存独立重建 1,536 个问题的前六篇，逐条检查长度。它在私有目录生成单独的实验副本，明确列出新主实验、旧任务输入词元和候选清单三个标识。只替换这三个常量，原仓库不写入任何修改。新任务的快照、训练顺序、目标、超参数和判定条件原样保留。之后每一步都校验副本和原代码的逐文件差异。请保留同一 Git 版本完成一次独立实验。

原始 NevIR 数据在列名中隐含配对关系。等论坛与论文实验的预测都保存以后，在独立目录生成供评分使用的无键输入。以下为 Bash 示例。不要将原始测试文件传入打分目录。评分程序对每个问题文档对独立打分，不允许根据同一组里另一问的得分强制选另一篇。

```bash
INPUT_ROOT=$(mktemp -d)
python -m fieldlab.contrast_data fetch-test --root "$INPUT_ROOT"
python -m fieldlab.contrast_data prepare-test --root "$INPUT_ROOT"
mkdir -p results/27-contrast
cp -n "$INPUT_ROOT/results/27-contrast/unkeyed.json.gz" results/27-contrast/
sbatch --wait repo/slurm/fields.sbatch replica27 score --lock "$REPLICA_SHA256"
sha256sum results/27-contrast/release/frozen.json
# 发布新的实验 27 预测摘要，记作 CONTRAST_SHA256
python -m fieldlab.replica27 proof --lock "$REPLICA_SHA256" --seal "$CONTRAST_SHA256"
```

如果也要重建写回检查，这里先转到第 16 节完成两次独立的训练复验与保存预测，再回来读标注。所有预测存档后，先按第三节生成自己的主评测文件。再让评估程序读取带对应关系的测试文件。不要把复制后的原始文件加入公开仓库。

```bash
cp -n "$INPUT_ROOT/data/nevir/test.jsonl" data/nevir/
python -m fieldlab.replica27 report --lock "$REPLICA_SHA256" --seal "$CONTRAST_SHA256"
```

若持有本次实验的原始工作目录，可用 `python -m fieldlab.replica27 audit` 重建初始父实验的三个标识。上面的独立登记针对从头训练后的新目录。原实验直接依次使用 `contrast_train --smoke`、`contrast_train`、`contrast_score`、`contrast_proof` 和 `contrast_report`，没有改写任一预定标识。

## 12 · 分开验证硬件、模型和离线记录

- [桌面实机与环境](laptop.md)说明自由搜索所需的本地数据，及已公开记录中能复核的部分。
- [八组适配器](adapter-probe.md)提供完整干预、两种归因计算和独立前向核验。
- [跨批次检查](adapter-shape.md)和[精度对照](adapter-numerics.md)说明如何在同一组词元上改变执行形状。这两项只排查一条具体搜索，不能代替独立测试。
### 原始计时能否对上

只依赖 Python 标准库。两份成批记录可用 `python -S -m fieldlab.timing --partial`。逐条请求记录也归档后，用 `python -S -m fieldlab.timing` 复核全部三份计时。单独运行 `--record` 生成一份新的本地汇总，公开记录的校验不需要该选项。

- 常规路径每个社区测一批 24 题、五种策略。另测前六题的单请求，三种策略。检查随机顺序、前级工作量、提交批次、令牌上限和时钟加总，重新计算每组的均值、中位数、P95 和总吞吐。
- 预算分配器各测 12 批，检查固定六篇与常规路径在相同题上的工作量，按实际批次配对。两组中位数之差与「逐批相减再取中位数」可能不同。计划时间已经算在读取阶段里，不能再加一次。
- 流式路径按冻结顺序取每个社区首个完整窗口。逐条检查两臂顺序、只读一次的前缀、累计付费、可结清余额和两臂前级令牌数。另统计实机与离线档案的读深差异。比较输入文档、排名和令牌时，取**与实机读深相同**的离线参照，避免把决策不同和评分不同混到一起。

计时从已装入内存的模型、索引开始，不含网络往返和服务排队。每条计时是一次观测，`passes` 记录提交给读取器的工作量，底层仍可能分为多个 CUDA 批次。程序可检查已有日志的一致性，无法凭一份日志验证计时器外的操作或推断线上服务指标。

## 13 · 强制改动一道题，找出谁把预算让给它

[预算交换的推导](budget-exchange.md)列出了分数的取整、同分时的顺序和不改变原决策的判断方法。下面的第一条只核对公开证据与汇总。第二条会把一笔具体调动逐题展开。第三条再用 NumPy 从打分和约束重求 62,485 个带条件的最优解。

```bash
python -S -m fieldlab.exchange
python -S -m fieldlab.exchange unix/101392 --depth 6
python -m fieldlab.exchange_build --expected "$DECISION_SHA256"
```

其中 `DECISION_SHA256` 为独立保存的 `decision-frozen.json` 的摘要。重建只用到锁定的预测、成本和动作，不读新题的相关性。把第三条换成带 `--record` 的命令会生成一份交换表，只适用于未生成过该文件的新实验目录。交互界面另有「核对实际得分」，需先取得对应的标注。用答案检查一笔交易的得失，不能回过头改变那一笔交易。

## 14 · 复测子批分段

对同一个模型只改变一件事，即每次送进 GPU 的输入怎样分组。四组路径由固定六篇、五档分配各自配两种组批方式构成。两份原始计时各跑过一次的批次不能当作这轮的基线。应在同一次申请到的卡上运行全部四组，对每社区的四轮先取中位数，再做配对比较。输入、预算、补齐、批次数和顺序的检查见[实验方案](packing-protocol.md)。

```bash
python -m fieldlab.packing_trial
python -m fieldlab.packing_report --folder results/25-fields/release --record
# 使用公开计时，只复算统计
python -m fieldlab.packing_report
```

检查输入摘要或动作清单一旦失败，应先调查运行环境，不能拿两份不同阅读量的耗时来说明分批有用。更换设备要重新校准。命令行计时不覆盖 HTTP 服务和排队。


## 15 · 把每类的秩约束换成一个参数总额

[追加方案](across-protocol.md)使用上一步公开的校准量。先复算三次最优分配，不需要测试标签、训练语料、PyTorch 或 GPU。去掉 `--independent` 只跑同余分组算法。加上它会用逐投影的多选背包独立核对最优值和三档数量。两条路径对原始浮点数用同一分母精确求和，原始测量本身仍有数值误差。

```bash
python -S -m fieldlab.across --independent
python -S -m unittest discover -s tests -p "test_fields_across.py"
```

从头训练的工作目录需已做完第 8 节，保留三份秩八父模型及三份 responsealloc 权重。把自己的 `rank-frozen.json` 摘要保存在 RANK_SHA256，不能直接沿用原实验的文件摘要。只有第一条使用 GPU。运行时先核验校准样本和词元，重算响应方向，与已保存的 784 个方向比对。新旧方向的正负号成对对齐，不能只翻转 A 或 B 中的一个。

```bash
python -m fieldlab.across_trial run --parent "$RANK_SHA256"
python -m fieldlab.across_trial freeze --parent "$RANK_SHA256"
# 对外存档 across-frozen.json 的摘要，填入 ACROSS_SHA256
python -m fieldlab.across_trial verify --folder results/25-fields/release --expected "$ACROSS_SHA256"
# 全部预测已公开存档、主评测写入 judgments.json.gz 后
python -m fieldlab.across_report --folder results/25-fields/release --expected "$ACROSS_SHA256" --record
```

若只复查仓库里的已公开结果，取公开的 ACROSS_SHA256，运行 `python -m fieldlab.across_report --expected "$ACROSS_SHA256"`。除各社区的 nDCG@10 以外，附报哪些首位保持不变可以由分差直接验证。旧首位与第二名的分差严格大于十个扰动的最大值减最小值时，旧首位必然保留。这个判断用到了新旧两组打分，仅供事后诊断。
## 16 · 独立复验 FP32 写回与后续训练

第 11 节的 `proof` 完成后，先留在没有读取新测试标注的工作目录。保留 15 份适配器、每份的曲线与配置、去除列名对应关系后的输入和发布清单。沿用自己登记的一套源码、同一父版本和 `REPLICA_SHA256`。摘要变量各指向自己这轮运行的结果，不能填入公开历史值。

~~~bash
# 复跑三次原更新。旁路只观察，写成实际日志。
sbatch --wait repo/slurm/fields.sbatch replica27 shadow --lock "$REPLICA_SHA256" --seal "$CONTRAST_SHA256"
python -m fieldlab.replica27 shadow-check --lock "$REPLICA_SHA256" --seal "$CONTRAST_SHA256"

# 另训三次。额外修正后的值真正参与下一步计算。
sbatch --wait repo/slurm/fields.sbatch replica27 guard-train --lock "$REPLICA_SHA256" --seal "$CONTRAST_SHA256"
sbatch --wait repo/slurm/fields.sbatch replica27 guard-score --lock "$REPLICA_SHA256" --seal "$CONTRAST_SHA256"
sha256sum results/27-contrast/release/guard-frozen.json
# 单独对外保存新增预测清单的摘要，记为 GUARD_SHA256
python -m fieldlab.replica27 guard-proof --lock "$REPLICA_SHA256" --seal "$GUARD_SHA256"

# 完成第 11 节的 report，两个任务共用同一份对应关系
python -m fieldlab.replica27 guard-report --lock "$REPLICA_SHA256" --seal "$GUARD_SHA256"
~~~

`shadow` 从父模型重放原有的三个 step 种子。若日志或末尾矩阵出现差异，只能将旁路称为一次不同的复跑。`guard-train` 在独立子目录保留三条新轨迹。每一步中，顶层 `stored` 表示新轨迹上执行常规投影后的中间值，`guard.dot` 是存回并复查后真正进入下一步的位移点积。两条轨迹分开以后，不能把它们当作同一梯度条件下的配对更新。

只复核这里公布的历史实验时，不需要权重和重训。先完成公开清单核验，再读取 [登记表](../reports/prediction-pins.json)里的两个摘要。

~~~bash
CONTRAST_SHA256=$(python -S -c 'import json; print(json.load(open("reports/prediction-pins.json"))["contrast"]["sha256"])')
GUARD_SHA256=$(python -S -c 'import json; print(json.load(open("reports/prediction-pins.json"))["guard"]["sha256"])')
python -S -m fieldlab.update_report --expected "$CONTRAST_SHA256"
python -S -m fieldlab.guard_proof --expected "$GUARD_SHA256"
python -m fieldlab.guard_report --expected "$GUARD_SHA256"
~~~

为避免读者把归档成功误读成数值通过，可以给原实验的 `contrast_proof` 命令加 `--strict-updates`。公开的旧记录在这条命令下**应当返回失败**。具体步号与判断式见[原始失败记录](update-rounding.md)。这条额外命令故意触发错误，未放入成功路径。