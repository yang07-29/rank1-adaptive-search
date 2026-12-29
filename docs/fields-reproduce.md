# 如何复核或重训

先选一个问题。想核对论文式结果表，做第一节即可。想复查选模型、负例处理和预算控制，做第二节。想在自己的语料或机器上运行实际模型，从第三节开始。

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
