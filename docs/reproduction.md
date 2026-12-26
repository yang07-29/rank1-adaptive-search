# Rank1 复现指南

本仓库从公开权重进行评测。上游的训练和评估配置见 [Rank1](https://github.com/orionw/rank1/tree/30585c2f3166b3df03e3b8f2d496d6dc5db68a9b) 与[论文附录 A](https://arxiv.org/html/2502.18418v2#A1)。7B 论文表格、公开小模型的复测和自行微调的实验须分列。使用 SciFact 英文检索任务，FiQA2018 可用作跨领域检查。

## 1. 准备资源

仓库目录名取 `repo`，与 `models`、`results`、`data` 同级。也可以从仓库根目录执行以下命令，把父目录设为独立实验目录。

```bash
export ROOT="$(cd .. && pwd)"
mkdir -p "$ROOT"/{models,upstream,data,logs,cache,env,results}
git clone https://github.com/orionw/rank1.git "$ROOT/upstream/rank1"
git -C "$ROOT/upstream/rank1" checkout 30585c2f3166b3df03e3b8f2d496d6dc5db68a9b
git -C "$ROOT/upstream/rank1" submodule update --init --recursive
python scripts/fetch.py --root "$ROOT" rank1-1.5b scifact rank1-run-files
python scripts/run_rank1.py --root "$ROOT" --out-dir "$ROOT/results/01-scifact-rank1" --plan-only
```

受限网络可设置下载器的 `--endpoint` 为可访问的 Hugging Face 镜像。清单固定仓库版本、文件大小、Git blob 或 LFS SHA-256。只有通过校验的文件才能进入模型目录。可选资源包括 `rank1-0.5b`、`rank1-7b`、`fiqa`、`bge-small-en-v1.5`、`Qwen2.5-1.5B` 和 `rank1-training-data`。

## 2. 评分环境

**原始后端**　使用 Python 3.12、vLLM 0.7.2、Torch 2.5.1、Transformers 4.48.2。MTEB 必须取上游子模块指定的 22f49e2。项目提供 Linux x86-64 依赖锁，保留与原作者一致的核心推理版本。

```bash
python3.12 -m venv "$ROOT/env/runtime"
"$ROOT/env/runtime/bin/python" -m pip install -r requirements-cluster.lock
"$ROOT/env/runtime/bin/python" -m pip install --no-deps -e "$ROOT/upstream/rank1/mteb_branch"
```

**可移植后端**　使用另一个环境。对 rank1.py 和 prompts.py 校验哈希后，从语法树加载上游类，沿用原作者的提示构造、predict、二分类分数和回退流程。用 Transformers 单卡贪心生成替换 vLLM，并省去 MTEB 的元数据包装。该模式便于隔离依赖和验证小样本，速度、截断与数值结果不能和原版后端等同。只有原始后端使用上游模块完整导入。

```bash
python3.13 -m venv "$ROOT/env/native"
"$ROOT/env/native/bin/python" -m pip install -r requirements-native.txt
CUDA_VISIBLE_DEVICES="" "$ROOT/env/native/bin/python" tests/check_backend.py "$ROOT"
```

最后一条命令用随机微型权重验证评分与补判路径，无检索指标。生产环境的 CUDA 轮子需与驱动匹配。核心评测的纯 Python 测试不依赖任何一个 GPU 环境。

## 3. 一张 GPU 上复测

集群示例在 `$ROOT` 提交，分区名和资源名按实际集群调整。使用有意义且唯一的 RUN_ID。脚本默认读 `data/runs/SciFact_default_predictions.json`，与上游相同地截取每个查询的前 100 篇，按标题加空格加正文组织文档，采用作者的 SciFact 提示。默认上下文 16,000，最多生成 8,192 个 token，贪心解码。分块大小、设备和后端会影响结果。

```bash
cd "$ROOT"
# 原始 vLLM 后端，300 条查询，共 30,000 对
sbatch repo/slurm/rank1.sbatch
# 小样本兼容性检查，单独保存
RUN_ID=smoke-native BACKEND=transformers LIMIT=2 K=10 BATCH=10 SHARD=20 \
  sbatch --time=00:20:00 repo/slurm/rank1.sbatch
```

也可在计算节点直接运行，使用 `--backend transformers` 时对应切换到 native 环境。

```bash
env/runtime/bin/python repo/scripts/run_rank1.py --root . --out-dir results/01-scifact-rank1
env/runtime/bin/python repo/scripts/evaluate.py \
  --run data/runs/SciFact_default_predictions.json --qrels data/scifact/qrels/test.tsv \
  --scores results/01-scifact-rank1/scores.jsonl --depths 10,20,50,100 \
  --out-dir results/01-scifact-rank1/eval
```

**为何单独读候选**　[上游 run_mteb.py](https://github.com/orionw/rank1/blob/30585c2f3166b3df03e3b8f2d496d6dc5db68a9b/run_mteb.py) 对无子任务的 BEIR 数据集可能传入 `eval_subsets=[None]`，导致空结果。这里读本地快照，直接调用作者评分器，显式检查查询数和候选完整性。

## 4. 如何复核

- `config.json` 记录数据、权重指纹、参数与软件版本。已有分片若参数不同则拒绝复用。相同配置可用原命令续跑，请勿对同一目录并行写入。
- `shards/` 每片先校验后原子改名。只有全部完成后才写出 `scores.jsonl` 与 `telemetry.json`。评分缺失、重复或出现非有限值会中止。
- 对原版两次生成均计数，区分长度截断和补判。每个文档的秒数由该批总耗时均摊，不能用于推断在线 P95。
- 每项评测保留 `summary.json` 和 `per_query.csv`，95% 区间按查询成对重采样。候选覆盖、理想排序上限、真实重排分数分开解释。
