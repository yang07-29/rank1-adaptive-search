# Rank1 复现指南

[第 24 组跨社区实验](cqa.md)提供标准库离线审计、NumPy 完整重排和 Slurm 原始文本重跑三个入口。用 `python -S scripts/cqa_audit.py` 可从已公开名次重算新样本上动态与静态的差值。

[复现第 21–23 组同预算实验](fusion.md)可从已公布的 6,480 对分数开始，也可以从原始文本重跑 Qwen 前向和两种金融域融合模型。运行 `python scripts/search_demo.py` 后点“同预算”可按题核验。

本仓库从公开权重进行评测。上游的训练和评估配置见 [Rank1](https://github.com/orionw/rank1/tree/30585c2f3166b3df03e3b8f2d496d6dc5db68a9b) 与[论文附录 A](https://arxiv.org/html/2502.18418v2#A1)。7B 论文表格、公开小模型的复测和自行微调的实验须分列。使用 SciFact 英文检索任务，FiQA2018 可用作跨领域检查。

新增实验可按 [每题十篇与重训](partial-ranking.md)、[CPU 实测](partial-cpu.md)、[英文新问题检索](live-index.md) 分开复查。[五张图及其原始记录](figures.md)支持单独复查。下面前四条命令在仓库根目录执行，只需要 Python 3.10+ 标准库。最后一条额外需要 Matplotlib 和中文字体，输出到独立目录。

~~~bash
python -S scripts/inspect_case.py --qid 5616 --docid 391291
python -S scripts/inspect_case.py --qid 3830 --docid 54952
python -S scripts/audit_first_hits.py --check
python -S scripts/audit_unread.py --check
python scripts/plot_results.py --out artifacts/png --proof artifacts/figures
~~~

名次重建会验证同一查询下的 20 篇候选，未读审计会验证两种方案使用相同的十篇评分。两个检查均逐字节比对归档。需要更新报告时，先在独立目录用 --out 保存，再对照输入指纹和变动原因。

## 0. 克隆后在笔记本上复核

在仓库根目录用 Python 3.10 或更新版本运行，下面四条命令均只用标准库，不访问网络。

~~~bash
python scripts/check_reports.py
python scripts/replay_demo.py --qid 1292
python scripts/replay_demo.py --qid 1362
python scripts/scoreboard.py
~~~

演示读取按初排次序存放的 6,000 个分数和 300 条查询的正例位置，分别对初排、纯分类器排序和两者的名次融合复算 nDCG、MRR、Recall、理想上限与首个正例位置。只要有一行与归档不符，程序就会报错。它验证分数到指标的计算。要从模型重新得到分数，请继续下面的步骤。

### 金融问答演示

[64 秒无声录屏](rank1-demo.mp4)展示本地搜索工具。用 Python 3.10+ 安装可选的 PySide6，使用带简体中文字体的图形桌面，在仓库根目录运行下列命令。Windows 也可双击 `demo.cmd`。演示在 PySide6 6.9.2 上验证。

~~~bash
python -m pip install PySide6
python scripts/search_demo.py
~~~

- 00–20 秒，输入 IPO，打开 6800，点“定位标注回答”。切换三种排序，看文档 35191 从第 14 到第 6 再到第 1。
- 20–40 秒，切换问题搜索“低价股”。在 4968 的学习排序下，依次选择第一、第二篇文档，比较它们与标注回答的分差。
- 40–53 秒，在“调用预算”里选择 100% 和 50%。这里比较[固定配额的离线模拟](query-gate.md)。
- 53–64 秒，在“性能实测”查看[同一批输入的显卡计时](batches.md)。统计范围限于 48 道题的分类打分。

支持输入全部 648 个 FiQA2018 查询编号，或按关键词搜索[六道中文概述](fiqa-topics.json)。中文标题和摘要概述历史问答，仅用于分析检索效果。页面在本机读取真实英文实验归档，复算排序，未部署任意新问题的在线推理。标注正例用来核对结果，未标注的回答也可能相关。

以下两条命令只用标准库，可逐篇核对视频中的名次。每次都会复算两套数据的全部排名。

~~~bash
python scripts/replay_transfer.py --qid 6800
python scripts/replay_transfer.py --qid 4968
~~~

如需重新渲染无声 MP4，另装 PySide6、含 libx264 的 FFmpeg 及微软雅黑或思源黑体等简体中文字体，将 `ffmpeg` 放在 PATH 中。下列命令在仓库根目录执行。录制脚本自动输入关键词、派发鼠标点击，抓取实际 Qt 窗口并叠加指针及字幕。可用 --preview frames 只输出关键帧。

~~~bash
python -m pip install PySide6
python scripts/render_demo.py --out demo.mp4
~~~

### 重绘结果图

运行 `python scripts/plot_transfer.py`、`python scripts/plot_retrieval.py` 与 `python scripts/plot_budget.py` 可离线重绘早期的三张图。要从原始标签重新建立预算曲线使用的正例位置文件，在仓库根目录运行下列命令。脚本会先验证候选文件、标注和评分缓存，再核对深度 20、36、100 的值与归档一致。

~~~bash
python scripts/plot_budget.py --build-from ../data/runs/SciFact_default_predictions.json ../data/scifact/qrels/test.tsv
~~~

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

## 5. 复跑这批实验

在实验根目录执行。下面的两个 Python 环境和固定版本的上游仓库需按前文准备。首次验证可单独用 CPU 命令，默认只生成 20 个分数。

~~~bash
cd "$ROOT"
python3 repo/scripts/fetch.py --root . scifact fiqa rank1-run-files rank1-1.5b bge-small-en-v1.5 Qwen2.5-1.5B rank1-training-data
for pair in SciFact:scifact FiQA2018:fiqa; do
    dataset="${pair%:*}"
    dir="${pair#*:}"
    python3 repo/scripts/evaluate.py --run "data/runs/${dataset}_default_predictions.json" \
        --qrels "data/$dir/qrels/test.tsv" --depths 10,20,50,100 --out-dir "results/00-$dir-bm25"
done
sbatch --wait repo/slurm/cpu_check.sbatch
sbatch --wait repo/slurm/hybrid.sbatch
DATASET=FiQA2018 sbatch --wait repo/slurm/hybrid.sbatch
sbatch --wait repo/slurm/transfer.sbatch
sbatch --wait repo/slurm/controls.sbatch
sbatch --wait repo/slurm/prepare.sbatch
sbatch --wait repo/slurm/train_check.sbatch
~~~

**训练**　下列命令对应这批 128 步的 FP32 实验。每步 2 对样本，梯度累积 8 次，有效批量 16。GPU 上可用 `finetune.sbatch` 跑 BF16，两者需放在不同实验根目录，禁止覆盖同名输出。若只想复核数据，停在前一组命令即可。

~~~bash
for arm in standard-label standard-reasoning hard-reasoning; do
    VARIANT="${arm%-*}" MODE="${arm#*-}" sbatch --wait repo/slurm/finetune_cpu.sbatch
done
RUN_ID=01-cpu-matched K=20 LIMIT=10 TOKENS=512 sbatch --wait --time=02:30:00 repo/slurm/cpu_check.sbatch
for arm in standard-label standard-reasoning hard-reasoning; do
    sbatch --wait repo/slurm/eval_cpu.sbatch "$arm"
done
~~~

**同候选检查与标签版全量评测**　在 GPU 上生成前 10 条查询的 200 对对照。然后在 CPU 上评估全部 300 条查询。第二个全量任务校验并复用第一个任务的重叠分数，必须按顺序执行。

~~~bash
RUN_ID=01-native-rank1 BACKEND=transformers LIMIT=10 K=20 BATCH=20 SHARD=20 TOKENS=8192 \
    sbatch --wait repo/slurm/rank1.sbatch
TOKENS=512 sbatch --wait repo/slurm/eval_merged.sbatch all
for backend in cpu native; do
    python3 repo/scripts/compare_runs.py \
        --reference "results/06-$backend-standard-reasoning-t512/eval" --reference-name rerank@20 \
        --experiment "results/06-$backend-hard-reasoning-t512/eval" --experiment-name rerank@20 \
        --out-dir "results/06-$backend-hard-reasoning-t512/vs-standard"
done
sbatch --wait repo/slurm/label_full.sbatch
SOURCE=rrf sbatch --wait repo/slurm/label_full.sbatch
python3 repo/scripts/policy.py --run data/runs/SciFact_default_predictions.json \
    --qrels data/scifact/qrels/test.tsv --scores results/06-scifact-label/scores.jsonl \
    --low-k 10 --high-k 20 --fraction 0.2 --out-dir results/03-label-budget
~~~

**原始 vLLM 后端**　以下流程先检查 1,000 对，再完成 SciFact 的 30,000 对。两次运行的数据、权重、模型实现、GPU 型号、包版本、解码上限、分块大小和前缀顺序必须相同。首批得分通过校验后可以复用，汇总耗时也包含首次计算。发生超时或中断时使用相同的参数重提，已有完整分片会保留。

~~~bash
RUN_ID=01-vllm-pilot LIMIT=10 K=100 SHARD=250 TOKENS=8192 sbatch --wait repo/slurm/rank1.sbatch
PILOT=01-vllm-pilot RUN_ID=01-scifact-rank1 K=100 SHARD=250 TOKENS=8192 \
    sbatch --wait --time=04:00:00 repo/slurm/rank1.sbatch
sbatch --wait repo/slurm/replay.sbatch
~~~

**回放初排和模型的名次融合**　以已有的三个完整评分缓存分别作对照。脚本校验输入哈希和候选深度，纯重排与融合在每条查询上使用相同的模型分数。最后两条命令复原本地演示的正例位置和相对 BM25 的端到端质量差异。

~~~bash
for arm in bm25-label rrf-label bm25-rank1; do
    sbatch --wait repo/slurm/blend.sbatch "$arm"
done
python3 repo/scripts/replay_demo.py --reports results --build-from \
    results/02-scifact-hybrid/rrf.json data/scifact/qrels/test.tsv
python3 repo/scripts/compare_runs.py --reference results/00-scifact-bm25 \
    --experiment results/08-blend-rrf-label/eval --experiment-name blend@20 \
    --out-dir results/08-blend-rrf-label/vs-bm25
~~~

**跨预算与完整路径的比较**　下面三项对照的预算不同。前两项共用相同的 Rank1 缓存。最后一项同时更换候选来源和模型，不能单独估计某个组件的贡献。

~~~bash
R=results/07-scifact-replay
OUT=results/09-contrasts
python3 repo/scripts/compare_runs.py --reference "$R/controls" --reference-name fixed@100 \
    --experiment "$R/controls" --experiment-name fixed@20 --out-dir "$OUT/shallow-vs-full"
python3 repo/scripts/compare_runs.py --reference "$R/controls" --reference-name fixed@100 \
    --experiment "$R/oof" --experiment-name policy --out-dir "$OUT/learned-vs-full"
python3 repo/scripts/compare_runs.py --reference results/01-scifact-rank1/eval --reference-name rerank@100 \
    --experiment results/08-blend-rrf-label/eval --experiment-name blend@20 --out-dir "$OUT/hybrid-label-vs-rank1"
~~~

**跨域学习排序**　依赖两套混合初排、已经合并的标签版模型和 SciFact 原 FP32 分类实验。沿用前面的实验根目录。先以训练时分词器和合并权重分词器分别编码全部输入，再在单张 A100 上计算两域 BF16 分数，最后在 CPU 上拟合、冻结和评估。标签评分阶段要求使用空目录或已完成且配置一致的缓存。

~~~bash
sbatch --wait repo/slurm/prompt_audit.sbatch
sbatch --wait repo/slurm/transfer_labels.sbatch
sbatch --wait repo/slurm/pairwise.sbatch
env/native/bin/python repo/scripts/replay_transfer.py --reports results --refit
~~~

只复算已发布的评分结果时，从仓库根目录运行 `python scripts/replay_transfer.py`。添加 `--refit` 从源域数值记录重新训练，需要 NumPy。两种模式都不需要 GPU。完整方法见[跨领域排序实验方案](transfer-protocol.md)。

**可核验的输出**　只从完成的实验目录导出。模型、训练文本、语料、日志与推理原文不进入版本库。下面示例在独立目录生成快照，提交前应检查内容。

~~~bash
python3 repo/scripts/export_reports.py --out-dir snapshots 01-cpu-check 02-scifact-hybrid 03-budget 04-data
cd repo
python3 scripts/check_reports.py
python3 scripts/plot_budget.py
python3 scripts/plot_transfer.py
env_python="$ROOT/env/native/bin/python"
"$env_python" -m unittest discover -s tests -q
"$env_python" -m unittest discover -s train_ext -q
~~~

核查命令重新汇总逐查询指标，核对比较方向、输入报告指纹、预算、模型分数条数和训练曲线。完整复算 bootstrap 区间请按[评测说明](evaluation.md)重跑对应比较命令。用户自行切换到其他集群时应修改分区和 GPU 资源名。
