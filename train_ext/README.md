# Rank1 蒸馏与负例对照

这里复用 [Rank1 的公开训练数据](https://huggingface.co/datasets/jhu-clsp/rank1-training-data/tree/912dbf0387843307cc8457bb5b54e6bfa33196f6)，比较推理过程监督和仅标签监督。再改变训练集的负例构成，检验排序质量是否改善。原始论文的训练设计见[第 2 节与附录 A](https://arxiv.org/html/2502.18418v2)。

## 1. 离线准备

以下命令从项目根目录执行。数据脚本只用 Python 3.10+ 标准库。把上述版本的 train.json 放在 data/ 下，另备评测查询文件和 Qwen2.5 **Base** 模型目录。不要将原始语料、模型或生成的训练集提交到 Git。

~~~bash
python -m unittest discover -s train_ext -p 'test_*.py' -v
python train_ext/prepare.py --source data/train.json \
  --exclude-queries data/queries.jsonl --model models/Qwen2.5-1.5B \
  --train-size 10000 --dev-size 512 --out-dir artifacts/sft
python train_ext/prepare.py --source data/train.json \
  --exclude-queries data/queries.jsonl --model models/Qwen2.5-1.5B \
  --train-size 10000 --dev-size 512 --hard-fraction 0.5 --out-dir artifacts/sft_hard
~~~

- 用真实的评测查询文本去除重合。可多次传入 --exclude-queries，支持带 text 或 query 键的 JSONL、ID 到文本的 JSON 和每行一条文本的 TXT。仅按 Unicode NFKC、大小写和空白规范化后的文本排除精确重复，不能识别同义改写。无需测试相关性标注。
- 脚本扫描整个 JSON 数组，按规范化的查询与段落去重。遇到矛盾标签会剔除该对。固定种子 12345 按查询散列，默认约 1% 的查询留作开发集。然后分别按各自标签比例抽样，避免直接截取文件开头造成正例偏多。传 --train-size 0 可保留整个训练集，此时须关闭难例筛选。
- 难例实验先从训练集中已有的负例按去停用词后的词集 Dice 相似度降序选取指定比例，其余按固定种子的顺序补足。普通版和难例版保持相同的正例、负例数量和开发集。该启发式衡量词项重叠，语义难度仍需人工抽查或模型验证。
- 输出目录必须为空。manifest.json 保存哈希、去重数量、查询重叠检查、标签比例和负例平均 Dice 分。比较不同实验时应核对开发集文件哈希。每个目录都生成相同样本顺序的 reasoning 和 label 两套 JSONL，以及 LLaMA-Factory 的注册文件和训练配置。

## 2. 离线单卡快速验证

使用单独的 Python 环境，安装支持当前 CUDA 的 PyTorch，以及 transformers==4.57.6、peft==0.18.1、accelerate==1.12.0 和 safetensors。上游 vLLM 复现环境使用了其他依赖版本，两套环境分开管理。此入口直接读取本地路径，无需 datasets、LLaMA-Factory 或联网。

以下示例在 Slurm 已分配的单张 A100 上取 1024 对训练样本和 128 对开发样本。ROOT 指向含 data、models 和 upstream 的项目目录。路径按实际模型位置调整，两个排除文件都要提供，避免同一测试查询进入训练或开发集。

~~~bash
ROOT="$(pwd)"
MODEL="$ROOT/models/Qwen2.5-1.5B"
python train_ext/prepare.py --source "$ROOT/data/train.json" --model "$MODEL" \
  --exclude-queries "$ROOT/data/scifact/queries.jsonl" \
  --exclude-queries "$ROOT/data/fiqa/queries.jsonl" \
  --train-size 1024 --dev-size 128 --out-dir "$ROOT/artifacts/pilot"
for MODE in label reasoning; do
  python train_ext/train_lora.py --data-dir "$ROOT/artifacts/pilot" \
    --model "$MODEL" --out-dir "$ROOT/runs/sft_$MODE" --mode "$MODE" \
    --batch-size 2 --accumulation 8 --steps 64 --max-length 1536 --merge
done
~~~

这套小规模对照每步更新使用 16 对样本，共处理 1024 对，遍历完后重新打乱。两个版本都用完整推理输出判断长度，整条剔除超长样本，保留标签和 EOS。损失仅覆盖输出与 EOS，在每个梯度累积组中按监督 token 总数归一化。两组都为推理标记注册可学习词向量，新增词向量分别从 think 和 end 的 token 均值初始化。PEFT 只更新两个特殊词元行和 Qwen 注意力、MLP 线性层上的 LoRA 参数。

每次运行写入 adapter、train.jsonl 和 metrics.json。后者包含有效样本数、超长剔除数、开发损失、标签模式准确率、特殊词元更新幅度、吞吐和峰值显存。--merge 会额外生成完整的 merged 权重，直接用于后续推理。所有模型输出均应保留在受忽略的目录中。若只使用 adapter，先加载同版本基座和 adapter 目录内的分词器，仅在词表超出原嵌入行数时扩容，再调用 PeftModel.from_pretrained。

### 标签版与推理版统一评测

~~~bash
RUN="$ROOT/data/runs/SciFact_default_predictions.json"
python train_ext/score_labels.py --root "$ROOT" --dataset SciFact --run "$RUN" \
  --out-dir "$ROOT/runs/pilot_label" --model "$ROOT/runs/sft_label/merged" \
  --top-k 20 --limit 30 --batch-size 8
python scripts/run_rank1.py --root "$ROOT" --dataset SciFact --run "$RUN" \
  --out-dir "$ROOT/runs/pilot_reasoning" --model "$ROOT/runs/sft_reasoning/merged" \
  --top-k 20 --limit 30 --backend transformers --batch-size 8
~~~

两条命令复用相同的查询、文档、候选顺序和上游任务提示。标签版在单个预测位置比较两个标签，经二类 softmax 输出相关概率。每对的 tokens 记为 1，seconds 记录所属批次耗时的均摊值。telemetry.json 分别记录打分与程序总耗时。两组 scores.jsonl 可直接交给 scripts/evaluate.py，注意保持 --run、--top-k 和 --limit 一致。30 个查询的前缀只用于冒烟验证，正式比较应去掉 --limit。

## 3. 可选的 LLaMA-Factory 训练

采用独立环境中的 [LLaMA-Factory v0.9.3](https://github.com/hiyouga/LlamaFactory/tree/v0.9.3)。在具备 BF16 的单卡计算节点运行以下命令。配置生成时会写入绝对路径，请在训练文件系统内生成。

~~~bash
llamafactory-cli train artifacts/sft/label.yaml
llamafactory-cli train artifacts/sft/reasoning.yaml
llamafactory-cli train artifacts/sft_hard/reasoning.yaml
~~~

先用新的输出目录加 --train-size 256 --dev-size 32 --max-steps 1 验证环境。显存吃紧时用 --batch-size 1，脚本会调整梯度累积以保持单卡有效批量 128。注意扩充词表时 LLaMA-Factory 可能额外训练输入嵌入和输出层，需查看其启动日志。完整训练前请抽查分词长度，确认 2500 token 的上限没有截断最终标签。

[上游 7B 配置](https://github.com/orionw/rank1/blob/30585c2f3166b3df03e3b8f2d496d6dc5db68a9b/train_configs/train_lora_qwen_7b.yaml)使用 LoRA 秩 32、缩放参数 64、学习率 0.0001 和两轮训练。本实验默认用 1.5B 基座和数据子集，调整了批量和验证方式。v0.9.3 的特殊词元参数为 add_special_tokens。两个对照都使用相同词表和 empty 模板。

## 4. 评测约定

推理版按[上游推理代码](https://github.com/orionw/rank1/blob/30585c2f3166b3df03e3b8f2d496d6dc5db68a9b/rank1.py)在段落之后加换行和 &lt;think&gt;。仅标签版在段落后换行结束提示，直接比较带前导空格的 true 与 false 两个 token 的条件概率。两组应保持候选、任务提示与评测查询一致，报告 nDCG@10、每查询生成 token 数和 P95 延迟。两种监督的目标长度不同，单看训练损失无法判断排序优劣。根据开发集定参，最后用独立测试集评测。
