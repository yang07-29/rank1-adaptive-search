# 用本地适配器重跑一次压缩

[参数分配算法](across-protocol.md)可以直接写出新的 PEFT 检查点。原实验使用 Qwen2.5-1.5B，七种投影的原始秩为八。这里另提供两个入口。一条路径在 CPU 上验证从训练到加载的每个步骤，另一条路径接受自己的本地权重。

## 电脑里没有模型

在仓库根目录创建 Python 3.11 至 3.13 的独立环境。首次安装依赖需要联网，下面的模型运行不访问模型托管网站。

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-native.txt
python -m fieldlab.lora_smoke
```

这条命令随机初始化一个三层 Qwen2，用 12 组人工构造的整数序列训练 16 步。每组两正两负，和主试验共用 [masked 排序目标](../fieldlab/objectives.py)。再从每个低秩投影收集有效位置的响应，求解不同单价下的最优分配，把 9,312 个可训练元素压到 4,656 个。最后在新建的底座上加载，比较张量内容和真实前向的分差。这里检查的是实现，**不提供 1.5B 模型的质量估计**。

想逐项检查时，把以下命令的输出目录换成一个还不存在的位置。内容只保存在本机。

```bash
python -m fieldlab.lora_smoke --keep ../tiny-check
python -m fieldlab.export_lora --base ../tiny-check/base --adapter ../tiny-check/source --tokens ../tiny-check/tokens.jsonl --target 2 --batch-tokens 83 --out ../tiny-check/second
python -m unittest discover -s tests -p "test_fields_export_lora.py" -v
```

`source` 和 `compressed` 目录分别保存更新前后的适配器。打开 `compression.json`，把 `widths` 中的每个宽度乘上同名的 `ranks` 再求和，结果应为 4,656。`--target 2` 只规定参数总量等于处处秩二的方案，实际有些层可以高于二。检查 `usage` 中的有效 token 与补齐格子。单元测试还会将同样输入改成单条前向，确认补齐位置没有影响校准。

## 已有一个本地 Qwen2 或 Qwen2.5 适配器

使用浮点 safetensors 底座和普通的单任务 PEFT LoRA。底座采用 Qwen2 解码器，各层的 q、k、v、o、gate、up、down 必须都有同秩增量，所有矩阵一共形成三种输入宽度加输出宽度。源秩在 2 到 64 之间，alpha 是秩的正整数倍。当前实现不接受量化底座、DoRA、RS-LoRA、复制层、额外保存的词表或其他权重。输出因子为 FP32。将半精度源因子升为 FP32 时，参数减半也可能没有减少存储字节。

准备一份 UTF-8 文件 `calibration.jsonl`。每行是同一个 tokenizer 得到的一条完整输入，仅含整数编号。保留任务提示和真正的结束标记，不要预先补齐。长度由列表确定，不能通过比较 pad 编号判断结尾。示例中的数字只解释格式。

```json
[2, 10, 3, 10, 5]
[2, 10, 3, 11, 4, 5]
```

```bash
python -m fieldlab.export_lora --base /local/base --adapter /local/source --tokens /local/calibration.jsonl --target 4 --out /local/compressed
```

默认使用 CPU 的 FP32 前向。安装与硬件匹配的 PyTorch 后，可在支持 BF16 的 CUDA 设备上加 `--device cuda`。`--batch-tokens` 限制每批补齐后的格子数，默认为 4096。单条输入超出该值或模型上下文时会报错。输入按真实长度排序、右填充，每批不超过 64 条。程序保留全部 token 编号和低秩二阶矩，无需积累完整隐状态。不熟悉本地模型的数据来源时，先核查文件再处理。

```python
from peft import PeftModel
from transformers import Qwen2ForCausalLM

base = Qwen2ForCausalLM.from_pretrained("/local/base", local_files_only=True, use_safetensors=True)
model = PeftModel.from_pretrained(base, "/local/compressed", local_files_only=True).eval()
```

新文件先写到临时目录。实际重载后逐投影检查 A、B、秩、倍率，再检查第一条输入的末位置隐状态有限。通过后才在目标路径留下可用目录。已有目标会被拒绝。原权重文件只读。输出不包含输入原文或原始 token 序列，仍包含模型权重和聚合响应统计，使用前须遵守原模型和数据的许可。

## 读导出报告

| 字段 | 可以判断什么 |
|---|---|
| `parameters` 与 `source_parameters` | 两套实际因子的元素数 |
| `weight_bytes` | 新的 safetensors 文件字节数，另计配置及诊断记录 |
| `equal_rank_relative_error` | 按响应方向、每处都取目标秩时的局部残差比例 |
| `calibration_relative_error` | 同一批校准输入和同一参数总额下，跨投影重新分配后的局部残差比例 |
| `first_hidden_l2_change` | 一条输入最后位置的隐状态变化，只作读取检查 |
| `spectrum` 与 `solver` | 各方向收益与选择依据，可在无模型环境复算 |

两项局部残差都基于原输入和投影前的高精度分解。层间扰动与存回 FP32 的舍入没有进入该式。要估计新任务质量，仍需用未参与校准的输入跑完整的模型和标注评估。可以在[复现指南](fields-reproduce.md)第 8、15 节查看正式实验如何配平费用、保留三次训练和公开预测。


## 在 1.5B 源模型上验证导出

用海陆通的 CPU 重新载入种子 42 的 masked 适配器。512 条校准输入共有 29,443 个有效词元，分成 9 批，补齐后 30,844 个位置。读取权重、重新投影、保存新文件、在全新底座上重载并再次前向全部通过。可[下载数值记录](../reports/examples/lora-cpu.json.gz)，其中没有底座、适配器张量或原文。

| 核对项目 | CPU FP32 前向 |
|---|---:|
| 原适配器元素数 | 9,232,384 |
| 实际写出元素数 | 4,616,192 |
| 权重文件字节 | 18,516,048 |
| 等秩四的局部误差 | 0.71813% |
| 同一参数量、跨类分配的局部误差 | 0.31125% |

同样的校准问题，在 CPU FP32 和 A100 BF16 下，两次最优方案都分别增加 117、126、273 个低、中、高价方向，但只有 186 / 196 个投影的秩完全相同。第 13 层 Q 在 CPU 取三份，在 A100 取两份，第 7 层 Q 则相反。设备、运算精度与底层实现一同变化，此例无法给三者分别定责。正式压缩评估继续使用预先指定的 A100 路径。

在仓库目录用标准库复核文件、按原始特征值重新求解，并用第二份背包程序交叉核对。

```bash
python -S -m fieldlab.export_check --independent
```

有完整训练工作目录时，可在该目录执行下列命令生成自己的记录。源适配器、QQP 训练组、首次压缩的冻结清单和基座必须配套。不会改写原始模型或发表过的数值。

```bash
python -m fieldlab.export_check --out cache/my-first-export --parent "$RANK_SHA256"
```