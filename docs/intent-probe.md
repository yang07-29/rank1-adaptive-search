# 回到最先出错的命令

[继续训练](contrast-protocol.md)以“把命令停下来，终端留着”这次失误为起点。就算模型在独立的否定词数据集上有进步，也没有直接回答原来的问题。这里单独留下一个可复查的回归用例。写下这些问法时，原始故障和[数值敏感性](adapter-numerics.md)已知，继续训练正在进行，尚未用下面的新问法打分。

## 固定两个观察对象

沿用[第九题的十篇文档和正文](../reports/examples/session.json)。#130700 讨论中止命令，#4004 讨论关掉终端又让命令继续运行。A 问期望前者排在后者之前，B 问相反。两篇的相对顺序与十篇中的第一名分开报告。其他八篇里也可能有合适答案。候选沿用 A1 的检索结果，不重新为 B 问检索。这是人为指定的偏好检查，不能当作独立人工评测或新增八个样本。

| 组 | A · 保留终端 | B · 保留命令 |
|---|---|---|
| 1 | How do I stop a command without killing my terminal? | How can I close my terminal without killing the running command? |
| 2 | How can I stop the command and keep the terminal alive? | How can I stop the terminal and keep the command alive? |
| 3 | I want to keep the terminal running and stop the command. | I want to keep the command running and stop the terminal. |
| 4 | The terminal must stay active. Only the command should exit. | The command must stay active. Only the terminal should exit. |

第一组保留原输入和自然反问。第 2 至 4 组只把两个名词调换位置。逐篇检查完整提示的词元多重集和长度。A、B 分别前向，模型看不到配对关系。若模型只看词频，后三组中同一文档在 A、B 下分数必然一样，不能同时满足严格偏好。

## 先看原题，再看互换和批形状

按用户提问给每篇文档打分，分数取最后真实位置的 true 减 false 两个 logit。下式里正号表示排对了指定方向。

~~~text
a = s(A, #130700) − s(A, #4004)
b = s(B, #4004) − s(B, #130700)
方向差 = (a+b)/2
单篇偏好 = (a−b)/2
较弱一侧 = 方向差 − |单篇偏好| = min(a,b)
~~~

例如 A 问两篇分差为 0.4，B 问仍是 #130700 领先 0.1。按上面的定义 b 为 −0.1。方向差已有 0.15，但偏好有 0.25，B 仍然排错。平分也不算通过。分差受模型温度影响，不把跨模型的量级直接当准确率。

同一台笔记本的 BF16 主体、FP32 两行输出、原始 Qwen、父适配器和 5 种继续训练方式的全部 3 个种子，共 17 个条件。默认十篇一起打分。另外固定每批上限 5、2、1，按长度排序，短批补齐到本批最长。逐条保存每个条件下 4 组 × 2 问 × 4 种批宽 × 10 篇的分数。核对原问题基座和父适配器在四个批宽的 **80 个旧分数**，对全部适配器做身份核验。每个条件单独报告原题能否翻转、两向是否都对、四档是否都对、榜首是哪篇。保留所有种子，不挑最优。相同的帖子、重写和批宽是重复观测，不计算独立样本的显著性。

本页只做故障回访。它不参与训练、模型选择、[主比较](contrast-protocol.md)和部署选择，不更改先前登记的十份预测清单。另行登记的[写回复验](guard-protocol.md)使用新训练的三个模型，不参与这里的 17 路对照。

## 哪一步还没修好

在默认的十篇同批设置下，先看两篇之间的方向，再看另外八篇有没有超过它们。

| 问法和模型 | A 希望 130700 领先 | B 希望 4004 领先 | 两个方向都对 | A 的第一 | B 的第一 |
|---|---:|---:|:---:|---:|---:|
| 原问与反问，基座 | +0.13912 | +0.67266 | 是 | 130700 | 4004 |
| 原问与反问，原 LoRA | −0.36469 | +2.35761 | 否 | 4004 | 4004 |
| 互换 1，原 LoRA | +0.17336 | +0.40580 | 是 | 108980 | 108980 |
| 互换 2，原 LoRA | −0.05452 | +0.86782 | 否 | 4004 | 4004 |
| 互换 3，原 LoRA | −2.94406 | +2.14583 | 否 | 4004 | 4004 |

原 LoRA 对原问的两个分差平均为 +0.99646，弱侧却是负的。五种续训方式、每种三个随机种子，在十篇同批时 **15 次都未恢复原问 A 的指定相对顺序**。最接近零的是 step-2026，A 侧仍落后约 0.076。改成互换 1 后，原 LoRA 的两篇相对顺序都对了，但两份榜的第一仍是同一篇。它说明这两种检查会得出不同的结果，不能靠指定的两篇判断 #108980 的相关性。

[全部 5,440 条数值记录](../reports/examples/intent.json.gz) · [拆分计算和对照检查](../fieldlab/intent.py) · [本机评分脚本](../fieldlab/intent_inference.py)

## 复核方式

公开记录的命令只用 Python 标准库，第二条还需要 Tk。点“调换动作对象”，选互换 1，再看原 LoRA 行。分别检查“指定两篇的相对顺序”和“两问的全榜首位”。不需要下载训练文件。

~~~bash
python -S -m fieldlab.intent
python -S -m fieldlab.desktop --examples
~~~

重新做物理前向需要[便携版的基座与 Unix 语料](laptop.md)、原始读者、[继续训练](fields-reproduce.md)留下的 15 组私有适配器及其训练记录。这个脚本专门复核原设备上的故障，要求和原记录的环境与文件身份一致。跨设备复现应保留自己的原始端点，不能把新设备分数写回本次记录。运行时不加载公开测试答案。

~~~bash
python -m fieldlab.intent_inference --root "$LAPTOP" --models "$RUN/results/27-contrast/models" --output "$OUT/intent.json.gz"
~~~

[加载代码](../fieldlab/intent_inference.py)逐一核对冻结的 392 个 FP32 矩阵。先检查完整的名称、形状、类型和有限性，再复制到独占的模型实例，从设备读回逐元素比较。结束后恢复父适配器，再跑一次原来的十篇。原适配器不与基座合并。这个实现不允许在推理过程中有其他请求共享同一个正在换权重的实例。