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

本页只做故障回访。它不参与训练、模型选择、[主比较](contrast-protocol.md)和部署选择，也不改变之前承诺的十份预测清单。
