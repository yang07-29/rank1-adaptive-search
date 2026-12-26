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
