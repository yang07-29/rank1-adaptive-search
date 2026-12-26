# Rank1 Adaptive Search

**给定同样的文档打分预算，哪些查询值得调用推理模型？**

基于 [Rank1](https://github.com/orionw/rank1/tree/30585c2f3166b3df03e3b8f2d496d6dc5db68a9b) 的独立复现实验。重点考察从候选召回到推理重排的质量与成本。先复核公开候选，再运行作者模型，最后比较检索与预算策略。数据、模型及脚本分开存放，仓库只保留可审计的代码、指标和实验记录。

[原版评分与断点续跑](docs/reproduction.md) · [训练集检查](reports/00-data-audit/summary.json) · [FiQA2018 初排](reports/00-fiqa-bm25/summary.json)

## 初排基线

[原始评测结果](reports/00-scifact-bm25/summary.json) · [逐查询数据](reports/00-scifact-bm25/per_query.csv) · [实验记录](docs/experiments.md) · [评测协议](docs/evaluation.md)

SciFact 测试集共 300 个查询，339 条相关性标注。使用作者发布的候选排序，nDCG@10 为 0.6870，MRR@10 为 0.6503。275 个查询在前 100 篇中至少找到一篇已标注相关文档。剩余 25 个查询仅靠重排这 100 篇无法命中。

## 从零复算

仅需 Python 3.10+ 和 curl。以下命令在仓库根目录执行，无需 GPU。下载器根据 [版本清单](assets.json) 校验内容。

```bash
export ROOT="$PWD/artifacts"
python scripts/fetch.py --root "$ROOT" scifact rank1-run-files
python scripts/evaluate.py --run "$ROOT/data/runs/SciFact_default_predictions.json" \
  --qrels "$ROOT/data/scifact/qrels/test.tsv" --depths 10,20,50,100 \
  --out-dir "$ROOT/results/00-scifact-bm25"
python -m unittest discover -s tests -v
```

## 来源

原方法与模型归属 Orion Weller 等作者，见 [Rank1 论文](https://arxiv.org/abs/2502.18418)、[上游 MIT 许可](https://github.com/orionw/rank1/blob/30585c2f3166b3df03e3b8f2d496d6dc5db68a9b/LICENSE)、[SciFact](https://huggingface.co/datasets/mteb/scifact) 和 [公开初排文件](https://huggingface.co/datasets/jhu-clsp/rank1-run-files)。复现实验的代码、评测和后续方法在本仓库单独维护。数据与模型沿用各自许可。
