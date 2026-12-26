# 加权 RRF 的跨语料验证

问题是给 BM25 和 BGE 分配不同权重，能否在相同的 100 篇候选预算下改善前十名。两路都先稳定截到前 100。对内部权重，文档得分为

\[
s(d) = \frac{2(1-w)}{60+r_{\rm BM25}(d)} + \frac{2w}{60+r_{\rm BGE}(d)}.
\]

排名从 1 开始，缺席的一项记零。乘以 2 让等权时的分数与已有 RRF 一致。两端点直接保留相应单路前 100 的原始分数和排名。权重网格固定为 0、0.25、0.5、0.75、1。平均 nDCG@10 相差不超过 1e-12 时优先靠近 0.5，再优先较小的权重。

## 实验顺序

在仓库根目录执行。假设已将两套语料的混合召回结果分别保存到 `$SCI` 和 `$FIQA`。

```bash
python scripts/weighted_rrf.py fit \
  --bm25 "$ROOT/data/runs/SciFact_default_predictions.json" --dense "$SCI/dense.json" \
  --qrels "$ROOT/data/scifact/qrels/test.tsv" --out-dir "$OUT/source"
python scripts/weighted_rrf.py apply \
  --bm25 "$ROOT/data/runs/FiQA2018_default_predictions.json" --dense "$FIQA/dense.json" \
  --weights "$OUT/source/weights.json" --out-dir "$OUT/target"
```

折分只使用查询 ID 和固定种子 42。将哈希排序后的查询轮流放入五折。每轮只用其他四折的平均 nDCG@10 选权重，预测剩下的一折。`oof.json` 按原查询顺序汇总每条查询唯一一次折外预测。`cv.json` 报告各折训练和留出指标，`per_query.csv` 保存每条查询的折号、所选权重、所有固定权重的分数和相对等权的变化。

五折诊断结束后才使用整个 SciFact 拟合一个全局权重并写入 `weights.json`。每个固定网格点无需训练，因此其全样本均值等于按样本数加权的各折留出均值。最终权重的源域拟合分数不能充当折外分数。若端点获选，结果应按单路检索解读。

目标域只读取初排、稠密检索和冻结的参数文件。保存 `transfer.json` 与 `transfer_config.json` 后，再单独以 `scripts/evaluate.py --run` 评估目标域。以等权和两条单路为对照，使用 `scripts/compare_runs.py` 查看同一批查询上的差值。

## 解释限制

SciFact 的公开测试标注在此被用作源域开发数据。折外统计属于内部诊断。既往探索若看过 FiQA 的整体表现，需说明这一点，避免将它称为从未查看的盲测集。目标域评测后继续改权重需要另留验证语料。本实验只研究初排质量，未涵盖 Rank1 重排、生成长度或线上延迟。
