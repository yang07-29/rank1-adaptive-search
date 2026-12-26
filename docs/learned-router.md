# 从 SciFact 学习扩展候选池的收益，迁移到 FiQA2018

实验问题是给定相同的文档对预算，初排分数分布能否预测哪些查询值得从 20 篇扩至 100 篇。训练只需要 NumPy、初排文件和源域标注。脚本不读取目标域标注。

## 训练和冻结策略

从仓库根目录运行，替换三个示例路径。首轮固定初排方法，在两份数据上使用可比的 BM25 分数。

```bash
SRC=data/SciFact_default_predictions.json
SRC_LABELS=data/scifact/test.tsv
TGT=data/FiQA2018_default_predictions.json
OUT=reports/scifact_to_fiqa

python scripts/learned_router.py \
  --source-run "$SRC" --source-qrels "$SRC_LABELS" --source-name SciFact \
  --target-run "$TGT" --target-name FiQA2018 --out-dir "$OUT"
python -m unittest discover -s tests -p test_learned_router.py
```

默认训练目标是每条查询的候选 Recall@100 减 Recall@20。如果有源域前 100 篇的完整模型分数，在训练命令中加 `--scores runs/scifact/scores.jsonl`，改用深、浅重排后的 nDCG@10 差值。该差值可以为负值。请为两个目标使用各自的输出目录。

取初排前 100 篇的分数，按首尾分数的最大绝对值归一化。特征包括前两名分差、头部下降幅度、第 20 和第 21 名的分差、尾部下降幅度、头部均值相对第 20 名的差、尾部标准差。用源域均值和标准差标准化特征。岭回归的目标函数为平均平方误差加上 0.2 倍的系数平方和，截距无惩罚。预测值用于排序，不表示概率。

按预测增益降序向前 20% 查询分配深层预算，配额向下取整，同分按查询 ID 的文本升序处理。该批次策略的配额固定，即使预测收益为负也可能分配 100 篇。若标签恒定，模型文件中的 `constant_target` 为真，此时排序没有可解释的收益信号。

## 独立验收

将 `model.json`、`policy.json` 和 `summary.json` 归档后再使用目标数据的标注。前两份文件分别保存标准化参数与可解释系数、逐查询的深度。摘要包含版本、文件校验值、样本数与预算。`target_predictions.csv` 记录原始特征和预测收益。

```bash
python scripts/evaluate.py --run "$TGT" --qrels data/fiqa/test.tsv \
  --policy "$OUT/policy.json" --top-k 100 --depths 20,36,100 \
  --reference candidate@36 --out-dir "$OUT/coverage"
```

候选实验主要看 `candidate_recall` 和 `oracle_ndcg@10`。若有目标域真实分数，给这条评测命令追加 `--scores runs/fiqa/scores.jsonl`，将参考项改为 `rerank@36`，并使用单独的输出目录。没有打分时不能据此宣称重排效果提升。648 条查询按 20% 配额分配 129 条深层查询，需 23,280 对。固定深度 36 需 23,328 对。严格等预算时使用 [policy.py 的 balanced 对照](policy.md)。

源域标注已用于开发。默认五折诊断将每条查询放进一个验证折，标准化与拟合只用另外四折。各验证折内部单独排序并分配配额，防止不同折的分数间接引入本折标签。`oof_policy.json` 和 `oof_predictions.csv` 可用于复查。配对区间以这些分配固定为条件，不包含反复训练的不确定性。
