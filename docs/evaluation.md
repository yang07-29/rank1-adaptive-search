# 检索与重排评测协议

本工具只依赖 Python 标准库。它使用 Rank1 公开的初排文件和 BEIR 相关性标注，也能回放单独保存的模型分数。评测脚本不会发起模型调用。

## 运行方法

从仓库根目录运行。下列路径是示例，按实际数据位置替换。

```bash
RUN=data/SciFact_default_predictions.json
QRELS=data/test.tsv
SCORES=runs/rank1/scores.jsonl
POLICY=runs/router/policy.json

# 第一阶段候选覆盖与理论上限，不需要 GPU
python scripts/evaluate.py --run "$RUN" --qrels "$QRELS" \
  --top-k 100 --depths 10,20,50,100 --out-dir reports/initial

# 固定候选池，对比不同重排深度
python scripts/evaluate.py --run "$RUN" --qrels "$QRELS" \
  --scores "$SCORES" --top-k 100 --depths 10,20,50,100 --out-dir reports/depths

# 使用同一份全量分数，估计策略相对全量重排的差值
python scripts/evaluate.py --run "$RUN" --qrels "$QRELS" \
  --scores "$SCORES" --policy "$POLICY" --top-k 100 --depths 100 \
  --reference rerank@100 --bootstrap 5000 --seed 42 --out-dir reports/policy

python -m unittest discover -s tests -p test_evaluate.py -v
```

每次运行会写入 `summary.json` 和 `per_query.csv`。初次调试可追加 `--limit N`，选取初排文件原有顺序中的前 N 条查询。这个子集只用于调试。汇报时记录完整评测查询数、候选深度、模型版本和生成上限。

## 输入契约

| 参数 | 格式与约束 |
| --- | --- |
| `--run` | JSON 对象，形如 `{"q1":{"docA":3.5,"docB":3.1}}`。各查询至少包含 `--top-k` 篇文档。 |
| `--qrels` | TSV 三列，表头为 `query-id`、`corpus-id`、`score`。分数大于零视为相关。 |
| `--scores` | 每行一个 JSON 对象，形如 `{"qid":"q1","docid":"docA","score":0.75,"tokens":95,"seconds":0.05}`。同一查询与文档的组合只能出现一次。 |
| `--policy` | JSON 对象，形如 `{"q1":100,"q2":20,"q3":0}`。所有选中的查询都需要深度值。零表示跳过重排并保留原先的前 K 篇。 |

同一张分数表可回放多种深度。脚本逐条核验所有请求的查询和文档，缺分、中途停止或重复写入都会触发错误。只保存策略所需的部分分数时，省略 `--depths` 并提供 `--policy`。若要同时比较固定深度和策略，需要覆盖两者的文档并集。不能用另一种召回方法的分数替代缺失文档。

## 指标解读

- `ndcg@10` 以所有已标注相关文档确定理想排序，按线性增益和对数折扣计算。未标注的文档按零分处理。低于 10 的正深度只返回该前缀，候选不足可能降低得分。
- `mrr@10` 只计前 10 名中首篇相关文档的倒数排名。`recall@10` 和 `candidate_recall` 分别统计前 10 名和全部保留候选的召回率，按查询求平均。
- `candidate_hit_queries` 统计至少命中一篇相关文档的查询数。`oracle_ndcg@10` 假设候选内部已经按真实相关性排序，仅表示给定候选池的上限。
- `candidate_pairs` 统计输出候选总数。`planned_pairs` 统计重排预算，包括无模型分数时的模拟预算。`scored_pairs` 统计本次排序实际使用的缓存分数数量。跳过重排的查询不消耗打分预算。
- `tokens` 与 `seconds` 只汇总被选中分数对应的记录。缺少任意一项遥测时，对应系统该项报告为 `null`。按批均分的秒数可用于估算分摊开销，无法还原 P95 延迟。缓存回放下的文档对数下降也不能直接换算成线上加速比。
- `comparisons` 以同一查询上的 nDCG@10 差值为配对样本，带放回抽样，给出平均差、95% 百分位区间及胜平负。参考系统默认是初排。区间跨零时，保留效果改善方向的不确定性。

## 排序约定与复现边界

候选筛选沿用 [Rank1 固定的 MTEB 子模块](https://github.com/embeddings-benchmark/mteb/blob/22f49e2/mteb/evaluation/evaluators/model_classes.py) 的稳定降序排序，边界同分按初排文件顺序选取。计分时参考 [trec_eval 的同分处理](https://github.com/usnistgov/trec_eval/blob/main/form_res_rels.c)，同分文档按字符串 ID 降序排列。SciFact 查询 `873` 的第 10 与第 11 位同分，因此对初排 Top-100 计分和先截到 Top-10 再计分会略有差异。

在验证集拟合阈值和策略，在独立查询集上冻结后评估。若曾使用某个测试集探索路由规则，报告时将该结果注明为探索性实验，另用未参与设计的数据验证。保留同预算随机策略作为对照，并区分召回候选缺失和重排顺序不佳这两类错误。
