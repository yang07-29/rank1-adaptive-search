# 固定预算下，哪些查询值得扩大候选池？

对所有查询取相同的候选数最容易实现。若初排第 1 名与第 2 名的分数很接近，可能意味着检索器难以判断哪篇文档更相关。这个实验检验能否把更多重排预算分给这部分查询。分差仅是启发式信号，不预设它一定有用。

## 复现实验

在仓库根目录执行，替换下列三个示例数据路径。候选实验不需要模型权重。模型回放需要覆盖每条查询前 100 篇文档的真实分数。

```bash
RUN=data/SciFact_default_predictions.json
QRELS=data/test.tsv
SCORES=runs/rank1/scores.jsonl
python scripts/policy.py --run "$RUN" --qrels "$QRELS" --out-dir reports/coverage
python scripts/policy.py --run "$RUN" --qrels "$QRELS" --scores "$SCORES" \
  --low-k 20 --high-k 100 --fraction 0.2 --seeds 42,43,44,45,46 \
  --bootstrap 5000 --seed 42 --out-dir reports/replay
```

脚本先根据初排确定全部策略，之后才读取标注与模型分数。默认对查询按 `(s1 - s2) / max(abs(s1), 1e-8)` 从小到大排列，分差相同按查询 ID 升序。前 20% 的查询向下取整，分配 100 篇，其余分配 20 篇。该规则对一个批次分配预算。在线逐条路由需要在独立验证集确定阈值并监控流量分布。

| 对照 | 检验的问题 |
|---|---|
| 固定 20、100 | 缩小或放开预算，效果能变化多少？ |
| 固定 36 | 同一文档对预算平均分配，效果能否追平路由？ |
| 随机分配 | 保持深度查询总数，随机指定哪些查询获得更多候选，分差信号是否有额外价值？ |

若查询数不能整除配额，固定 36 的对数可能稍高。此时脚本另给 `balanced` 对照，先平均分配每个查询的整数份额，再根据查询 ID 的 SHA-256 顺序分配余数。它与自适应策略使用完全相同的文档对数。

随机对照分两部分。多种子结果展示不同分配下的波动。另设 `random_expected`，以实际深度查询比例 p 加权每条查询的浅、深两种结果，即 (1−p) × 浅层指标 + p × 深层指标。均匀无放回抽样时每条查询进入深层的边际概率都是 p，因此可以精确计算总体平均指标的期望。配对区间以已确定的分配为条件，对查询级差值重采样，不重新拟合路由。

## 输出检查

- `policy.json` 可以直接交给 [evaluate.py](../scripts/evaluate.py) 的 `--policy` 参数，复算自适应策略。
- `assignments.json` 保存每个策略、每条查询的处理深度。解析期望没有唯一的查询分配。
- `per_query.csv` 保存各查询的相对分差、质量、候选数量和模型用量。
- `summary.json` 的 `comparisons` 一律用自适应减参考系统。先看 `same_pair_budget`，再看指标差值与 95% 区间。

没有提供模型分数时，`mode=candidate_only`。这时 nDCG@10 仍来自初排顺序，主要比较候选召回率及理想重排上限。有完整模型缓存时，`mode=rerank`，再比较 nDCG@10、Recall@10 和生成 token。两种模式都不从离线回放推断线上耗时。
