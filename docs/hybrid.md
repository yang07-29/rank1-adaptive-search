# BGE 与 BM25 混合检索

先完成原版评测，再用同一批查询比较三种初排。脚本只读本地文件，按 Rank1 初排的查询 ID 选择测试查询，不读取相关性标签。目录结构与仓库的 `assets.json` 一致。

```bash
python scripts/hybrid.py --root "$ROOT" --out-dir "$OUT" --device cuda --save-union
for run in dense rrf; do
  python scripts/evaluate.py --run "$OUT/$run.json" \
    --qrels "$ROOT/data/scifact/qrels/test.tsv" --top-k 100 \
    --depths 10,20,50,100 --out-dir "$OUT/eval-$run"
done
python -m unittest discover -s tests -p test_hybrid.py -v
```

默认在 CPU 上运行。若需切换语料，指定 `--data-dir` 指向包含 `corpus.jsonl` 和 `queries.jsonl` 的文件夹，并用 `--run` 指定该语料的初排 JSON。`--limit 3` 只取前三条查询，仍需编码整个语料库。

按照 [BGE 模型卡](https://huggingface.co/BAAI/bge-small-en-v1.5) 的短查询检索约定，只对查询添加英文检索指令。文档使用标题、空格与正文。批量提取首个词元的最后一层表示，做 L2 归一化，再按块计算全库余弦相似度。默认批量为 64，最大长度为 512。

两路各保留前 100 篇。每篇文档在每条命中路线的贡献为 `1 / (60 + 排名)`，排名从 1 开始。按文档 ID 合并两路并求和，保留前 100 篇。BM25 同分沿用上游顺序，其余同分按字符串 ID 降序。`dense.json` 和 `rrf.json` 均为查询到文档分数表。`--save-union` 额外保存未截断的去重并集 `rrf_union.json`。`config.json` 保存参数、版本和输入输出校验值。

以相同候选深度分别报告 Recall 与 nDCG@10。重排候选改变后要补算新增文档，避免把未打分文档当作零分。只比较初排时不需要 Rank1 推理。
