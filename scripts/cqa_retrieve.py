"""Rebuild both retrievers within a single forum. No model scores or qrels."""
import argparse
import time
from pathlib import Path

from cqa_setup import BASE, FOLDER, GROUPS, file_for, require, save, selection
from evaluate import digest, read_json
from hybrid import encode, exact_search, read_texts
from live_index import BATCH, BM25, DEPTH, MAX_LENGTH, MODEL, RULES, candidates, load_encoder
from partial_rank import admission, inputs


def retrieve(root, group):
    dest = root/"results"/FOLDER
    qids = selection(dest)[group]
    corpus = file_for(root, group, "corpus.jsonl")
    questions = file_for(root, group, "queries.jsonl")
    texts = read_texts(questions, passages=False)
    docs = read_texts(corpus, passages=True)
    ids = list(docs)
    cfg = read_json(BASE/"reports/02-fiqa-hybrid/config.json")
    for name, sha in cfg["model_sha256"].items():
        require(digest(root/MODEL/name) == sha, "Different BGE model")
    path = BASE/"reports/11-pairwise/model.json"
    require(digest(path) == read_json(path.parent/"manifest.json")["model"], "Wrong admission model")
    weights = read_json(path)["retrieval_only"]["full"]["weights"]
    tok, model = load_encoder(root)
    kwargs = dict(device="cpu", max_length=MAX_LENGTH, batch_size=BATCH)
    d = encode([docs[k] for k in ids], tok, model, **kwargs)
    q = encode([texts[k] for k in qids], tok, model, query=True, **kwargs)
    dense = exact_search(qids, q, ids, d, depth=DEPTH+1, block_size=2048)
    index = BM25.build(docs.values())
    result = {}
    for qid in qids:
        sparse = index.search(ids, texts[qid], DEPTH+1)
        sparse.pop(qid, None)
        dense[qid].pop(qid, None)
        pos, evidence = candidates(sparse, dense[qid])
        require(qid not in pos, "Self retrieval")
        head = admission(list(pos), inputs(pos, evidence), weights, 10)
        result[qid] = dict(positions=pos, evidence=evidence, called=head)
    data = dict(group=group, documents=len(ids), model_sha256=cfg["model_sha256"],
                corpus_sha256=digest(corpus), rules=RULES, selection_sha256=digest(dest/"selection.json"),
                admission_sha256=digest(path), queries=result)
    save(dest/"retrieval"/(group+".json"), data)
    print(group, len(qids), "queries over", len(ids), "documents")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--index", type=int, choices=range(len(GROUPS)), required=True)
    a = p.parse_args()
    start = time.monotonic()
    retrieve(a.root, GROUPS[a.index])
    print("Seconds", round(time.monotonic()-start, 3))
