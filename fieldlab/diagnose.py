"""On the 648 previously published development questions, cross input field with prefix."""

from pathlib import Path
from statistics import fmean
import argparse

import numpy as np
from .io import GROUPS, OUT, REPO, corpus, fingerprint, questions, read, require, selected, write
from evaluate import metrics
from hybrid import encode, exact_search
from live_index import load_encoder, tokenize


def run(root):
    import torch

    folder = root / OUT
    splits = selected(root)
    labels = read(REPO / "reports/24-cqa/judgments.json")["positives"]
    tok, model = load_encoder(root)
    result, matched = {}, {}
    for g in GROUPS:
        titles, docs = corpus(root, g)
        qs = questions(root, g)
        ids = list(docs)
        dev = splits[g]["dev"]
        qvec = {
            pref: encode(
                [qs[q] for q in dev],
                tok,
                model,
                query=pref,
                batch_size=32,
                device="cpu",
                max_length=512,
            )
            for pref in (False, True)
        }
        rankings = {q: {} for q in dev}
        for field in ("title", "full"):
            base = folder / "index" / g
            info = read(base / f"bge-{field}.json")
            require(fingerprint(ids) == info["ids_sha256"], "Wrong corpus row order")
            d = torch.from_numpy(np.load(base / f"bge-{field}.npy", allow_pickle=False))
            source = read(base / f"bge-{field}.json.gz")
            for pref in qvec:
                runs = exact_search(dev, qvec[pref], ids, d, depth=101, block_size=len(ids))
                name = field + ("_prefix" if pref else "_plain")
                for q, run in runs.items():
                    top = [did for did in run if did != q][:20]
                    rankings[q][name] = top
                    if pref == (field == "full"):
                        matched[name] = matched.get(name, 0) + len(set(top) & set(list(source[q])[:20]))
        for q in dev:
            key = g + "/" + q
            rel = labels[key]
            words = set(tokenize(qs[q]))
            require(bool(words), "Empty lexical query")
            gains = {
                d: len(words.intersection(set(tokenize(docs[d])) - set(tokenize(titles[d]))))
                for d in rel
            }
            row = {k: metrics(order, rel) for k, order in rankings[q].items()}
            result[key] = dict(
                metrics=row, words=len(words), max_extra_matching_words=max(gains.values())
            )
        print(g, len(dev), flush=True)
    summary = {
        m: {
            k: fmean(r["metrics"][m][k] for r in result.values())
            for k in ("ndcg@10", "candidate_hit", "candidate_recall")
        }
        for m in ("full_prefix", "full_plain", "title_prefix", "title_plain")
    }
    changes = {}
    for r in result.values():
        a = r["metrics"]["title_prefix"]["candidate_hit"]
        b = r["metrics"]["full_prefix"]["candidate_hit"]
        changes.setdefault(str(a) + "->" + str(b), []).append(r["max_extra_matching_words"])
    transition = {
        k: dict(count=len(v), extra_query_terms=sum(n > 0 for n in v), mean_extra=fmean(v))
        for k, v in changes.items()
    }
    print(summary, transition, matched, flush=True)
    write(
        folder / "factorial.json",
        dict(summary=summary, by_hit=transition, overlap_with_gpu=matched, queries=result),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    run(p.parse_args().root)
