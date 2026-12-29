"""Out-of-task transfer with frozen fusion weights. Acquisition and scoring never parse judgments."""

import argparse
from collections import Counter
from math import exp
from pathlib import Path
from time import perf_counter

import numpy as np
from .io import (
    GROUPS,
    OUT,
    REPO,
    digest,
    fingerprint,
    norm,
    questions,
    read,
    read_texts,
    require,
    write,
)
from .learn_pool import features, order
from .pools import old_row
from .scholar_data import DIR, INPUTS, REVISION, check
from cqa_setup import excluded
from fusion import context, rank_ten
from live_search import bundle, gate
from partial_rank import inputs

FOLDER = Path("results/26-scholar")
RELEASE = REPO / "reports/26-scholar"
TASK = "FILL_QUERY_HERE Find a scientific paper that this paper may cite."
FIXED = (
    "02-fiqa-hybrid/config.json",
    "06-fiqa-rrf-bf16/config.json",
    "11-pairwise/model.json",
    "17-partial/student.json",
    "23-fusion/model.json",
)


def filter_questions(queries, exclusions):
    """Order and collision counts are independent of file order and of relevance."""
    seen = {}
    for source, values in exclusions:
        for text in values:
            seen.setdefault(norm(text), source)
    kept, skipped = {}, {}
    for q, text in sorted(queries.items()):
        key = norm(text)
        if not key or key in seen:
            skipped[q] = seen[key] if key else "empty"
        else:
            kept[q] = text
            seen[key] = "within_scidocs"
    return kept, skipped


def prepare(root):
    from .ask import documents
    from live_index import BM25
    from .index import strip_self

    folder = root / FOLDER
    for f, record in INPUTS.items():
        check((root / DIR / f).read_bytes(), record)
    raw = read_texts(root / DIR / "queries.jsonl", passages=False)
    docs = read_texts(root / DIR / "corpus.jsonl", passages=True)
    require(len(docs) == 25657 and len(raw) == 1000, "Unexpected SCIDOCS snapshot")
    history, snapshots = excluded(root)
    groups = read(root / "data/qqp/groups.json.gz")
    qqp = read(root / "data/qqp/audit.json")
    require(qqp["groups_sha256"] == fingerprint(groups), "Wrong QQP training groups")
    titles, bodies = documents(root)
    del bodies
    past = [
        ("earlier", history),
        ("cqa", (x for g in GROUPS for x in questions(root, g).values())),
        ("qqp", (t for r in groups for t in [r["query"], *r["positive"], *r["negative"]])),
        ("ask", titles.values()),
    ]
    queries, skipped = filter_questions(raw, past)
    require(len(queries) >= 2, "Not enough non-overlapping issues")
    proof = dict(
        snapshot=REVISION,
        inputs=INPUTS,
        history=snapshots,
        qqp=qqp["groups_sha256"],
        corpus=len(docs),
        original=len(raw),
        kept=list(queries),
        skipped=skipped,
        skipped_by_source=dict(Counter(skipped.values())),
        docs=fingerprint(list(docs)),
    )
    start = perf_counter()
    lexical = BM25.build(docs.values())
    ids = list(docs)
    result = {q: strip_self(q, lexical.search(ids, text, 101)) for q, text in queries.items()}
    write(folder / "sparse.json.gz", result)
    proof["sparse_sha256"] = digest(folder / "sparse.json.gz")
    proof["sparse_seconds"] = perf_counter() - start
    write(folder / "eligibility.json", proof)
    print("corpus", len(docs), "queries", len(queries), "excluded", proof["skipped_by_source"])


def format_prompt(q, doc):
    query = TASK.replace("FILL_QUERY_HERE", q)
    return (
        "Determine if the following passage is relevant to the query. "
        "Answer only with 'true' or 'false'.\n"
        f"Query: {query}\nPassage: {doc}\n"
    )


def tokenize(tok, pairs, cap=4096):
    rows = tok([format_prompt(q, d) for q, d in pairs], add_special_tokens=False).input_ids
    clipped = 0
    for i, row in enumerate(rows):
        if len(row) <= cap:
            continue
        q, doc = pairs[i]
        lo, hi = 0, len(doc)
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            ids = tok.encode(format_prompt(q, doc[:mid]), add_special_tokens=False)
            if len(ids) <= cap:
                rows[i], lo = ids, mid
            else:
                hi = mid
        require(lo and len(rows[i]) <= cap, "Query too large to keep the label boundary")
        clipped += 1
    return rows, clipped


def ranking(sparse, dense, previous, coefficients):
    require(len(dense) == 100 and len(sparse) <= 100, "Not top 100")
    row = old_row(sparse, dense, previous)
    ids, x = features([sparse, dense])
    return row, dict(
        rrf=list(row["positions"]),
        dense=list(dense)[:20],
        linear=order(ids, x @ coefficients),
        admission=row["order"],
    )


def predictions(row, logits, w, nets, fitted):
    ids = list(row["positions"])
    x = inputs(row["positions"], row["evidence"])
    chosen = row["order"][:10]
    seen = {d: 1.0 / (1.0 + exp(-float(y))) for d, y in zip(chosen, logits, strict=True)}
    methods = rank_ten(ids, x, chosen, seen, w, nets, fitted)
    z = (context(x) - fitted["mean"]) / fitted["scale"]
    return dict(
        rankings={k: methods[k][0] for k in ("anchor", "context", "static")},
        weights={k: methods[k][1] for k in ("context", "static")},
        clipped=int(np.count_nonzero(abs(z) > 4)),
        z=z.tolist(),
    )


def sources():
    folder = Path(__file__).parent
    scripts = (
        "fusion",
        "partial_rank",
        "live_search",
        "live_index",
        "hybrid",
        "pairwise_rank",
        "cqa_setup",
    )
    local = (
        "scholar",
        "scholar_data",
        "pools",
        "learn_pool",
        "decoder",
        "index",
        "io",
        "ask",
        "predict",
        "provenance",
    )
    return {
        **{f"fieldlab/{k}.py": digest(folder / (k + ".py")) for k in local},
        **{f"scripts/{k}.py": digest(REPO / "scripts" / (k + ".py")) for k in scripts},
        **{"reports/" + k: digest(REPO / "reports" / k) for k in FIXED},
    }


def score_run(root):
    import torch
    from .decoder import score
    from .predict import qwen
    from .index import dense_model, strip_self
    from hybrid import encode, exact_search

    path = root / FOLDER
    release = path / "release"
    proof = read(path / "eligibility.json")
    require(proof["sparse_sha256"] == digest(path / "sparse.json.gz"), "Wrong sparse run")
    for name, record in INPUTS.items():
        check((root / DIR / name).read_bytes(), record)
    sparse = read(path / "sparse.json.gz")
    raw = read_texts(root / DIR / "queries.jsonl", passages=False)
    docs = read_texts(root / DIR / "corpus.jsonl", passages=True)
    keys = proof["kept"]
    require(
        list(sparse) == keys
        and len(set(keys)) == len(keys)
        and set(raw) == set(keys).union(proof["skipped"])
        and len(raw) == len(keys) + len(proof["skipped"])
        and fingerprint(list(docs)) == proof["docs"],
        "Unexpected query or corpus alignment",
    )
    started = perf_counter()
    tok, model = dense_model(root)
    opts = dict(batch_size=96, max_length=512, device="cuda")
    d = encode(list(docs.values()), tok, model, **opts)
    x = encode([raw[k] for k in keys], tok, model, query=True, **opts)
    runs = exact_search(keys, x.cuda(), list(docs), d.cuda(), depth=101, block_size=len(docs))
    dense = {k: strip_self(k, runs[k]) for k in keys}
    del tok, model, d, x, runs
    torch.cuda.empty_cache()
    dense_seconds = perf_counter() - started
    joint = root / OUT / "joint/dev.json"
    learner = read(joint)
    require(learner["best"] == "linear_full", "Expected frozen full-text retrieval")
    coef = learner["final"]["linear_full"]["weights"]
    weights, previous, nets = bundle(REPO / "reports")
    fitted = gate(REPO / "reports")
    plans = {k: ranking(sparse[k], dense[k], previous, coef) for k in keys}
    pairs = [(raw[k], docs[d]) for k in keys for d in plans[k][0]["order"][:10]]
    print("Dense seconds", round(dense_seconds, 3), "planned calls", len(pairs), flush=True)
    tok, model, head = qwen(root, "base")
    rows, clipped = tokenize(tok, pairs)
    logits, bill = score(model, head, rows, tok.pad_token_id)
    require(len(logits) == bill["pairs"] == 10 * len(keys), "Unequal Qwen bill")
    bill.update(truncated=clipped, gpu=torch.cuda.get_device_name(), dtype=str(model.dtype))
    print("Physical bill", bill, flush=True)
    model_id = digest(root / "results" / read(REPO / "reports" / FIXED[1])["model"] / "config.json")
    evidence = {}
    for i, k in enumerate(keys):
        plan, orders = plans[k]
        section = slice(10 * i, 10 * (i + 1))
        values = logits[section]
        evidence[k] = dict(
            sparse=sparse[k],
            dense=dense[k],
            orders=orders,
            called=plan["order"][:10],
            margins=values,
            lengths=list(map(len, rows[section])),
            **predictions(plan, values, weights, nets, fitted),
        )
    files = {
        "eligibility.json": proof,
        "scores.json.gz": evidence,
        "cost.json": dict(task=TASK, dense_seconds=dense_seconds, qwen=bill, checkpoint=model_id),
    }
    for name, data in files.items():
        write(release / name, data)
    pin = release / "frozen.json"
    write(
        pin,
        dict(
            topic="scidocs",
            revision=REVISION,
            primary=["context", "static"],
            count=len(keys),
            sources=sources(),
            learner=digest(joint),
            files={f: digest(release / f) for f in files},
            predictions=fingerprint(evidence),
        ),
    )
    print("Frozen SCIDOCS", digest(pin), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["prepare", "score"])
    p.add_argument("--root", type=Path, default=Path("."))
    a = p.parse_args()
    (prepare if a.stage == "prepare" else score_run)(a.root)
