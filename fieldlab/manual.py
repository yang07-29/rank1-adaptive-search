"""Predict on AskUbuntu's original 20-item panels, without opening a judgment column."""

from time import perf_counter
from .ask import documents
from .decoder import score, tokenize
from .io import OUT, fingerprint, read, require, write
from .predict import CE, score_ce


def manual_scores(root, kind, view, tok, model, head):
    folder = root / OUT / "ask"
    panels = read(folder / "manual.json.gz")
    require(
        fingerprint(panels) == read(folder / "audit.json")["manual_lists_sha256"], "Manual panel drift"
    )
    start = perf_counter()
    titles, full = documents(root)
    docs = titles if view == "title" else full
    pairs = [(titles[q], docs[d]) for q, panel in panels.items() for d in panel["ids"][:10]]
    if kind in read(CE):
        logits, rows, info = score_ce(tok, model, pairs)
    else:
        rows, clipped = tokenize(tok, pairs, 4096 if view == "full" else 256)
        logits, info = score(model, head, rows, tok.pad_token_id)
        info["clipped"] = clipped
    require(len(logits) == len(rows) == 4000, "Missing AskUbuntu predictions")
    result = {q: logits[10 * i : 10 * i + 10] for i, q in enumerate(panels)}
    key = f"{view}-{kind}"
    write(folder / "scores" / (key + ".json.gz"), result)
    write(
        folder / "cost" / (key + ".json"),
        dict(**info, elapsed=perf_counter() - start, scores_sha256=fingerprint(result)),
    )
    print("Manual panel frozen", key, info, flush=True)
