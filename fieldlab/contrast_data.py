"""NevIR input boundary. Scoring sees independently ordered texts and never reads keyed test data."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import unicodedata

from .io import GROUPS, OUT, digest, fingerprint, require, write

DATA = Path("data/nevir")
RUN = Path("results/27-contrast")
PUBLIC = "reports/27-contrast"
REVISION = "6263585072ce3b435ed09658613553fbf4e74184"
SOURCES = {
    "train": (1536840, "1dcbee9518e8aaff719a52ebbed31e5d53687cf2", 948),
    "test": (2271154, "8ce8ee077833e6dca853be4e4c88c03c9939efb8", 1383),
}
PREVIOUS = "86125f2b2a96bc0af2f02efa50dc41cac5bceafc42de53bc08431e306f49a7cd"
DEPLOYED = "screened-42"
STUDIES = ("mean", "hard", "mix", "grad", "step")
SEEDS = (42, 137, 2026)
NAMES = ("parent",) + tuple(f"{m}-{s}" for s in SEEDS for m in STUDIES)
BATCH, REPLAY, EPOCHS = 16, 8, 2
TEMPLATE = (
    "Determine if the following passage is relevant to the query. "
    "Answer only with 'true' or 'false'.\n"
    "Query: {query} Find the passage that answers this question.\nPassage: {doc}\n"
)


def checked(data, split):
    size, oid, n = SOURCES[split]
    blob = hashlib.sha1(f"blob {size}\0".encode() + data).hexdigest()
    require(len(data) == size and blob == oid, "Wrong NevIR revision")
    require(len(data.splitlines()) == n, "Wrong line count")
    return data


def obtain(root, split):
    """Fetch one pinned, non-LFS file. No implicit downloads during training or prediction."""
    from urllib.request import urlopen

    url = f"https://huggingface.co/datasets/orionweller/NevIR/raw/{REVISION}/{split}.jsonl"
    dest = root / DATA / (split + ".jsonl")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        with urlopen(url, timeout=90) as stream:
            data = checked(stream.read(), split)
        with dest.open("xb") as out:
            out.write(data)
    checked(dest.read_bytes(), split)
    print(split, digest(dest))


def norm(x):
    return " ".join(unicodedata.normalize("NFKC", x).casefold().split())


def source(root, split):
    raw = checked((root / DATA / (split + ".jsonl")).read_bytes(), split)
    rows = []
    for line in raw.splitlines():
        r = json.loads(line)
        queries, docs = [[r[p + str(i)] for i in (1, 2)] for p in ("q", "doc")]
        require(all(isinstance(s, str) and norm(s) for s in queries + docs), "Empty text")
        rows.append((queries, docs))
    return rows


def clean(rows):
    counts, keep = Counter(), []
    for qs, ds in rows:
        reason = (
            "identical_queries"
            if norm(qs[0]) == norm(qs[1])
            else "identical_documents"
            if norm(ds[0]) == norm(ds[1])
            else "kept"
        )
        if reason == "kept":
            keep.append((qs, ds))
        counts[reason] += 1
    return keep, dict(counts)


def training(root):
    return clean(source(root, "train"))


def ordered(pair):
    """No joins on source IDs and no shared shuffle between the two lists."""
    return tuple(
        sorted(seq, key=lambda x: fingerprint([tag, x]))
        for tag, seq in zip(("questions", "passages"), pair, strict=True)
    )


def blind(root):
    dest = root / RUN / "unkeyed.json.gz"
    require(not dest.exists(), "An input slate already exists")
    rows = [ordered(row) for row in source(root, "test")]
    write(dest, rows)
    print("Blind inputs", len(rows), fingerprint(rows))


def guard(split):
    require(set(split) == set(GROUPS), "Incomplete community register")
    result = {}
    for g in GROUPS:
        ids = split[g]["test"]
        require(
            len(ids) == len(set(ids)) >= 128 and not set(ids).intersection(split[g]["dev"]),
            "Invalid held-out universe",
        )

        def priority(q):
            return hashlib.sha256(f"guard/{g}/{q}".encode()).hexdigest()

        result[g] = sorted(ids, key=priority)[:128]
    return result


def schedule(size, old, seed):
    rng = random.Random(seed)
    incoming = []
    for _ in range(EPOCHS):
        order = list(range(size))
        rng.shuffle(order)
        incoming.extend(order[i : i + BATCH] for i in range(0, size, BATCH))
    memory = rng.sample(range(old), REPLAY * len(incoming))
    return [(batch, memory[i * REPLAY : (i + 1) * REPLAY]) for i, batch in enumerate(incoming)]


def encode(tok, groups):
    texts = [TEMPLATE.format(query=q, doc=d) for qs, ds in groups for q in qs for d in ds]
    ids = tok(texts, add_special_tokens=False).input_ids
    require(
        len(ids) == len(groups) * 4 and 0 < min(map(len, ids)) <= max(map(len, ids)) <= 4096,
        "No cropping allowed for contrast pairs",
    )
    return [ids[i : i + 4] for i in range(0, len(ids), 4)]


def previous(root):
    main = root / OUT / "release"
    require(digest(main / "frozen.json") == PREVIOUS, "Different primary study")
    return main


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("fetch-train", "fetch-test", "prepare-test", "audit-train"))
    p.add_argument("--root", type=Path, default=Path("."))
    a = p.parse_args()
    if a.action.startswith("fetch-"):
        obtain(a.root, a.action.split("-")[1])
    elif a.action == "prepare-test":
        blind(a.root)
    else:
        records, summary = training(a.root)
        print(summary, "training fingerprint", fingerprint(records))
