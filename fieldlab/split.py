"""Use the 648 previously scored queries for development and reserve the remainder."""

import argparse
from pathlib import Path

from .io import GROUPS, OUT, SELECTION, digest, norm, questions, read, require, write
from cqa_setup import excluded


def partition(texts, dev, history):
    """Filter *all* dev questions first. A dev duplicate in a later forum must not leak."""
    require(set(texts) == set(dev), "Missing development forum")
    seen = set(history)
    for g, ids in dev.items():
        for q in ids:
            value = norm(texts[g][q])
            require(bool(value) and value not in seen, "Dirty dev split")
            seen.add(value)
    result = {}
    for g in sorted(texts):
        used, test, skipped = set(dev[g]), [], []
        for q, text in sorted(texts[g].items()):
            if q in used:
                continue
            value = norm(text)
            if not value or value in seen:
                skipped.append(q)
            else:
                seen.add(value)
                test.append(q)
        result[g] = dict(dev=dev[g], test=test, skipped=skipped)
    return result


def build(root):
    seen, history = excluded(root)
    old = read(SELECTION)
    require(old["history"] == history, "Changed historical data")
    texts = {g: questions(root, g) for g in GROUPS}
    dev = {g: old["groups"][g]["selected"] for g in GROUPS}
    groups = partition(texts, dev, seen)
    totals = {k: sum(len(v[k]) for v in groups.values()) for k in ("dev", "test", "skipped")}
    require(
        totals["dev"] == 648 and sum(totals.values()) == sum(map(len, texts.values())),
        "Unexpected coverage",
    )
    write(root / OUT / "split.json", dict(previous=digest(SELECTION), totals=totals, groups=groups))
    print("Queries", totals)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    build(p.parse_args().root)
