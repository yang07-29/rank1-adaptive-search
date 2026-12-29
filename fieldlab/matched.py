"""Isolate changing the neighbor from merely falling back to random negatives."""

import argparse
from pathlib import Path

from .io import OUT, fingerprint, read, require, write


def counterfactual(random, mined, screened):
    require(list(random) == list(mined) == list(screened), "Different training queries")
    out = {}
    for q, r in random.items():
        m, s = mined[q], screened[q]
        require(
            len(m) == len(s) == len(r) == 3 and m[:2] == s[:2] == r[:2] and m[2] != r[2],
            "Unmatched examples",
        )
        out[q] = r if s == r else m
    return out


def prepare(root):
    folder = root / OUT / "ask"
    meta = read(folder / "mining.json")
    data = {}
    for source in ("random", "mined", "screened"):
        data[source] = read(folder / f"{source}.json.gz")
        require(fingerprint(data[source]) == meta["ids_sha256"][source], "Mining data changed")
    ids = counterfactual(**data)
    require(
        sum(ids[q] != data["screened"][q] for q in ids) == meta["switched"], "Incorrect switch count"
    )
    require(
        sum(ids[q] == data["random"][q] for q in ids) == meta["fallback"], "Incorrect fallback count"
    )
    meta["ids_sha256"]["matched"] = fingerprint(ids)
    write(folder / "matched.json.gz", ids)
    write(folder / "mining.json", meta)
    print("Paired switch-only ablation", meta["switched"], meta["fallback"], fingerprint(ids))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    prepare(p.parse_args().root)
