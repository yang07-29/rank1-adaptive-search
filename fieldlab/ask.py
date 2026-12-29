"""Read AskUbuntu text and unjudged candidate IDs. No code here returns manual labels."""

from collections import defaultdict
import gzip
from pathlib import Path
from .io import GROUPS, OUT, corpus, digest, fingerprint, norm, questions, read, require, write
from .qqp import components

MANIFEST = Path(__file__).with_name("ask-manifest.json")
N_TRAIN = 4096


def source(root, name):
    path = root / "data/askubuntu" / name
    (spec,) = [s for s in read(MANIFEST)["files"] if s["name"] == name]
    require(digest(path) == spec["sha256"], f"Wrong AskUbuntu source: {name}")
    return path


def blind_lists(root):
    """The second TSV field is intentionally dropped before constructing records."""
    result = {}
    for name in ("dev", "test"):
        with source(root, name + ".txt").open(encoding="utf-8") as stream:
            for line in stream:
                q, _, ids, scores = line.rstrip("\r\n").split("\t")
                keys, values = ids.split(), list(map(float, scores.split()))
                require(
                    q not in result
                    and q not in keys
                    and len(keys) == len(set(keys)) == len(values) == 20,
                    "Dirty AskUbuntu list",
                )
                require(values == sorted(values, reverse=True), "Unexpected Lucene order")
                result[q] = dict(split=name, ids=keys, bm25=values)
    require(len(result) == 400, "Incomplete AskUbuntu manual cohort")
    return result


def documents(root):
    titles, full = {}, {}
    with gzip.open(source(root, "text_tokenized.txt.gz"), "rt", encoding="utf-8") as stream:
        for line in stream:
            d, title, body = line.rstrip("\r\n").split("\t")
            require(d not in titles, "Duplicate question ID")
            titles[d], full[d] = title, title + " " + body
    return titles, full


def prepare(root):
    titles, _ = documents(root)
    lists = blind_lists(root)
    reserved = set(lists) | {d for r in lists.values() for d in r["ids"]}
    require(reserved <= titles.keys(), "Missing AskUbuntu question")
    blocked = {norm(titles[d]) for d in reserved}
    cqa = set()
    for g in GROUPS:
        cqa.update(norm(x) for x in questions(root, g).values())
        cqa.update(norm(x) for x in corpus(root, g)[0].values())
    qqp = read(root / "data/qqp/groups.json.gz")
    qqp_sentences = {norm(x) for row in qqp for x in [row["query"]] + row["positive"] + row["negative"]}
    overlap = {
        part: sum(norm(titles[q]) in qqp_sentences for q, r in lists.items() if r["split"] == part)
        for part in ("dev", "test")
    }
    allowed = {
        d
        for d, title in titles.items()
        if d not in reserved and norm(title) and norm(title) not in blocked and norm(title) not in cqa
    }
    graph = defaultdict(lambda: [set(), set()])
    data = {}
    with source(root, "train_random.txt").open(encoding="utf-8") as stream:
        for line in stream:
            q, p, r = line.rstrip("\r\n").split("\t")
            for d in p.split():
                graph[q][1].add(d)
                graph[d][1].add(q)
            data[q] = (p.split(), r.split())
    cc = components(graph)
    # Also remove training links into an annotated question's connected component.
    reserved_cc = {cc.get(d, d) for d in reserved}
    allowed = {d for d in allowed if cc.get(d, d) not in reserved_cc}
    chosen, seen = {}, set()
    for q in sorted(data, key=lambda d: fingerprint(["ask-training-v1", d])):
        if q not in allowed or norm(titles[q]) in seen:
            continue
        p, r = data[q]
        good = [d for d in p if d in allowed and norm(titles[d]) != norm(titles[q])]
        if not good:
            continue
        positive = min(good, key=lambda d: fingerprint([q, d]))
        used = {norm(titles[q]), norm(titles[positive])}
        randoms = []
        for d in r:
            if d in allowed and cc.get(d, d) != cc[q] and norm(titles[d]) not in used:
                randoms.append(d)
                used.add(norm(titles[d]))
            if len(randoms) == 2:
                break
        if len(randoms) < 2:
            continue
        chosen[q] = [positive, *randoms]
        seen.add(norm(titles[q]))
        if len(chosen) == N_TRAIN:
            break
    require(len(chosen) == N_TRAIN and not (set(chosen) & reserved), "Insufficient clean anchors")
    pool = {d: cc.get(d, d) for d in sorted(allowed, reverse=True)}
    audit = dict(
        questions=len(titles),
        manual_questions=len(lists),
        reserved_ids=len(reserved),
        qqp_query_overlap=overlap,
        available=len(pool),
        training_questions=len(data),
        chosen=len(chosen),
        chosen_sha256=fingerprint(chosen),
        pool_sha256=fingerprint(pool),
        manual_lists_sha256=fingerprint(lists),
    )
    folder = root / OUT / "ask"
    write(folder / "allowed.json.gz", pool)
    write(folder / "chosen.json.gz", chosen)
    write(folder / "manual.json.gz", lists)
    write(folder / "audit.json", audit)
    print(audit, flush=True)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    prepare(p.parse_args().root)
