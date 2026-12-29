"""Form question-level groups from the GLUE/QQP training split only, offline.

Run on the machine with pyarrow and copies of the CQA text files. The output
contains dataset text: keep it private and publish only the audit dictionary.
"""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from .io import GROUPS, digest, file_for, fingerprint, lines, norm, questions, require, write

SOURCE = "https://huggingface.co/datasets/nyu-mll/glue/resolve/main/qqp/train-00000-of-00001.parquet"
SHA256 = "4d6f02e643f7c36e9a4f7d4971a5ee9bd74063a319452fe6c87850c739774cd7"


def forbidden(root):
    # Compare to candidate titles as well as questions. Never open a qrels file.
    block = set()
    for group in GROUPS:
        block.update(map(norm, questions(root, group).values()))
        block.update(norm(r.get("title") or "") for r in lines(file_for(root, group, "corpus.jsonl")))
    return block


def components(graph):
    """Positive reachability is a veto on negatives, never a source of new labels."""
    component = {}
    for key in sorted(graph):
        if key in component:
            continue
        stack = [key]
        component[key] = key
        while stack:
            for other in graph[stack.pop()][1]:
                if other not in component:
                    component[other] = key
                    stack.append(other)
    return component


def build(records, block, min_neg=2, max_neg=4, max_pos=2):
    require(0 < min_neg <= max_neg and max_pos > 0, "Invalid group limits")
    counts = Counter()
    text, edges = {}, {}
    for s, t, label in records:
        require(label in (0, 1), "Not a training label")
        counts["input"] += 1
        a, b = norm(s or ""), norm(t or "")
        if not a or not b or a == b:
            counts["empty_or_self"] += 1
            continue
        if a in block or b in block:
            counts["blocked"] += 1
            continue
        for name, raw in ((a, s), (b, t)):
            text[name] = min(text.get(name, raw), raw)
        pair = tuple(sorted((a, b)))
        edges[pair] = edges.get(pair, 0) | (1 << label)
    counts["unique_edges"] = len(edges)
    graph = defaultdict(lambda: [set(), set()])
    for (a, b), mask in edges.items():
        if mask == 3:
            counts["direct_conflict"] += 1
            continue
        graph[a][mask - 1].add(b)
        graph[b][mask - 1].add(a)
    component = components(graph)
    counts["components"] = len(set(component.values()))
    counts["nodes"] = len(component)
    groups = []
    for a in sorted(graph):
        neg, pos = graph[a]
        clean = [b for b in neg if component[b] != component[a]]
        counts["same_component_negative"] += sum(a < b for b in neg if component[b] == component[a])
        if not pos or len(clean) < min_neg:
            continue
        # Prefer explicit negatives with lexical overlap. No pseudo-negatives.
        words = set(a.split())

        def overlap(b):
            other = set(b.split())
            return -len(words & other) / len(words | other), b

        positive = sorted(pos, key=overlap)[-max_pos:]
        negative = sorted(clean, key=overlap)[:max_neg]
        counts["positive_pairs"] += len(positive)
        counts["negative_pairs"] += len(negative)
        counts["multiple_positives"] += len(positive) > 1
        keys = [a] + positive + negative
        groups.append(
            dict(
                query=text[a],
                positive=[text[b] for b in positive],
                negative=[text[b] for b in negative],
                components=[fingerprint(component[b]) for b in keys],
            )
        )
    counts["groups"] = len(groups)
    return groups, dict(sorted(counts.items()))


def prepare(path, root, output):
    import pyarrow.parquet as pq

    require(digest(path) == SHA256, "Unexpected QQP training file")
    table = pq.read_table(path, columns=["question1", "question2", "label"])
    rows = zip(*(t.to_pylist() for t in table.columns), strict=True)
    data, audit = build(rows, forbidden(root))
    require(audit["input"] == 363846 and len(data) > 6000, "Wrong input")
    write(output / "groups.json.gz", data)
    report = dict(
        source=SOURCE,
        sha256=SHA256,
        groups_sha256=fingerprint(data),
        counts=audit,
        min_neg=2,
        max_neg=4,
        max_pos=2,
    )
    write(output / "audit.json", report)
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parquet", type=Path)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--out", type=Path, default=Path("data/qqp"))
    a = p.parse_args()
    prepare(a.parquet, a.root, a.out)
