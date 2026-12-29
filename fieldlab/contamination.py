"""Blind text audit over the three candidate pools. Save IDs and flags, never excerpts."""

import argparse
from collections import Counter
from pathlib import Path
import re

from .io import GROUPS, OUT, corpus, norm, questions, read, require, selected, write

HEADER = re.compile(
    r"^\s*(?:[>\s*#_:.-]+)?(?:(?:possible\s+)?duplicates?\s+(?:of|question)|"
    r"possible\s+duplicates?\s*[:*]|this question (?:already has|is an exact duplicate))",
    re.I,
)
LINK = re.compile(r"(?:https?://|//)(?P<host>[\w.-]+)/+(?:q|questions)/(?P<qid>[0-9]+)(?:\b|/)", re.I)
FLAGS = ("banner", "query_link", "equal_title", "body_phrase")


def banner(text):
    return bool(HEADER.match(text[:300]))


def query_links(body, g, q):
    allowed = {g + ".stackexchange.com"}
    if g == "programmers":
        allowed.add("softwareengineering.stackexchange.com")
    return any(m["host"].lower() in allowed and m["qid"] == q for m in LINK.finditer(body))


def inspect(g, q, query, title, body, header):
    query = norm(query)
    return [
        key
        for key, marked in zip(
            FLAGS,
            (
                header,
                query_links(body, g, q),
                norm(title) == query,
                len(query) >= 35 and len(query.split()) >= 6 and query in norm(body),
            ),
            strict=True,
        )
        if marked
    ]


def run(root):
    dest = root / OUT
    splits = selected(root)
    meta, table = {}, {}
    for g in GROUPS:
        titles, full = corpus(root, g)
        texts = questions(root, g)
        banners = {d for d, s in full.items() if banner(s[len(titles[d]) :])}
        sources = {p: read(dest / p / (g + ".json.gz")) for p in ("joint", "old", "pool")}
        counts = Counter()
        rows = {}
        for q in splits[g]["dev"] + splits[g]["test"]:
            ids = sorted(set().union(*(x[q]["order"] for x in sources.values())))
            require(q not in ids and 20 <= len(ids) <= 60, "Incorrect document scope")
            row = {}
            for d in ids:
                flags = inspect(g, q, texts[q], titles[d], full[d][len(titles[d]) :], d in banners)
                if flags:
                    row[d] = flags
            counts.update(set(v for flags in row.values() for v in flags))
            if row:
                rows[q] = row
        meta[g] = dict(
            documents=len(full),
            banner_documents=len(banners),
            questions=len(texts),
            flagged=len(rows),
            by_flag={k: counts[k] for k in FLAGS},
        )
        table[g] = rows
        print(g, meta[g], flush=True)
    write(dest / "release/flags.json.gz", dict(metadata=meta, rows=table))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    run(p.parse_args().root)
