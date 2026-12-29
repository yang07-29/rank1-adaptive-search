"""Common IO. No test judgments are needed to build indices or score questions."""

import gzip
import hashlib
import json
import os
from pathlib import Path
import sys

REPO = Path(os.getenv("RANK1_REPO", Path(__file__).resolve().parents[1])).resolve()
sys.path.insert(0, str(REPO / "scripts"))
from cqa_setup import GROUPS, file_for, lines, norm, require  # noqa: E402, F401
from hybrid import digest, read_texts  # noqa: E402, F401

OUT = Path("results/25-fields")
SELECTION = REPO / "reports/24-cqa/selection.json"


def read(path):
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def pack(data):
    return (
        json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


def fingerprint(data):
    return hashlib.sha256(pack(data)).hexdigest()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    raw = pack(data)
    with tmp.open("wb") as stream:
        if path.suffix == ".gz":
            with gzip.GzipFile(fileobj=stream, mode="wb", compresslevel=5, filename="", mtime=0) as z:
                z.write(raw)
        else:
            stream.write(raw)
    tmp.replace(path)


def questions(root, group):
    return read_texts(file_for(root, group, "queries.jsonl"), passages=False)


def corpus(root, group):
    source = file_for(root, group, "corpus.jsonl")
    titles, full = {}, {}
    for row in lines(source):
        docid, title = str(row["_id"]), row.get("title") or ""
        require(docid not in titles, "Duplicate document")
        titles[docid] = title
        full[docid] = title + " " + row["text"]
    return titles, full


def selected(root):
    return read(root / OUT / "split.json")["groups"]
