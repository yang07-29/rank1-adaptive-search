"""Freeze equal-sized groups of new CQADupStack queries without reading judgments."""
import argparse
import hashlib
import json
from pathlib import Path
import unicodedata

from evaluate import digest, read_json, unique_object
from fetch import download, verified

BASE = Path(__file__).resolve().parents[1]
FOLDER = "24-cqa"
MANIFEST = BASE/"assets/cqadupstack.json"
GROUPS = tuple(sorted(read_json(MANIFEST)))
N = 54
TASK = "FILL_QUERY_HERE Find another Stack Exchange question asking the same thing."


def require(ok, message):
    if not ok:
        raise ValueError(message)


def save(path, data):
    raw = (json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)+"\n").encode()
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.is_file():
        require(path.read_bytes() == raw, "Refuse to replace different data: "+path.name)
        return
    tmp = path.with_suffix(path.suffix+".tmp")
    tmp.write_bytes(raw)
    tmp.replace(path)


def sha(text):
    return hashlib.sha256(text.encode("utf8")).hexdigest()


def norm(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def file_for(root, group, filename):
    asset = read_json(MANIFEST)[group]
    source = root/asset["target"]/filename
    entry, = [f for f in asset["files"] if f["name"] == filename]
    require(verified(source, entry), f"Missing or changed {group}/{filename}")
    return source


def lines(path):
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line, object_pairs_hook=unique_object)


def excluded(root):
    seen, history = set(), {}
    for name in ["data/fiqa/queries.jsonl", "data/scifact/queries.jsonl",
                 "results/04-data/standard/label_train.jsonl", "results/04-data/standard/label_dev.jsonl"]:
        path = root/name
        for r in lines(path):
            if name.startswith("data/"):
                value = r["text"]
            else:
                x, sep, _ = r["input"].partition("\nPassage:")
                require(sep and x.startswith("Query:"), "Malformed training query")
                value = x.removeprefix("Query:")
            seen.add(norm(value))
        history[name] = digest(path)
    return seen, history


def choose(group, questions, seen, n=N):
    ids = sorted(questions, key=lambda q: (sha("rank1-cqa-v1/"+group+"/"+q), q))
    chosen, collisions = [], 0
    for q in ids:
        value = norm(questions[q])
        if not value or value in seen:
            collisions += 1
            continue
        chosen.append(q)
        seen.add(value)
        if len(chosen) == n:
            break
    require(len(chosen) == n, "Too few unique queries")
    return chosen, collisions


def prepare(root, dest):
    seen, history = excluded(root)
    groups = {}
    for group in GROUPS:
        data = file_for(root, group, "queries.jsonl")
        rows = list(lines(data))
        texts = {str(row["_id"]): row["text"] for row in rows}
        require(len(texts) == len(rows), "Duplicate query ID")
        selected, skipped = choose(group, texts, seen)
        groups[group] = dict(available=len(texts), skipped_before_quota=skipped, selected=selected,
                             queries_sha256=digest(data))
    save(dest/"selection.json", dict(history=history, source_sha256=digest(MANIFEST),
         protocol_sha256=digest(BASE/"docs/cqa-protocol.md"), task=TASK, groups=groups))
    print("Selected", len(groups)*N, "of", sum(g["available"] for g in groups.values()),
          "queries. Skipped", sum(g["skipped_before_quota"] for g in groups.values()))


def selection(dest):
    m = read_json(dest/"selection.json")
    require(m["source_sha256"] == digest(MANIFEST) and m["task"] == TASK and
            m["protocol_sha256"] == digest(BASE/"docs/cqa-protocol.md") and
            set(m["groups"]) == set(GROUPS) and len(GROUPS) == 12, "Different selection protocol")
    for entry in m["groups"].values():
        require(len(entry["selected"]) == len(set(entry["selected"])) == N, "Bad group size")
    return {g: m["groups"][g]["selected"] for g in GROUPS}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["texts", "labels", "select"])
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--endpoint", default="https://huggingface.co")
    a = p.parse_args()
    if a.stage == "select":
        prepare(a.root, a.root/"results"/FOLDER)
    else:
        for asset in read_json(MANIFEST).values():
            for f in asset["files"]:
                if (a.stage == "labels") == f["name"].startswith("qrels/"):
                    download((a.root, a.endpoint.rstrip("/"), asset, f))
