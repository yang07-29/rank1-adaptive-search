"""Two-stage acquisition for the independent SCIDOCS transfer. No labels in the input stage."""

import argparse
import hashlib
from pathlib import Path
from urllib.request import Request, urlopen

from .io import digest, read, require

REVISION = "490848228d0a9ca7a7244f5e77d8fe33e6df6974"
BASE = "https://huggingface.co/datasets/mteb/scidocs/resolve/" + REVISION + "/"
INPUTS = {
    "corpus.jsonl": (33025830, "5b62d7cd2378a1a53ac1363fcaad4c8332a1d3c014ad1f037e4358acf0d2c3e2"),
    "queries.jsonl": (135869, "8c23c9747fa54a4cb63bcc9720eb96f7146f83bbbf28a69084a2d7e7f02ad061"),
}
LABELS = {"qrels/test.tsv": (2543906, "6d785925f7c2adefc567c9a4d21c32801382cbe7")}
DIR = Path("data/scidocs")


def check(data, record):
    size, checksum = record
    require(len(data) == size, "Wrong SCIDOCS asset length")
    if len(checksum) == 64:
        actual = hashlib.sha256(data).hexdigest()
    else:
        # Small HF assets are ordinary Git blobs. Their public tree metadata uses Git object ids.
        actual = hashlib.sha1(f"blob {size}\0".encode() + data, usedforsecurity=False).hexdigest()
    require(actual == checksum, "SCIDOCS asset digest mismatch")
    return hashlib.sha256(data).hexdigest()


def fetch(root, *, labels=False):
    files = LABELS if labels else INPUTS
    for name, meta in files.items():
        path = root / DIR / name
        if not path.exists():
            request = Request(BASE + name, headers={"User-Agent": "rank1-transfer/1"})
            with urlopen(request, timeout=90) as response:
                data = response.read(meta[0] + 1)
            check(data, meta)
            path.parent.mkdir(exist_ok=True, parents=True)
            tmp = path.with_suffix(path.suffix + ".part")
            tmp.write_bytes(data)
            tmp.replace(path)
        print(name, check(path.read_bytes(), meta), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--labels", action="store_true", help="Only after public prediction commitment")
    p.add_argument(
        "--expected", help="Published SHA-256 of the paper transfer freeze, required for labels"
    )
    p.add_argument(
        "--folder", type=Path, help="Transfer report containing the matching frozen.json"
    )
    a = p.parse_args()
    if a.labels:
        require(a.expected and a.folder, "Give the frozen report directory and published digest")
        pin = a.folder / "frozen.json"
        require(
            digest(pin) == a.expected and read(pin)["revision"] == REVISION,
            "Incorrect transfer pin",
        )
    fetch(a.root, labels=a.labels)
