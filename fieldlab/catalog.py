"""Optional private title catalog for the offline case viewer. Never commit source data."""

import argparse
from pathlib import Path
from .io import GROUPS, OUT, corpus, questions, write

STORE = OUT / "catalog"


def build(root):
    for forum in GROUPS:
        titles, _ = corpus(root, forum)
        q = questions(root, forum)
        write(root / STORE / (forum + ".json.gz"), dict(questions=q, titles=titles))
        print(forum, len(q), len(titles), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    build(p.parse_args().root)
