"""Check all 12 unlabelled examples. Optionally reconstruct each private Qwen input on CPU."""

import argparse
from math import isfinite
from pathlib import Path
import json
import re

from .examples import FILE, card
from .io import corpus, digest, fingerprint, read, require


def inspect(session, short):
    """Verify margin ordering and cross-check the two examples exposed in the viewer."""
    config, rows = short["config"], session["queries"]
    require(session["adapter"] == config["adapter"] and session["site"] == "unix", "Wrong system")
    require(
        len(rows) == config["runs"] == len({r["query"] for r in rows}) == 12, "Missing free query"
    )
    require(
        len({r["sha256"] for r in rows}) == len(rows)
        and all(re.fullmatch("[a-f0-9]{64}", row["sha256"]) for row in rows),
        "Bad prompt digests",
    )
    moved, positions, tokens = [], [], 0
    for i, row in enumerate(rows, 1):
        ids = row["ids"]
        require(
            len(ids) == len(set(ids)) == len(row["forward_ids"]) == len(row["tokens"]) == 10
            and set(row["forward_ids"]) == set(ids)
            and all(type(t) is int and 0 < t <= 4096 for t in row["tokens"]),
            "Expected ten common candidates",
        )
        for arm in ("base", "lora"):
            require(len(row[arm]) == len(ids) and all(isfinite(x) for x in row[arm]), "Bad margins")
        a, b = [sorted(range(len(ids)), key=lambda j: -row[k][j]) for k in ("base", "lora")]
        if a[0] != b[0]:
            moved.append(i)
        positions.append(sum(u != v for u, v in zip(a, b, strict=True)))
        tokens += sum(row["tokens"])
    require(len(moved) == config["top_changes"], "Wrong top-one change count")
    for example in short["samples"].values():
        raw = rows[example["example"] - 1]
        original, pair = card(example, config)
        require(
            example["question"] == raw["query"]
            and example["inputs_sha256"] == raw["sha256"]
            and original["orders"]["joint"][:10] == raw["ids"]
            and original["orders"]["fixed0"][:10] == raw["forward_ids"]
            and pair["allocation"]["tokens"] == raw["tokens"]
            and all(
                list(zip(raw["ids"], raw[key], strict=True))
                == [(d, pair["reader_scores"][key][d]) for d in raw["ids"]]
                for key in ("base", "lora")
            ),
            "Viewer and full record disagree",
        )
    return dict(
        queries=len(rows),
        pairs_per_arm=10 * len(rows),
        tokens_per_arm=tokens,
        changed_first=moved,
        changed_positions=positions,
    )


def check_inputs(root, session):
    """Read only the corpus and tokenizer. Compare the raw JSON tokenizer, wrapper and ID digests."""
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer
    from .decoder import LABELS, tokenize
    from .portable import DEST, MANIFEST

    folder = root / DEST
    manifest = read(FILE.parents[1] / "25-fields" / MANIFEST)
    path = folder / "tokenizer.json"
    require(digest(path) == manifest["files"][path.name], "Unexpected Qwen tokenizer")
    raw = Tokenizer.from_file(str(path))
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    require(
        [tok.encode(" " + x, add_special_tokens=False) for x in ("false", "true")]
        == [[i] for i in LABELS],
        "Answer-token IDs do not match",
    )

    class Direct:
        @staticmethod
        def encode(s, *, add_special_tokens):
            return raw.encode(s, add_special_tokens=add_special_tokens).ids

        def __call__(self, texts, *, add_special_tokens):
            from types import SimpleNamespace

            return SimpleNamespace(
                input_ids=[self.encode(t, add_special_tokens=add_special_tokens) for t in texts]
            )

    _, full = corpus(root, session["site"])
    count = 0
    for row in session["queries"]:
        order = row["forward_ids"]
        pairs = [(row["query"], full[d]) for d in order]
        encoded = tokenize(tok, pairs, 4096)
        require(encoded == tokenize(Direct(), pairs, 4096), "Tokenizer wrapper changed inputs")
        inputs = dict(zip(order, encoded[0], strict=True))
        require(
            fingerprint(list(inputs.items())) == row["sha256"]
            and [len(inputs[d]) for d in row["ids"]] == row["tokens"],
            "Input IDs do not match this session",
        )
        count += len(inputs)
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="Optional local corpus and BF16 export directory")
    args = parser.parse_args()
    session = read(FILE.with_name("session.json"))
    result = inspect(session, read(FILE))
    if args.root:
        result["reconstructed_inputs"] = check_inputs(args.root, session)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
