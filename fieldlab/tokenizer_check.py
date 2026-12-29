"""Inspect the Qwen warning on the exact training and scoring inputs. No judgments or GPU."""

import argparse
from pathlib import Path

from .io import GROUPS, OUT, REPO, digest, fingerprint, read, require, write

REPORT = REPO / "reports/examples/tokenizers.json"
PROBES = (" false", " true", "port 8080", "0.00042", "v2.5\n", "<think>", "</think>")


def normalized(raw):
    """Normalize serialization, with no reordering of BPE rules or vocabulary IDs."""
    model = dict(raw["model"])
    model.setdefault("ignore_merges", False)
    model["merges"] = [
        pair.split(" ") if isinstance(pair, str) else pair for pair in model["merges"]
    ]
    require(all(len(pair) == 2 for pair in model["merges"]), "Invalid BPE rule")
    return {k: v for k, v in raw.items() if k != "added_tokens"} | {"model": model}


def inventory(original, merged):
    first, second = (read(path / "tokenizer.json") for path in (original, merged))
    a, b = normalized(first), normalized(second)
    differences = [k for k in sorted(a.keys() | b.keys()) if a.get(k) != b.get(k)]
    extra = [x for x in second["added_tokens"] if x not in first["added_tokens"]]
    missing = [x for x in first["added_tokens"] if x not in second["added_tokens"]]
    configs = [read(p / "config.json") for p in (original, merged)]
    return dict(
        models=[c["model_type"] for c in configs],
        saved_versions=[c.get("transformers_version") for c in configs],
        tokenizers=[digest(path / "tokenizer.json") for path in (original, merged)],
        common_merges=len(a["model"]["merges"]) if not differences else None,
        different=differences,
        lost=missing,
        extra=extra,
    )


def compare(a, b, reference=None):
    require(len(a) == len(b) and len(a) > 0, "Unaligned inputs")
    require(reference is None or b == reference, "Default IDs differ from saved input")
    different = same_length = 0
    for x, y in zip(a, b, strict=True):
        different += int(x != y)
        same_length += int(x != y and len(x) == len(y))
    return dict(
        pairs=len(a),
        tokens=sum(map(len, b)),
        different=different,
        different_equal_length=same_length,
        reference=reference is not None,
        original=fingerprint(a),
        merged=fingerprint(b),
    )


def run(root):
    import transformers
    from transformers import AutoTokenizer

    from . import contrast_data as data, decoder, mine, predict, scholar, train
    from .io import read_texts

    orig, merged = root / "models/Qwen2.5-1.5B", decoder.checkpoint(root)
    info = inventory(orig, merged)

    def load(path, **kw):
        return AutoTokenizer.from_pretrained(path, local_files_only=True, **kw)

    tokens = [load(orig), load(merged)]
    probes = [t(list(PROBES), add_special_tokens=False).input_ids for t in tokens]
    forced = load(merged, fix_mistral_regex=True)
    probes.append(forced(list(PROBES), add_special_tokens=False).input_ids)
    ledger = {}

    def log(name, a, b, reference=None):
        ledger[name] = compare(a, b, reference)
        print(name, len(a), ledger[name]["different"], flush=True)

    training = read(root / OUT / "release/training.json")
    for name, loader, meta in [
        ("qqp", train.dataset, "masked-42"),
        ("ask", lambda r: mine.training(r, "screened"), "screened-42"),
    ]:
        rows, _ = loader(root)
        enc = [train.prepare(t, rows, source=name == "qqp") for t in tokens]
        require(
            enc[1][1]["sequences_sha256"] == training[meta]["sequences_sha256"], "Training drift"
        )
        log(name, *[[x for group, _ in p for x in group] for p, _ in enc])
    for name, source in [
        ("contrast_train", data.training(root)[0]),
        ("contrast_blind", read(root / data.RUN / "unkeyed.json.gz")),
    ]:
        log(name, *[[x for group in data.encode(t, source) for x in group] for t in tokens])
    papers = root / scholar.DIR
    queries = read_texts(papers / "queries.jsonl", passages=False)
    docs = read_texts(papers / "corpus.jsonl", passages=True)
    scores = read(root / scholar.FOLDER / "release/scores.json.gz")
    pairs = [(queries[q], docs[d]) for q, row in scores.items() for d in row["called"]]
    encoded = [scholar.tokenize(t, pairs)[0] for t in tokens]
    require(
        list(map(len, encoded[1])) == [n for r in scores.values() for n in r["lengths"]],
        "Paper lengths drift",
    )
    log("scidocs", *encoded)
    for g in GROUPS:
        calls = predict.plan(root, g, "joint")
        ref, clipped = predict.cached(root / OUT / "tokens/joint-full", g, calls)
        pairs = predict.records(root, g, calls, "full")
        rows = []
        for t in tokens:
            out = []
            for i in range(0, len(pairs), 2048):
                out.extend(decoder.tokenize(t, pairs[i : i + 2048], 4096)[0])
            rows.append(out)
        log("joint/" + g, *rows, reference=ref)
    return dict(
        source=digest(Path(__file__)),
        version=transformers.__version__,
        inventory=info,
        probe_text=list(PROBES),
        probes=probes,
        ledger=ledger,
    )


def audit(result):
    require(result["source"] == digest(Path(__file__)), "Different check code")
    ledger = result["ledger"]
    require(
        set(ledger)
        == {"joint/" + g for g in GROUPS}
        | {"qqp", "ask", "scidocs", "contrast_train", "contrast_blind"},
        "Missing task",
    )
    require(result["probe_text"] == list(PROBES) and len(result["probes"]) == 3, "Unknown probes")
    require(all(p[:2] == [[895], [830]] for p in result["probes"]), "Different answer IDs")
    for name, row in ledger.items():
        require(
            row["tokens"] >= row["pairs"] > 0
            and 0 <= row["different_equal_length"] <= row["different"] <= row["pairs"]
            and (row["original"] == row["merged"]) == (row["different"] == 0)
            and row["reference"] == name.startswith("joint/"),
            "Inconsistent record",
        )
    print("Raw inventory", result["inventory"])
    print("Original / recorded / forced", result["probes"])
    print(
        {
            k: sum(r[k] for r in ledger.values())
            for k in ("pairs", "tokens", "different", "different_equal_length")
        }
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--record-from", type=Path)
    p.add_argument("--output", type=Path, default=REPORT)
    args = p.parse_args()
    if args.record_from:
        result = run(args.record_from)
        audit(result)
        write(args.output, result)
    else:
        audit(read(args.output))
