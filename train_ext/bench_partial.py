"""Actual FP32 CPU scoring for matched pair budgets. No cached probabilities or qrels."""
import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

BASE = Path(os.environ.get("PARTIAL_REPO", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(BASE / "scripts"))
sys.path.insert(0, str(BASE / "train_ext"))
from bench_batches import padded_slots, restore, schedule
from evaluate import unique_object
from run_rank1 import atomic_json, digest, load_source, load_texts, read_json
from score_labels import prompt
from train_lora import collate, encode, label_ids

MODES = ("full", "prefix", "whole", "head")
BATCH = 2
SALT = "partial-17:"


def plans(positions, ranks, retrieval):
    """Order queries as in positions.json, preserving the original 20 document IDs."""
    if positions.keys() != ranks.keys() or len(positions) < 12 or set(ranks.values()) != set(range(1, len(ranks)+1)):
        raise ValueError("Incomplete or invalid disagreement ranks")
    sampled = sorted(positions, key=lambda q: hashlib.sha256((SALT+q).encode()).digest())[:12]
    docs = {q: list(ds) for q, ds in positions.items() if q in sampled}
    if any(len(ds) != 20 or len(set(ds)) != 20 for ds in docs.values()):
        raise ValueError("Expected 20 distinct documents")
    if retrieval.keys() != positions.keys() or any(
            set(ds) != retrieval[q].keys() or not all(math.isfinite(v) for v in retrieval[q].values())
            for q, ds in docs.items()):
        raise ValueError("Invalid retrieval-only scores")
    routed = set(sorted(sampled, key=ranks.get)[:6])
    heads = {q: sorted(ds, key=lambda d: (retrieval[q][d], d), reverse=True)[:10]
             for q, ds in docs.items()}
    return {"full": docs, "prefix": {q: ds[:10] for q, ds in docs.items()},
            "whole": {q: ds if q in routed else [] for q, ds in docs.items()}, "head": heads}


def protocol(reports):
    pos = reports/"11-pairwise/fiqa/positions.json"
    retrieval = pos.parent/"retrieval_only.json"
    cfg = reports/"06-fiqa-rrf-bf16/config.json"
    gate = reports/"13-query-gate/decisions.csv"
    manifest = read_json(reports/"11-pairwise/manifest.json")["fiqa"]
    if (digest(pos) != manifest["positions"] or digest(cfg) != manifest["config"] or
            digest(retrieval) != manifest["retrieval_only"] or
            digest(gate) != read_json(gate.parent/"evaluation.json")["decisions_sha256"]):
        raise ValueError("Candidate, scoring or gate snapshot changed")
    with gate.open(encoding="utf8", newline="") as f:
        # Read only the query ID and the pre-Qwen disagreement rank.
        ids = [(r["qid"], int(r["disagreement_rank"])) for r in csv.DictReader(f)]
    if len(ids) != len(dict(ids)):
        raise ValueError("Repeated gate query")
    layout = plans(read_json(pos), dict(ids), read_json(retrieval))
    return layout, dict(config_sha256=digest(cfg), positions_sha256=digest(pos),
                        decisions_sha256=digest(gate), retrieval_only_sha256=digest(retrieval),
                        batch=BATCH, device="cpu", dtype="float32",
                        sample=SALT, queries=list(layout["full"]), within_query_sort="ascending length",
                        mode_order="rotate full,prefix,whole,head by query index modulo 4", repeats=1)


def order(layout):
    # Rotate which policy executes first. Skipped queries receive a zero-cost record.
    for i, q in enumerate(layout["full"]):
        k = i % len(MODES)
        for mode in MODES[k:] + MODES[:k]:
            yield mode, q, layout[mode][q]


def read_rows(path):
    """Checkpoints are arrays, unlike the project's dictionary-shaped manifests."""
    rows = json.loads(path.read_text(encoding="utf8"), object_pairs_hook=unique_object)
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError("Expected a list of task records")
    return rows


def check_rows(layout, rows, expected_lengths=None, complete=False):
    tasks = list(order(layout))
    if len(rows) > len(tasks) or (complete and len(rows) != len(tasks)):
        raise ValueError("Invalid checkpoint length")
    seen = {}
    for r, (mode, q, docs) in zip(rows, tasks):
        pairs = r["pairs"]
        lengths = [pair["length"] for pair in pairs]
        if ((r["mode"], r["qid"]) != (mode, q) or [p["docid"] for p in pairs] != docs
                or any(type(n) is not int or n < 1 for n in lengths)
                or any(not 0 <= p["score"] <= 1 for p in pairs)):
            raise ValueError("Wrong pair identity, length or probability")
        for d, n in zip(docs, lengths):
            if seen.setdefault((q, d), n) != n or (expected_lengths is not None and expected_lengths[q, d] != n):
                raise ValueError("Changed prompt length")
        slots = padded_slots(lengths, schedule(lengths, BATCH, len(lengths))) if docs else 0
        if (r["scored_pairs"] != len(docs) or r["useful_tokens"] != sum(lengths) or r["padded_slots"] != slots
                or not math.isfinite(r["seconds"]) or (r["seconds"] <= 0 if docs else r["seconds"] != 0)
                or r["process_peak_rss_kib"] <= 0):
            raise ValueError("Wrong counts or timing")


def summary(layout, rows):
    check_rows(layout, rows, complete=True)
    by_mode = {}
    for mode in MODES:
        selected = [r for r in rows if r["mode"] == mode]
        totals = {key: sum(r[key] for r in selected)
                  for key in ("scored_pairs", "useful_tokens", "padded_slots", "seconds")}
        totals["active_queries"] = sum(bool(r["pairs"]) for r in selected)
        totals["pairs_s"] = totals["scored_pairs"] / totals["seconds"]
        by_mode[mode] = totals
    return dict(arms=by_mode, process_peak_rss_kib=max(r["process_peak_rss_kib"] for r in rows),
                timed_pairs=sum(r["scored_pairs"] for r in rows),
                scope="1 pass per mode. Includes sorting, padding, forward, score extraction and restore. "
                      "Excludes loading, tokenization, warmup, skipped queries and file I/O.")


def packed(tensors, pad):
    """Left pad already tokenized 1D tensors. Equivalent to collate with one dummy target."""
    import torch
    ids = torch.nn.utils.rnn.pad_sequence(tensors, batch_first=True, padding_value=pad, padding_side="left")
    gaps = ids.shape[1] - torch.tensor([len(t) for t in tensors])
    mask = (torch.arange(ids.shape[1])[None, :] >= gaps[:, None]).long()
    return {"input_ids": ids, "attention_mask": mask,
            "position_ids": (mask.cumsum(-1) - 1).clamp_min(0), "logits_to_keep": 1}


def run(root, out):
    import resource
    import torch
    import transformers

    reports = BASE / "reports"
    layout, meta = protocol(reports)
    cfg = read_json(reports/"06-fiqa-rrf-bf16/config.json")
    path = root/"results/05-standard-label/merged"
    corpus, queries = (root/"data/fiqa"/name for name in ("corpus.jsonl", "queries.jsonl"))
    for file, expected in [(corpus, cfg["corpus"]), (queries, cfg["queries"])] + [
            (path/name, sha) for name, sha in cfg["model_files"].items()]:
        if digest(file) != expected:
            raise ValueError("Input or checkpoint mismatch: " + file.name)
    meta.update(torch=str(torch.__version__), transformers=transformers.__version__,
                threads=torch.get_num_threads(), warmup_pairs_per_session=2,
                script_sha256=digest(Path(__file__)))
    out.mkdir(parents=True, exist_ok=True)
    config, ledger = out/"config.json", out/"rows.json"
    if config.exists():
        if read_json(config) != meta:
            raise ValueError("Incompatible checkpoint")
    elif ledger.exists():
        raise ValueError("Missing checkpoint config")
    else:
        atomic_json(config, meta)
    rows = read_rows(ledger) if ledger.exists() else []
    check_rows(layout, rows)
    print("CPU FP32 | restored tasks", len(rows), flush=True)

    cls, template = load_source(root/"upstream/rank1", "transformers")
    task = template("FiQA2018")
    tokens = transformers.AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.float32, local_files_only=True).to("cpu").eval()
    choices = label_ids(tokens)
    pad = tokens.pad_token_id if tokens.pad_token_id is not None else tokens.eos_token_id
    qs = load_texts(queries, set(layout["full"]))
    docs = load_texts(corpus, {d for ds in layout["full"].values() for d in ds}, True)
    inputs = {(q, d): torch.tensor(encode(tokens, prompt(cls, task, qs[q], docs[d])), dtype=torch.long)
              for q, ids in layout["full"].items() for d in ids}
    lengths = {key: len(t) for key, t in inputs.items()}
    if min(lengths.values()) < 1 or max(lengths.values()) >= min(cfg["context"], model.config.max_position_embeddings):
        raise ValueError("Refusing empty or truncated inputs")
    check_rows(layout, rows, lengths)

    def infer(batch):
        logits = model(**packed(batch, pad), use_cache=False).logits[:, -1, choices].float()
        return logits.softmax(dim=-1)[:, 1].tolist()

    with torch.inference_mode():
        warmup = list(inputs.values())[:BATCH]
        expected, _ = collate([(t.tolist(), [tokens.eos_token_id]) for t in warmup], pad, "cpu")
        actual = packed(warmup, pad)
        for key in ("input_ids", "attention_mask", "position_ids"):
            if not torch.equal(expected[key], actual[key]):
                raise ValueError("Packing mismatch")
        infer(warmup)
        for mode, q, ids in list(order(layout))[len(rows):]:
            lens = [lengths[q, d] for d in ids]
            elapsed, slots, scores = 0., 0, []
            if ids:
                start = time.perf_counter()
                batches = schedule(lens, BATCH, len(lens))
                scores = restore(len(ids), batches, (infer([inputs[q, ids[i]] for i in b]) for b in batches))
                elapsed = time.perf_counter() - start
                slots = padded_slots(lens, batches)
            rows.append(dict(mode=mode, qid=q, scored_pairs=len(scores), useful_tokens=sum(lens),
                             padded_slots=slots, seconds=elapsed,
                             process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                             pairs=[dict(docid=d, length=n, score=s) for d, n, s in zip(ids, lens, scores, strict=True)]))
            check_rows(layout, rows, lengths)
            atomic_json(ledger, rows)
            print(len(rows), mode, q, len(scores), round(elapsed, 3), flush=True)
    result = summary(layout, rows)
    result.update(rows_sha256=digest(ledger), config_sha256=digest(config))
    atomic_json(out/"summary.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=BASE.parent)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    run(args.root.resolve(), args.out or args.root/"results/16-partial-cpu")
