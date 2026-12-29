"""Qwen binary margins without allocating a batch × sequence × vocabulary tensor.

Right padding is safe only for a causal decoder. Select the last *real* token of
each row before projecting onto the two answer rows. The head is frozen.
"""

import time

import torch
import torch.nn.functional as F

from .io import REPO, digest, read, require
from cqa_setup import TASK

LABELS = (895, 830)  # ' false', ' true'
SOURCE_TASK = "FILL_QUERY_HERE Find another question asking the same thing."


def prompt(query, passage, *, source=False):
    task = SOURCE_TASK if source else TASK
    question = task.replace("FILL_QUERY_HERE", query)
    return (
        "Determine if the following passage is relevant to the query. "
        "Answer only with 'true' or 'false'.\n"
        f"Query: {question}\nPassage: {passage}\n"
    )


def checkpoint(root):
    config = read(REPO / "reports/06-fiqa-rrf-bf16/config.json")
    path = root / "results" / config["model"]
    from .provenance import model_record

    for name, checksum in model_record(root)["files"].items():
        require(digest(path / name) == checksum, f"Changed model file: {name}")
    return path


def load(path, device="cuda"):
    from transformers import AutoTokenizer, AutoModelForCausalLM

    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    labels = [tok.encode(" " + y, add_special_tokens=False) for y in ("false", "true")]
    require(labels == [[y] for y in LABELS], "Answer-token IDs do not match")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = (
        AutoModelForCausalLM.from_pretrained(
            path,
            local_files_only=True,
            dtype=torch.bfloat16 if device == "cuda" else torch.float32,
            attn_implementation="sdpa",
        )
        .to(device)
        .eval()
    )
    require(
        model.config.model_type == "qwen2" and model.lm_head.bias is None, "Expected a Qwen2 decoder"
    )
    return tok, model


def tokenize(tok, records, cap, *, source=False):
    """Do not cut a query, final newline or answer boundary, even at the cap."""
    rows = tok([prompt(q, d, source=source) for q, d in records], add_special_tokens=False).input_ids
    clipped = 0
    for i, row in enumerate(rows):
        if len(row) <= cap:
            continue
        q, d = records[i]
        lo, hi = 0, len(d)
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            candidate = tok.encode(prompt(q, d[:mid], source=source), add_special_tokens=False)
            if len(candidate) <= cap:
                rows[i], lo = candidate, mid
            else:
                hi = mid
        require(lo > 0 and len(rows[i]) <= cap, "Cannot fit query and any passage text")
        clipped += 1
    return rows, clipped


def collate(rows, pad, device):
    lengths = [len(r) for r in rows]
    require(lengths and min(lengths) > 0, "Empty prompt")
    width = max(lengths)
    ids = torch.tensor([r + [pad] * (width - len(r)) for r in rows], dtype=torch.long, device=device)
    return ids, torch.tensor(lengths, device=device) - 1


def margins(base, head, ids, last):
    hidden = base.model(input_ids=ids, use_cache=False).last_hidden_state
    x = hidden[torch.arange(len(ids), device=ids.device), last]
    logits = F.linear(x.float(), head)
    return logits[:, 1] - logits[:, 0]


def answer_rows(base):
    return base.lm_head.weight.detach()[list(LABELS)].float().contiguous()


@torch.no_grad()
def parity(base, head, ids, last):
    """Separate the projection's arithmetic error from the padding optimization."""
    base.eval()
    logits = base(input_ids=ids, use_cache=False).logits
    index = torch.arange(len(ids), device=ids.device)
    ref = logits[index, last][:, list(LABELS)].float()
    mask = (torch.arange(ids.size(1), device=ids.device)[None, :] <= last[:, None]).long()
    masked = (
        base(input_ids=ids, attention_mask=mask, use_cache=False)
        .logits[index, last][:, list(LABELS)]
        .float()
    )
    m = margins(base, head, ids, last)
    p = m.sigmoid()
    require(torch.isfinite(p).all().item(), "Invalid score")
    return dict(
        pairs=len(ids),
        max_abs_p_vs_full=float((p - ref.softmax(1)[:, 1]).abs().max()),
        max_abs_p_vs_masked=float((p - masked.softmax(1)[:, 1]).abs().max()),
        decisions_changed=int(((m > 0) != (masked[:, 1] > masked[:, 0])).sum()),
        full_output_elements=logits.numel(),
        projected_elements=ref.numel(),
    )


def batches(rows, token_cap, max_pairs=128):
    order = sorted(range(len(rows)), key=lambda i: (len(rows[i]), i))
    batch = []
    for i in order:
        require(0 < len(rows[i]) <= token_cap, "Token budget too small for one example")
        if batch and ((len(batch) + 1) * len(rows[i]) > token_cap or len(batch) == max_pairs):
            yield batch
            batch = []
        batch.append(i)
    if batch:
        yield batch


@torch.inference_mode()
def score(base, head, rows, pad, token_cap=12288):
    base.eval()
    device = head.device
    values = [None] * len(rows)
    padding, n_batch = 0, 0
    start = time.perf_counter()
    for indices in batches(rows, token_cap):
        ids, last = collate([rows[i] for i in indices], pad, device)
        batch = margins(base, head, ids, last)
        predictions = batch.cpu().tolist()
        for i, value in zip(indices, predictions, strict=True):
            values[i] = value
        padding += ids.numel()
        n_batch += 1
    return values, dict(
        pairs=len(values),
        tokens=sum(map(len, rows)),
        slots=padding,
        batches=n_batch,
        seconds=round(time.perf_counter() - start, 4),
    )
