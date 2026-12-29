"""Choose microbatch boundaries, leaving the conditional reader's admission policy intact."""

from math import isfinite
from random import Random
from statistics import median

from .io import require

SLOTS = 12288
LIMIT = 128
MODES = ("fixed6", "decision_dp")
ARMS = tuple(f"{mode}/{schedule}" for mode in MODES for schedule in ("greedy", "cost"))


def design(n, width):
    return [1.0, n * width / 1000, n * width * width / 1_000_000]


def estimate(coefficients, n, width):
    a, b, c = coefficients
    return a + (b + c * width / 1000) * n * width / 1000


def fit(measurements):
    from scipy.optimize import nnls

    x = [design(r["pairs"], r["width"]) for r in measurements]
    y = [median(r["ms"]) for r in measurements]
    require(len(x) >= 3 and min(y) > 0, "Invalid device timings")
    coeff = nnls(x, y)[0].tolist()
    require(all(isfinite(a) and a >= 0 for a in coeff) and sum(coeff) > 0, "Invalid device model")
    return coeff


def partition(lengths, coefficients=None, *, cap=SLOTS, limit=LIMIT):
    """None recovers the original greedy protocol. Return indices into the unmodified input."""
    require(
        cap > 0 and limit > 0 and all(isinstance(k, int) and 0 < k <= cap for k in lengths),
        "Case outside per-batch budget",
    )
    order = sorted(range(len(lengths)), key=lambda i: (lengths[i], i))
    n = len(order)
    if coefficients is None:
        rows = []
        start = 0
        for i, key in enumerate(order):
            if i - start >= limit or lengths[key] * (i - start + 1) > cap:
                rows.append(order[start:i])
                start = i
        return rows + [order[start:]] if n else []
    require(
        len(coefficients) == 3 and all(x >= 0 and isfinite(x) for x in coefficients),
        "Invalid time model",
    )
    best = [(0.0, 0)] + [(float("inf"), 0)] * n
    previous = [-1] * (n + 1)
    for j in range(1, n + 1):
        width = lengths[order[j - 1]]
        for i in range(max(0, j - limit, j - cap // width), j):
            value, count = best[i]
            candidate = (value + estimate(coefficients, j - i, width), count + 1)
            if candidate < best[j]:
                best[j] = candidate
                previous[j] = i
    batches = []
    while n:
        i = previous[n]
        require(0 <= i < n, "No feasible schedule")
        batches.append(order[i:n])
        n = i
    return batches[::-1]


def inspect(lengths, batches):
    flat = [i for batch in batches for i in batch]
    require(sorted(flat) == list(range(len(lengths))), "Repeated or lost sequence")
    require(all(batch and len(batch) <= LIMIT for batch in batches), "Invalid microbatch size")
    shapes = [[len(batch), max(lengths[i] for i in batch)] for batch in batches]
    require(all(0 < n * w <= SLOTS for n, w in shapes), "Exceeded token memory cap")
    return dict(shapes=shapes, tokens=sum(lengths), slots=sum(n * w for n, w in shapes))


def sequence(group_index):
    """Four-period balanced crossover. All 12 ordered within-round transitions occur once."""
    rng = Random(42 + group_index)
    names = list(ARMS)
    rng.shuffle(names)
    rows = [[names[(j + k) % 4] for j in (0, 1, 3, 2)] for k in range(4)]
    rng.shuffle(rows)
    return rows


def execute(rows, evaluate, schedule):
    """evaluate takes a list of token sequences and returns one margin per input."""
    batches = partition([len(x) for x in rows], schedule)
    output = [None] * len(rows)
    for group in batches:
        logits = evaluate([rows[i] for i in group])
        require(len(group) == len(logits), "Wrong number of evaluated pairs")
        for i, value in zip(group, logits, strict=True):
            output[i] = float(value)
    require(all(v is not None and isfinite(v) for v in output), "Incomplete model call")
    return output, batches


def apply(engine, coefficients):
    """Create a callback for the last pass only. The caller retains control of every probe."""
    import torch
    from .decoder import collate, margins

    tok, base, head = engine.reranker

    @torch.inference_mode()
    def reader(rows):
        base.eval()

        def run(items):
            ids, last = collate(items, tok.pad_token_id, head.device)
            return margins(base, head, ids, last).cpu().tolist()

        return execute(rows, run, coefficients)

    return reader
