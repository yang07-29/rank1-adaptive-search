"""Pure-Python attribution for a small, completely enumerated binary intervention."""

from math import comb, fsum, isclose, isfinite
from .io import require


def dimension(values):
    n = len(values).bit_length() - 1
    require(1 <= n <= 16 and len(values) == 1 << n, "Need every subset")
    require(all(isfinite(x) for x in values), "Non-finite outcome")
    return n


def differences(values):
    """Möbius transform. Each entry is the part not accounted for by its proper subsets."""
    n = dimension(values)
    result = list(values)
    for j in range(n):
        bit = 1 << j
        for k in range(len(values)):
            if k & bit:
                result[k] -= result[k ^ bit]
    return result


def attribution(values):
    n = dimension(values)
    high = (1 << n) - 1
    terms = differences(values)
    output = []
    for j in range(n):
        bit = 1 << j
        changes = [
            (values[k | bit] - values[k], k.bit_count())
            for k in range(high + 1)
            if not k & bit
        ]
        # A subset S precedes j in |S|! (n - |S| - 1)! of the n! orderings.
        phi = fsum(delta / (n * comb(n - 1, size)) for delta, size in changes)
        alternate = fsum(terms[k] / k.bit_count() for k in range(high + 1) if k & bit)
        require(
            isclose(phi, alternate, abs_tol=1e-9, rel_tol=1e-9),
            "Marginal and interaction calculations disagree",
        )
        output.append(
            dict(
                first=values[bit] - values[0],
                last=values[high] - values[high ^ bit],
                mean=phi,
                low=min(d for d, _ in changes),
                high=max(d for d, _ in changes),
                positive=sum(d > 0 for d, _ in changes),
                negative=sum(d < 0 for d, _ in changes),
            )
        )
    total = values[high] - values[0]
    require(
        isclose(
            fsum(item["mean"] for item in output), total, abs_tol=1e-9, rel_tol=1e-9
        ),
        "Efficiency failed",
    )
    return output


def rank(scores):
    require(
        len(scores) == 10 and all(isfinite(v) for v in scores), "Expected ten margins"
    )
    return sorted(range(len(scores)), key=lambda i: -scores[i])


def focus(record):
    """Pick exactly one pair before seeing intermediate interventions."""
    b = rank(record["base"])[0]
    a = next(i for i in rank(record["lora"]) if i != b)
    return a, b


def summarize(record, scores):
    require(len(scores) == 256, "Expected 256 switches")
    require(
        scores[0] == record["base"] and scores[-1] == record["lora"],
        "Different endpoints",
    )
    a, b = focus(record)
    wins = [rank(vec)[0] for vec in scores]
    values = [vec[a] - vec[b] for vec in scores]
    return dict(
        a=record["ids"][a],
        b=record["ids"][b],
        start=values[0],
        end=values[-1],
        flip=wins[0] != wins[-1],
        ahead=sum(v > 0 for v in values),
        tied=sum(v == 0 for v in values),
        top_a=wins.count(a),
        other_top=sum(w not in (a, b) for w in wins),
        factors=attribution(values),
    )
