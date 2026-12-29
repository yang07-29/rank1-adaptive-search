"""Post-training projection of a LoRA update. Work with a tiny core, never a dense ΔW."""

from collections import Counter, defaultdict
from math import fsum
from random import Random

import numpy as np

from .io import require

DIRECTIONS = ("weight", "response")
MODES = ("weight", "weightalloc", "response", "responsealloc")
METHODS = ("fit",) + MODES
SEEDS = (42, 137, 2026)
PARAMETERS = 4616192


def select_rows(groups):
    rng = Random(20261229)
    indices = rng.sample(range(len(groups)), 640)
    result = []
    for i, j in enumerate(indices):
        g = groups[j]
        result.append((g["query"], rng.choice(g["positive" if i % 2 == 0 else "negative"])))
    return result


def split(a, b, calibration, heldout):
    """Return a projection basis and numeric diagnostics in descending priority.

    If B = Q R and z = A x, E||Bz||² = tr(R E[zzᵀ] Rᵀ). An orthogonal projector
    in span(Q) retaining the largest k eigenvectors maximizes retained energy.
    Holdout moments are used only for diagnostics AFTER selecting the bases.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    require(
        a.ndim == b.ndim == 2
        and a.shape[0] == b.shape[1]
        and 0 < a.shape[0] <= min(a.shape[1], b.shape[0]),
        "Incompatible rank",
    )
    q, r = np.linalg.qr(b, mode="reduced")

    def core(moment):
        c = np.asarray(moment, float)
        require(
            c.shape == (len(r), len(r)) and np.isfinite(c).all() and np.allclose(c, c.T),
            "Invalid second moment",
        )
        m = r @ c @ r.T
        m = (m + m.T) * 0.5
        require(
            np.linalg.eigvalsh(m).min() >= -1e-9 * max(1.0, np.linalg.norm(m)),
            "Negative response energy",
        )
        return m

    train = {"weight": core(a @ a.T), "response": core(calibration)}
    bases = {name: np.linalg.eigh(value)[1][:, ::-1] for name, value in train.items()}
    check = core(heldout)
    evidence = {}
    factors = {}
    for key, u in bases.items():
        scaled = {}
        for label, target in [*train.items(), ("check", check)]:
            values = np.maximum(np.diag(u.T @ target @ u) * 4, 0.0)
            scaled[label] = values.tolist()
        evidence[key] = scaled
        factors[key] = (u.T @ r @ a, q @ u)
    return factors, evidence


def family(name):
    return name.rsplit(".", 1)[-1]


def schedule(energies, average=4):
    """Greedy is exact for monotone marginal values within a fixed projection family."""
    require(energies and isinstance(average, int) and average >= 1, "Invalid budget")
    result = {k: 1 for k in energies}
    groups = defaultdict(list)
    lengths = {}
    for name, row in energies.items():
        group = family(name)
        a = np.asarray(row, dtype=float)
        require(
            a.ndim == 1
            and len(a) >= average
            and np.isfinite(a).all()
            and min(a) >= 0
            and np.all(np.diff(a) <= 1e-9 * max(1.0, float(max(a)))),
            "Marginal energies must be descending",
        )
        lengths[group] = lengths.get(group, 0) + 1
        # Suppress tiny floating-point inversions for equal eigenvalues.
        priority = np.minimum.accumulate(a)
        for i in range(1, len(row)):
            groups[group].append((-float(priority[i]), name, i))
    for group, amount in lengths.items():
        for _, name, i in sorted(groups[group])[: (average - 1) * amount]:
            require(i == result[name], "Skipped a prerequisite direction")
            result[name] += 1
        require(
            sum(r for n, r in result.items() if family(n) == group) == average * amount,
            "Wrong rank spend",
        )
    return result


def make_plan(records, mode):
    require(mode in MODES and records, "Unknown projection method")
    direction = mode.removesuffix("alloc")
    energies = {k: r[direction][direction] for k, r in records.items()}
    return schedule(energies) if mode.endswith("alloc") else dict.fromkeys(records, 4)


def stats(records, mode, plan):
    direction = mode.removesuffix("alloc")
    require(plan == make_plan(records, mode), "Rank plan mismatch")
    out = {}
    for label in ("weight", "response", "check"):
        parts = [r[direction][label] for r in records.values()]
        for key, block in records.items():
            x, y = [fsum(block[name][label]) for name in DIRECTIONS]
            require(abs(x - y) < 1e-8 * max(x, y, 1.0), "Inconsistent total energy at " + key)
        denom = fsum(map(fsum, parts))
        require(denom > 0, "Missing energy")
        missed = fsum(fsum(records[k][direction][label][d:]) for k, d in plan.items())
        out[label + "_residual"] = missed / denom
    out["ranks"] = {str(r): n for r, n in sorted(Counter(plan.values()).items())}
    return out
