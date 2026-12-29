"""Enforce a single replay half-space *after* writing FP32 parameters.

No change to the original study. A proposal is a candidate parameter vector,
not a gradient or a displacement. No tensor passed to this function is modified.
"""

from math import isfinite

import torch

from .contrast_math import dot
from .io import require

REFINEMENTS = 16
EXPANSIONS = 18


@torch.no_grad()
def guard(before, adam, memory, *, refinements=REFINEMENTS, expansions=EXPANSIONS):
    """Return a feasible FP32 vector and an auditable search ledger.

    We preserve the ordinary projection if it is feasible. Otherwise search
    only on the given ray, keeping a feasible upper endpoint at all times.
    This does not solve a nearest-neighbour problem on the full FP32 lattice.
    """
    require(
        before.ndim == 1
        and before.numel() > 0
        and all(
            x.shape == before.shape
            and x.device == before.device
            and x.dtype == torch.float32
            and torch.isfinite(x).all().item()
            for x in (before, adam, memory)
        ),
        "Expected equally sized finite FP32 vectors on one device",
    )
    require(
        type(refinements) is type(expansions) is int
        and 0 <= refinements <= 48
        and 0 <= expansions <= 48,
        "Invalid search budget",
    )
    proposed = adam - before
    raw = dot(proposed, memory)
    require(isfinite(raw), "Unrepresentable proposal")
    if raw <= 0:
        return adam.clone(), dict(mode="adam", dot=raw, extra=0, scale=0.0)
    size = dot(memory, memory)
    require(isfinite(size) and size > 0, "Expected a nonzero replay direction")
    initial = raw / size

    def candidate(factor):
        if factor > torch.finfo(torch.float32).max or not isfinite(factor):
            return None, None
        params = before + proposed.add(memory, alpha=-factor)
        residual = dot(params - before, memory)
        if not isfinite(residual):
            return None, None
        return params, residual

    current, val = candidate(initial)
    if val is not None and val <= 0:
        return current, dict(mode="projection", dot=val, extra=0, scale=initial)
    if val is None:
        return before.clone(), dict(mode="fallback", dot=0.0, extra=0, scale=None)
    # The continuous residual suggests a first step; a very small one can
    # round to exactly the old scalar, so leave at least one relative FP32 ulp.
    stride = max(val / size, initial * torch.finfo(torch.float32).eps)
    lo = initial
    extra = 0
    for _ in range(expansions):
        hi = initial + stride
        candidate_hi, right = candidate(hi)
        extra += 1
        if right is None:
            break
        if right <= 0:
            for _ in range(refinements):
                middle = (lo + hi) / 2
                if not lo < middle < hi:
                    break
                probe, value = candidate(middle)
                extra += 1
                if value is None:
                    break
                if value > 0:
                    lo = middle
                else:
                    hi, candidate_hi, right = middle, probe, value
            require(
                right == dot(candidate_hi - before, memory) <= 0,
                "Returned endpoint is not feasible",
            )
            return candidate_hi, dict(mode="search", dot=right, extra=extra, scale=hi)
        stride *= 2
        lo = hi
    return before.clone(), dict(mode="fallback", dot=0.0, extra=extra, scale=None)


@torch.no_grad()
def diagnose(before, adam, memory, stored):
    """Break the actual residual into projection, addition and subtraction terms."""
    from .contrast_math import project

    u = adam - before
    raw = dot(u, memory)
    ideal = project(u, memory, displacement=True)
    reproduced = before + ideal if raw > 0 else adam
    require(torch.equal(stored, reproduced), "Does not reproduce the recorded FP32 update")
    after = stored - before
    exact_difference = stored.double() - before.double()
    projected = dot(ideal, memory)
    written = dot(after, memory)
    add = dot(exact_difference - ideal.double(), memory)
    subtract = dot(after.double() - exact_difference, memory)
    require(
        abs(written - (projected + add + subtract)) <= 1e-11 * (1 + abs(raw)),
        "Residual decomposition failed",
    )
    shadow, log = guard(before, adam, memory)
    require(dot(shadow - before, memory) == log["dot"] <= 0, "Unverified shadow step")
    change = shadow.double() - stored.double()
    log.update(
        changed=int((shadow != stored).sum().item()),
        distance=float(torch.linalg.vector_norm(change).item()),
        moved=not torch.equal(before, shadow),
    )
    return dict(
        proposal=raw,
        projected=projected,
        addition=add,
        subtraction=subtract,
        stored=written,
        intended=int((ideal != u).sum().item()),
        unchanged=int(((ideal != u) & (stored == adam)).sum().item()),
        shadow=log,
    )
