"""Loss and geometric intervention on an actual AdamW displacement, including momentum and decay."""

from math import log
import torch
from torch.nn import functional as F

from .contrast_data import STUDIES
from .io import require


def paired(logits, arm, temperature=0.5):
    """One outcome per four scores in row-major order. Training pairs are diagonal positives."""
    require(arm in STUDIES and temperature > 0, "Wrong paired objective")
    require(
        logits.ndim == 1 and logits.numel() and logits.numel() % 4 == 0, "Not a 2 x 2 score table"
    )
    z = logits.reshape(-1, 2, 2)
    a, b = z[:, 0, 0] - z[:, 0, 1], z[:, 1, 1] - z[:, 1, 0]
    costs = F.softplus(-torch.stack([a, b], dim=1))
    if arm == "mean":
        return costs.mean(dim=1)
    return temperature * (torch.logsumexp(costs / temperature, dim=1) - log(2))


def dot(a, b):
    # One global inner product. Layerwise projections would solve a different problem.
    return torch.dot(a.double(), b.double()).item()


def project(vec, reference, *, displacement):
    require(vec.ndim == 1 and vec.shape == reference.shape, "Mismatched projection space")
    product = dot(vec, reference)
    if product <= 0 if displacement else product >= 0:
        return vec
    scale = product / dot(reference, reference)
    return vec.add(reference, alpha=-scale)


def vector(params, *, gradients):
    return torch.cat([(p.grad if gradients else p).detach().reshape(-1) for p in params])


@torch.no_grad()
def install(params, values, *, gradients):
    parts = values.split([p.numel() for p in params])
    for p, data in zip(params, parts, strict=True):
        if gradients:
            if p.grad is None:
                p.grad = torch.empty_like(p)
            p.grad.copy_(data.view_as(p))
        else:
            p.copy_(data.view_as(p))


@torch.no_grad()
def step(params, optimizer, new, memory, arm):
    require(
        arm in STUDIES and new.shape == memory.shape and new.ndim == 1, "Invalid arm or gradient"
    )
    before = vector(params, gradients=False)
    require(
        new.shape == before.shape and torch.isfinite(memory).all().item(), "Invalid replay gradient"
    )
    raw = dot(new, memory)
    adjusted = new
    if arm == "grad":
        adjusted = project(new, memory, displacement=False)
    if arm == "mix":
        adjusted = (new + memory) * 0.5
    install(params, adjusted, gradients=True)
    norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
    optimizer.step()
    proposed = vector(params, gradients=False) - before
    drift = dot(proposed, memory)
    actual = proposed
    if arm == "step" and drift > 0:
        corrected = project(proposed, memory, displacement=True)
        install(params, before + corrected, gradients=False)
        actual = vector(params, gradients=False) - before
    g2, m2 = dot(new, new), dot(memory, memory)
    return dict(
        g_norm=g2**0.5,
        m_norm=m2**0.5,
        cosine=raw / (g2 * m2) ** 0.5 if g2 and m2 else 0.0,
        gradient_dot=raw,
        adjusted_dot=dot(adjusted, memory),
        before_clip=float(norm),
        proposed_norm=dot(proposed, proposed) ** 0.5,
        stored_norm=dot(actual, actual) ** 0.5,
        proposal=drift,
        stored=dot(actual, memory),
        correction_norm=dot(actual - proposed, actual - proposed) ** 0.5,
    )
