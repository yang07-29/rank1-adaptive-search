"""Every query has unit weight regardless of the number of annotated candidates."""

import torch
import torch.nn.functional as F


def group_loss(margin, sizes, positives, kind):
    """Input in contiguous groups, positives first. Return a vector of per-query losses."""
    if not sizes or sum(sizes) != margin.numel() or margin.ndim != 1 or len(positives) != len(sizes):
        raise ValueError("Group layout does not match margins")
    if any(not 0 < p < n for n, p in zip(sizes, positives)):
        raise ValueError("Every group needs a positive and a negative")
    scores = torch.nn.utils.rnn.pad_sequence(margin.split(sizes), batch_first=True)
    col = torch.arange(scores.size(1), device=margin.device)
    count = margin.new_tensor(positives)
    length = margin.new_tensor(sizes)
    pos = col < count[:, None]
    valid = col < length[:, None]
    if kind == "point":
        per_pair = F.binary_cross_entropy_with_logits(scores, pos.float(), reduction="none")
        return (per_pair * valid).sum(1) / length
    if kind == "softmax":
        # Common multi-positive baseline: alternate positives share a unit of probability.
        log_z = torch.logsumexp(scores.masked_fill(~valid, -torch.inf), 1)
        return log_z - (scores * pos).sum(1) / count
    if kind == "masked":
        # Each positive competes with all explicit negatives but never with another positive.
        log_neg = torch.logsumexp(scores.masked_fill(~valid | pos, -torch.inf), 1)
        return (F.softplus(log_neg[:, None] - scores) * pos).sum(1) / count
    raise ValueError("Unknown objective: " + kind)
