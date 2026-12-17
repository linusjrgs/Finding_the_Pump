"""Loss functions."""
import torch
import torch.nn as nn


def masked_bce(logits, x):
    """Reconstruction loss on the bad-die map, counted only on dies that exist on the wafer."""
    mask, defect = x[:, 0:1], x[:, 1:2]
    loss = nn.functional.binary_cross_entropy_with_logits(logits, defect, reduction="none")
    return (loss * mask).sum() / mask.sum()


def pairwise_distances(z):
    """Euclidean distance between all embeddings in a batch, (B, B). The epsilon keeps the gradient finite at 0."""
    sq = (z[:, None, :] - z[None, :, :]).pow(2).sum(-1)
    return (sq + 1e-8).sqrt()


def batch_all_triplet(z, y, margin=0.3):
    """Triplet loss over every valid (anchor, positive, negative) in the batch.

    Returns the mean loss over triplets that still violate the margin, and the fraction of such triplets.
    """
    d = pairwise_distances(z)
    same = (y[:, None] == y[None, :]).float()
    diff = 1 - same
    eye = torch.eye(len(y), device=z.device)

    t = d[:, :, None] - d[:, None, :] + margin                 # d(a,p) - d(a,n) + margin, (B, B, B)
    valid = (same - eye)[:, :, None] * diff[:, None, :]        # p same class as a (p != a), n other class
    t = torch.relu(t) * valid

    active = (t > 1e-8).float().sum()
    return t.sum() / (active + 1e-8), active / (valid.sum() + 1e-8)
