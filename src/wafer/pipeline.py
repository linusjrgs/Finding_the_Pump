"""Scores from both models and the rule that combines them into one decision per wafer."""
import numpy as np
import torch
import torch.nn as nn

from . import config
from .data import to_tensor


# ---------- autoencoder scores ----------

def gaussian_kernel(sigma=4, device=config.DEVICE):
    r = int(3 * sigma)
    a = torch.arange(-r, r + 1, dtype=torch.float32)
    g = torch.exp(-a ** 2 / (2 * sigma ** 2))
    k = g[:, None] * g[None, :]
    return (k / k.sum())[None, None].to(device)


def shrink(mask, n=4):
    """Binary erosion by n dies (min-pool written as max-pool of the negative)."""
    for _ in range(n):
        mask = -nn.functional.max_pool2d(-mask, 3, stride=1, padding=1)
    return mask


def error_map(ae, x):
    """Per-die reconstruction error, zero outside the wafer. (B, 1, 64, 64)"""
    mask, defect = x[:, 0:1], x[:, 1:2]
    logits, _ = ae(x)
    return nn.functional.binary_cross_entropy_with_logits(logits, defect, reduction="none") * mask


# ---------- metric learning ----------

@torch.no_grad()
def embed(emb, X, idx, batch_size=1024):
    emb.eval()
    return np.concatenate([emb(to_tensor(X, idx[i:i + batch_size])).cpu().numpy()
                           for i in range(0, len(idx), batch_size)])


def class_prototypes(emb, X, meta, classes, per_class=2000, seed=0):
    """Mean embedding of up to `per_class` training wafers per class, projected back onto the sphere."""
    rng = np.random.default_rng(seed)
    P = []
    for c in classes:
        idx_c = meta.index[(meta["split"] == "train") & (meta["label"] == c)].to_numpy()
        z = embed(emb, X, rng.choice(idx_c, min(per_class, len(idx_c)), replace=False)).mean(0)
        P.append(z / np.linalg.norm(z))
    return np.stack(P)


def distances(Z, P):
    """Distance of every embedding to every prototype, (N, n_classes)."""
    return np.linalg.norm(Z[:, None] - P[None], axis=2)


# ---------- both models at once ----------

@torch.no_grad()
def compute_features(ae, emb, P, X, idx, sigma=4, batch_size=1024):
    """For every wafer: smoothed max error (g), mean error on the outer ring (r), distances to prototypes (d)."""
    ae.eval(); emb.eval()
    kern = gaussian_kernel(sigma)
    Pt = torch.from_numpy(P).to(config.DEVICE)
    G, R, D = [], [], []
    for i in range(0, len(idx), batch_size):
        x = to_tensor(X, idx[i:i + batch_size])
        mask = x[:, 0:1]
        err = error_map(ae, x)
        smooth = nn.functional.conv2d(err, kern, padding=kern.shape[-1] // 2)
        ring = mask - shrink(mask)
        G.append((smooth * mask).amax(dim=(1, 2, 3)).cpu().numpy())
        R.append(((err * ring).sum(dim=(1, 2, 3)) / (ring.sum(dim=(1, 2, 3)) + 1e-8)).cpu().numpy())
        D.append(torch.cdist(emb(x), Pt).cpu().numpy())
    return np.concatenate(G), np.concatenate(R), np.concatenate(D)


def ae_score(g, r, ref):
    """Larger of the two z-scores, measured against normal validation wafers."""
    return np.maximum((g - ref["g"][0]) / ref["g"][1], (r - ref["r"][0]) / ref["r"][1])


def probabilities(d, T):
    """Softmax over negative distances with temperature T."""
    s = np.exp(-(d - d.min(1, keepdims=True)) / T)
    return s / s.sum(1, keepdims=True)


def decide(g, r, d, cfg, rule="A"):
    """One outcome per wafer: 'normal', a pattern name, 'uncertain' or 'new'.

    new        - no prototype is close enough
    normal     - closest to 'none' and the autoencoder sees nothing
    uncertain  - the two models disagree  -> goes to an engineer
    rule A     - a pattern found by metric learning is reported even if the autoencoder is quiet
    rule B     - such a wafer is marked 'uncertain' instead
    """
    flagged = ae_score(g, r, cfg["ref"]) > cfg["threshold_ae"]
    cls = d.argmin(1)
    is_new = d.min(1) > cfg["threshold_new"]
    names = np.array(cfg["classes"], dtype=object)

    out = names[cls].copy()
    if rule == "B":
        out[(cls != 0) & ~flagged] = "uncertain"
    out[(cls == 0) & flagged] = "uncertain"
    out[(cls == 0) & ~flagged] = "normal"
    out[is_new] = "new"
    return out, probabilities(d, cfg["T"]).max(1), flagged
