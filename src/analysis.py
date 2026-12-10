"""Analyses: mutual information lower bound, calibration, confusion matrix, mixture-vs-scene
alignment (NMI, ARI, KL ranking), OOD scoring, per-patch informativeness.

All functions take torch tensors (any device) and return plain Python / numpy results.
"""

import math

import numpy as np
import torch
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    roc_auc_score,
)


def mutual_information_bits(logpost, y, K):
    """Lower bound on I(X; Y) in bits: log2 K - held-out cross-entropy (valid for a balanced prior)."""
    ce_nats = -logpost[torch.arange(len(y), device=y.device), y].mean().item()
    return (math.log(K) - ce_nats) / math.log(2)


def confusion_matrix(pred, y, K):
    cm = torch.zeros(K, K, dtype=torch.long, device=y.device)
    cm.index_put_((y, pred), torch.ones_like(y), accumulate=True)
    return cm.cpu().numpy()


def reliability(post, y, n_bins=15):
    """Top-label calibration: returns (bin_conf, bin_acc, bin_count, ECE)."""
    conf, pred = post.max(-1)
    correct = (pred == y).float()
    edges = torch.linspace(0, 1, n_bins + 1, device=post.device)
    bc, ba, bn = [], [], []
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        n = m.sum().item()
        if n:
            c, a = conf[m].mean().item(), correct[m].mean().item()
            ece += n / len(y) * abs(c - a)
            bc.append(c), ba.append(a), bn.append(n)
    return np.array(bc), np.array(ba), np.array(bn), ece


def mixture_vs_scene(resp, y, K, max_n=300000, seed=0):
    """Does an unlabeled shared GMM recover scenes or reusable parts?
    resp: [n, C] responsibilities of the shared GMM; y: [n] scene label of each patch's image.
    Returns NMI, ARI, per-component class distribution, KL(p(scene|comp) || p(scene)), comp usage."""
    n, C = resp.shape
    if n > max_n:
        sel = torch.randperm(n, generator=torch.Generator().manual_seed(seed))[:max_n].to(
            resp.device
        )
        resp, y = resp[sel], y[sel]
    comp = resp.argmax(1)
    nmi = normalized_mutual_info_score(y.cpu().numpy(), comp.cpu().numpy())
    ari = adjusted_rand_score(y.cpu().numpy(), comp.cpu().numpy())
    counts = torch.zeros(C, K, device=resp.device)
    counts.index_put_((comp, y), torch.ones(len(y), device=resp.device), accumulate=True)
    usage = counts.sum(1)
    p_cls = counts / usage.clamp_min(1)[:, None]  # p(scene | component)
    p0 = counts.sum(0) / counts.sum()  # overall p(scene)
    kl = (p_cls * (torch.log(p_cls + 1e-12) - torch.log(p0 + 1e-12))).sum(1)
    kl[usage == 0] = 0
    return {
        "nmi": nmi,
        "ari": ari,
        "p_scene_given_comp": p_cls.cpu().numpy(),
        "kl": kl.cpu().numpy(),
        "usage": (usage / usage.sum()).cpu().numpy(),
        "assign": comp,
    }


def patch_entropy(post):
    """Posterior entropy in bits per patch: low = confident, high = ambiguous."""
    return -(post * torch.log2(post + 1e-12)).sum(-1)


def auroc(score_in, score_out):
    """AUROC for detecting OOD (positive = OOD) from a score where HIGHER = more in-distribution."""
    s = np.concatenate([score_in, score_out])
    lab = np.concatenate([np.zeros(len(score_in)), np.ones(len(score_out))])
    return float(roc_auc_score(lab, -s))
