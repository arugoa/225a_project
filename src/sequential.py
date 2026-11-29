"""Sequential posterior-threshold testing over the patches of an image.

Per-patch log-likelihoods are accumulated (naive-Bayes independence assumption) and
decoding stops once the top posterior passes a threshold tau (a multi-class SPRT-style
rule). Under independence the error should be <= 1 - tau; correlated neighbouring
patches make the posterior overconfident, so empirical error exceeds nominal.

Inputs are ll: [M, P, K] per-patch log-likelihoods, log_prior: [K], y: [M].
Patch orderings use only the model's own label-free outputs (no test labels).
"""
import torch


def order_patches(ll, log_prior, kind, seed=0):
    """Return index [M, P]: the order in which each image's patches are revealed."""
    M, P, _ = ll.shape
    if kind == "random":
        g = torch.Generator(device=ll.device).manual_seed(seed)
        return torch.rand(M, P, generator=g, device=ll.device).argsort(1)
    if kind == "entropy":  # most confident (lowest posterior entropy) patches first
        p = torch.softmax(ll + log_prior, -1)
        ent = -(p * torch.log(p + 1e-12)).sum(-1)
        return ent.argsort(1)
    raise ValueError(kind)


def reorder(ll, idx):
    return torch.gather(ll, 1, idx[:, :, None].expand(-1, -1, ll.shape[2]))


def cumulative_logpost(ll_ordered, log_prior, alpha=1.0):
    """[M, P, K] log posterior after seeing the first n patches (n = 1..P).
    alpha < 1 tempers the accumulated evidence (effective-sample-size correction)."""
    return torch.log_softmax(alpha * ll_ordered.cumsum(1) + log_prior, -1)


def accuracy_vs_n(logpost, y):
    return (logpost.argmax(-1) == y[:, None]).float().mean(0)


def nll_vs_n(logpost, y, ns):
    ns = torch.as_tensor(ns, device=logpost.device)
    return -logpost[torch.arange(len(y), device=y.device)[:, None], ns[None] - 1, y[:, None]].mean(0)


def stopping_stats(logpost, y, tau):
    """Stop at the first n whose max posterior >= tau (forced decision at P if never)."""
    M, P, _ = logpost.shape
    conf, pred = logpost.max(-1)
    hit = conf >= torch.log(torch.tensor(tau, device=logpost.device))
    resolved = hit.any(1)
    stop = torch.where(resolved, hit.float().argmax(1), torch.full_like(resolved, P - 1, dtype=torch.long))
    ar = torch.arange(M, device=y.device)
    wrong = (pred[ar, stop] != y).float()
    return {
        "tau": tau,
        "nominal_error": 1 - tau,
        "empirical_error": wrong.mean().item(),
        "error_resolved": wrong[resolved].mean().item() if resolved.any() else float("nan"),
        "mean_patches": (stop + 1).float().mean().item(),
        "frac_resolved": resolved.float().mean().item(),
        "mean_conf_at_stop": conf[ar, stop].exp().mean().item(),
    }


def fit_alpha(ll_val_ordered, log_prior, y_val, grid=None):
    """Tempering factor alpha minimising mean NLL of the accumulated posterior over n = 1,2,4,..,P."""
    P = ll_val_ordered.shape[1]
    ns = [2 ** i for i in range(int(torch.log2(torch.tensor(float(P))).item()) + 1)]
    grid = grid if grid is not None else torch.logspace(-2.5, 0.3, 40).tolist()
    best, best_nll = 1.0, float("inf")
    for a in grid:
        nll = nll_vs_n(cumulative_logpost(ll_val_ordered, log_prior, a), y_val, ns).mean().item()
        if nll < best_nll:
            best, best_nll = a, nll
    return best
