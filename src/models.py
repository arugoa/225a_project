"""Probabilistic models in PyTorch (run on GPU).

Every class-conditional model exposes
    loglik(Z, pos=None) -> [n, K]   log p(z | class) (up to a per-row constant for LogReg)
    log_prior                       [K]
so posterior = softmax(loglik + log_prior) for all of them. Generative models also
expose log_marginal(Z) = log sum_y p(z|y)p(y) for OOD scoring.
"""
import math

import torch
import torch.nn.functional as F

LOG2PI = math.log(2 * math.pi)


def batched(fn, Z, bs=131072):
    return torch.cat([fn(Z[i:i + bs]) for i in range(0, len(Z), bs)])


class Saveable:
    def state(self):
        return {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in self.__dict__.items()}

    @classmethod
    def from_state(cls, st, device):
        obj = cls.__new__(cls)
        for k, v in st.items():
            setattr(obj, k, v.to(device) if torch.is_tensor(v) else v)
        return obj


def class_log_prior(y, K):
    counts = torch.bincount(y, minlength=K).float()
    return torch.log(counts / counts.sum())


# --------------------------------------------------------------------------- PCA
class PCA(Saveable):
    """PCA with the full eigendecomposition kept so any d <= D can be used."""

    def fit(self, X):
        X = X.float()
        self.mean = X.mean(0)
        Xc = X - self.mean
        C = Xc.T @ Xc / (len(X) - 1)
        evals, evecs = torch.linalg.eigh(C.double())
        order = torch.argsort(evals, descending=True)
        self.eigvals = evals[order].float().clamp_min(1e-8)
        self.components = evecs[:, order].float()
        return self

    def transform(self, X, d):
        return (X.float() - self.mean) @ self.components[:, :d]

    def ppca_loglik(self, X, d):
        """Mean held-out log-likelihood under probabilistic PCA with d components."""
        D = self.mean.numel()
        y = (X.float() - self.mean) @ self.components  # coordinates in eigenbasis
        lam = self.eigvals
        sigma2 = lam[d:].mean()
        sig = (y[:, :d] ** 2 / lam[:d]).sum(1)
        res = (y[:, d:] ** 2).sum(1) / sigma2
        const = D * LOG2PI + torch.log(lam[:d]).sum() + (D - d) * torch.log(sigma2)
        return (-0.5 * (const + sig + res)).mean().item()


# --------------------------------------------------------------- Gaussian (LDA/QDA)
class GaussianClassifier(Saveable):
    def __init__(self, kind="qda", reg=1e-3):
        assert kind in ("lda", "qda")
        self.kind, self.reg = kind, reg

    def fit(self, Z, y, K):
        d = Z.shape[1]
        self.K = K
        self.log_prior = class_log_prior(y, K).to(Z.device)
        self.mu = torch.stack([Z[y == k].mean(0) for k in range(K)])
        covs = []
        for k in range(K):
            Zk = Z[y == k] - self.mu[k]
            covs.append(Zk.T @ Zk / (len(Zk) - 1))
        covs = torch.stack(covs)
        if self.kind == "lda":
            w = self.log_prior.exp()
            covs = (w[:, None, None] * covs).sum(0, keepdim=True).expand(K, d, d)
        eye = torch.eye(d, device=Z.device)
        covs = covs + self.reg * covs.diagonal(dim1=1, dim2=2).mean(1)[:, None, None] * eye
        self.L = torch.linalg.cholesky(covs)
        self.logdet = 2 * torch.log(self.L.diagonal(dim1=1, dim2=2)).sum(1)
        return self

    def loglik(self, Z, pos=None):
        def f(Zc):
            d = Zc.shape[1]
            out = []
            for k in range(self.K):
                s = torch.linalg.solve_triangular(self.L[k], (Zc - self.mu[k]).T, upper=False)
                out.append(-0.5 * ((s ** 2).sum(0) + self.logdet[k] + d * LOG2PI))
            return torch.stack(out, 1)
        return batched(f, Z, 65536)

    def log_marginal(self, Z):
        return torch.logsumexp(self.loglik(Z) + self.log_prior, 1)


# ------------------------------------------------------------------------------ GMM
class GMM(Saveable):
    """Gaussian mixture fit by EM (k-means init), diagonal or full covariance."""

    def __init__(self, k, cov="diag", reg=1e-3, iters=100, tol=1e-4, seed=0):
        self.k, self.cov_type, self.reg, self.iters, self.tol, self.seed = k, cov, reg, iters, tol, seed

    def fit(self, X):
        n, d = X.shape
        self.d = d
        self.reg_abs = self.reg * X.var(0).mean()
        g = torch.Generator(device=X.device).manual_seed(self.seed)
        mu = X[torch.randperm(n, generator=g, device=X.device)[: self.k]].clone()
        for _ in range(10):  # k-means init
            assign = torch.cdist(X, mu).argmin(1)
            for j in range(self.k):
                m = assign == j
                if m.any():
                    mu[j] = X[m].mean(0)
        resp = F.one_hot(torch.cdist(X, mu).argmin(1), self.k).float()
        prev = -float("inf")
        for _ in range(self.iters):
            self._mstep(X, resp)
            lc = self._log_comp(X)
            ll = torch.logsumexp(lc, 1)
            resp = torch.exp(lc - ll[:, None])
            cur = ll.mean().item()
            if abs(cur - prev) < self.tol:
                break
            prev = cur
        self.train_ll = cur
        return self

    def _mstep(self, X, resp):
        n, d = X.shape
        Nk = resp.sum(0) + 1e-6
        self.logw = torch.log(Nk / n + 1e-12)
        self.mu = resp.T @ X / Nk[:, None]
        if self.cov_type == "diag":
            ex2 = resp.T @ (X * X) / Nk[:, None]
            self.var = (ex2 - self.mu ** 2).clamp_min(0) + self.reg_abs
        else:
            eye = torch.eye(d, device=X.device)
            covs = []
            for j in range(self.k):
                diff = X - self.mu[j]
                covs.append((resp[:, j:j + 1] * diff).T @ diff / Nk[j] + self.reg_abs * eye)
            self.L = torch.linalg.cholesky(torch.stack(covs))

    def _log_comp(self, X):
        """[n, k] log(w_j) + log N(x | mu_j, Sigma_j)."""
        d = X.shape[1]
        if self.cov_type == "diag":
            inv = 1.0 / self.var
            maha = (X * X) @ inv.T - 2 * X @ (self.mu * inv).T + (self.mu ** 2 * inv).sum(1)
            logdet = torch.log(self.var).sum(1)
        else:
            cols = []
            for j in range(self.k):
                s = torch.linalg.solve_triangular(self.L[j], (X - self.mu[j]).T, upper=False)
                cols.append((s ** 2).sum(0))
            maha = torch.stack(cols, 1)
            logdet = 2 * torch.log(self.L.diagonal(dim1=1, dim2=2)).sum(1)
        return self.logw - 0.5 * (maha + logdet + d * LOG2PI)

    def log_prob(self, X):
        return batched(lambda c: torch.logsumexp(self._log_comp(c), 1), X, 65536)

    def responsibilities(self, X):
        return batched(lambda c: torch.softmax(self._log_comp(c), 1), X, 65536)

    def n_params(self):
        d, k = self.d, self.k
        return (k - 1) + k * d + (k * d if self.cov_type == "diag" else k * d * (d + 1) // 2)

    def bic(self, X):
        return self.n_params() * math.log(len(X)) - 2 * self.log_prob(X).sum().item()


class GMMClassifier:
    """One GMM per class; number of components chosen per class by BIC."""

    def fit(self, Z, y, K, k_grid, cov="diag", reg=1e-3, max_samples=40000, seed=0):
        self.K = K
        self.log_prior = class_log_prior(y, K).to(Z.device)
        self.gmms, self.chosen, self.bic_table = [], [], {}
        g = torch.Generator(device=Z.device).manual_seed(seed)
        for c in range(K):
            Zc = Z[y == c]
            if len(Zc) > max_samples:
                Zc = Zc[torch.randperm(len(Zc), generator=g, device=Z.device)[:max_samples]]
            fits = [GMM(k, cov, reg, seed=seed).fit(Zc) for k in k_grid]
            bics = [m.bic(Zc) for m in fits]
            best = min(range(len(fits)), key=lambda i: bics[i])
            self.gmms.append(fits[best])
            self.chosen.append(k_grid[best])
            self.bic_table[c] = dict(zip(k_grid, bics))
        return self

    def loglik(self, Z, pos=None):
        return torch.stack([g.log_prob(Z) for g in self.gmms], 1)

    def log_marginal(self, Z):
        return torch.logsumexp(self.loglik(Z) + self.log_prior, 1)

    def state(self):
        return {"gmms": [g.state() for g in self.gmms], "log_prior": self.log_prior.cpu(),
                "chosen": self.chosen, "K": self.K}

    @classmethod
    def from_state(cls, st, device):
        o = cls()
        o.gmms = [GMM.from_state(s, device) for s in st["gmms"]]
        o.log_prior, o.chosen, o.K = st["log_prior"].to(device), st["chosen"], st["K"]
        return o


# ------------------------------------------------------------- logistic regression
class LogReg(Saveable):
    """Softmax regression on standardised features, optionally plus a per-position bias
    (equivalent to concatenating a one-hot position). use_feat=False gives a position-only model.
    loglik = log-softmax - log prior, valid as a likelihood up to a constant independent of class."""

    def __init__(self, K, n_pos=0, use_feat=True, epochs=20, lr=3e-3, wd=1e-4, batch_size=16384, seed=0):
        self.K, self.n_pos, self.use_feat = K, n_pos, use_feat
        self.epochs, self.lr, self.wd, self.batch_size, self.seed = epochs, lr, wd, batch_size, seed

    def _logits(self, Z, pos):
        out = self.b.expand(len(Z), -1)
        if self.use_feat:
            out = out + ((Z - self.m) / self.s) @ self.W
        if self.n_pos:
            out = out + self.E[pos]
        return out

    def fit(self, Z, y, pos=None, val=None):
        dev, K = Z.device, self.K
        d = Z.shape[1]
        self.log_prior = class_log_prior(y, K).to(dev)
        self.m, self.s = Z.mean(0), Z.std(0) + 1e-6
        self.W = torch.zeros(d, K, device=dev, requires_grad=True)
        self.b = torch.zeros(K, device=dev, requires_grad=True)
        self.E = torch.zeros(max(self.n_pos, 1), K, device=dev, requires_grad=True)
        opt = torch.optim.Adam([self.W, self.b, self.E], lr=self.lr)
        g = torch.Generator(device=dev).manual_seed(self.seed)
        best, best_state = -1.0, None
        for _ in range(self.epochs):
            perm = torch.randperm(len(Z), generator=g, device=dev)
            for i in range(0, len(Z), self.batch_size):
                idx = perm[i:i + self.batch_size]
                p = pos[idx] if pos is not None else None
                loss = F.cross_entropy(self._logits(Z[idx], p), y[idx]) + self.wd * (self.W ** 2).sum()
                opt.zero_grad()
                loss.backward()
                opt.step()
            if val is not None:
                with torch.no_grad():
                    Zv, yv, pv = val
                    acc = (self._logits(Zv, pv).argmax(1) == yv).float().mean().item()
                if acc > best:
                    best = acc
                    best_state = [t.detach().clone() for t in (self.W, self.b, self.E)]
        if best_state is not None:
            self.W, self.b, self.E = best_state
        else:
            self.W, self.b, self.E = (t.detach() for t in (self.W, self.b, self.E))
        return self

    @torch.no_grad()
    def loglik(self, Z, pos=None):
        f = lambda i: F.log_softmax(self._logits(Z[i:i + 131072], None if pos is None else pos[i:i + 131072]), 1)
        lp = torch.cat([f(i) for i in range(0, len(Z), 131072)])
        return lp - self.log_prior


def posterior(ll, log_prior):
    return torch.softmax(ll + log_prior, -1)


def accuracy(ll, log_prior, y):
    return ((ll + log_prior).argmax(-1) == y).float().mean().item()
