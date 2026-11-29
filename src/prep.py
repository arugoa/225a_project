"""Shared glue between train.py and main.py: split selection, PCA projection of patch
features, label remapping (for the hold-out experiment), and model (de)serialisation."""
from pathlib import Path

import numpy as np
import torch

from .config import ROOT
from .models import GMM, GMMClassifier, GaussianClassifier, LogReg, PCA

MODEL_CLASSES = {
    "lda": GaussianClassifier, "qda": GaussianClassifier, "qda_shuffled": GaussianClassifier,
    "gmm": GMMClassifier, "logreg": LogReg, "logreg_pos": LogReg, "pos_only": LogReg,
    "cls_logreg": LogReg, "shared_gmm": GMM,
}


def select(df, split, classes):
    """Row indices of `split` restricted to `classes`, and their labels re-indexed to 0..len(classes)-1."""
    cmap = {c: i for i, c in enumerate(classes)}
    m = (df["split"] == split) & df["cls"].isin(cmap)
    idx = np.where(m)[0]
    y = torch.tensor([cmap[c] for c in df["cls"].values[idx]])
    return idx, y


def project(patches, idx, pca, d, device, bs=256):
    """PCA-project patches[idx] -> float32 [len(idx), P, d] on `device`."""
    out = []
    for i in range(0, len(idx), bs):
        x = patches[idx[i:i + bs]].to(device)
        n, P, D = x.shape
        out.append(pca.transform(x.reshape(-1, D), d).reshape(n, P, d))
    return torch.cat(out)


def positions(n_images, P, device):
    return torch.arange(P, device=device).repeat(n_images)


def save_artifacts(path, meta, pca, models):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"meta": meta, "pca": pca.state(), "models": {k: m.state() for k, m in models.items()}}, path)


def load_artifacts(path, device):
    art = torch.load(path, weights_only=False)
    pca = PCA.from_state(art["pca"], device)
    models = {k: MODEL_CLASSES[k].from_state(s, device) for k, s in art["models"].items()}
    return art["meta"], pca, models
