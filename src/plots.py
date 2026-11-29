"""All figures. Every function takes plain numpy data and saves a PNG to `path`."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from .config import ROOT


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_acc_vs_n(curves, K, path):
    """curves: {label: array[P]} accuracy after n = 1..P patches."""
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, c in curves.items():
        ax.plot(np.arange(1, len(c) + 1), c, label=name)
    ax.axhline(1 / K, color="gray", ls=":", label=f"chance (1/{K})")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("number of patches")
    ax.set_ylabel("image accuracy")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    return _save(fig, path)


def plot_confusion(cm, classes, path, title=""):
    cmn = cm / cm.sum(1, keepdims=True).clip(1)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), classes, rotation=90, fontsize=7)
    ax.set_yticks(range(len(classes)), classes, fontsize=7)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    fig.colorbar(im, fraction=0.046)
    return _save(fig, path)


def plot_heatmaps(rel_paths, maps, titles, path, size=256):
    """Overlay per-patch posterior-of-true-class maps ([g, g]) on their images."""
    n = len(rel_paths)
    fig, axes = plt.subplots(2, n, figsize=(2.4 * n, 5))
    for i in range(n):
        img = Image.open(ROOT / rel_paths[i]).convert("RGB").resize((size, size))
        axes[0, i].imshow(img)
        axes[0, i].set_title(titles[i], fontsize=7)
        axes[1, i].imshow(img)
        axes[1, i].imshow(np.kron(maps[i], np.ones((size // maps[i].shape[0],) * 2)),
                          cmap="inferno", alpha=0.65, vmin=0, vmax=1)
        for a in axes[:, i]:
            a.axis("off")
    axes[0, 0].text(-0.05, 0.5, "image", transform=axes[0, 0].transAxes, rotation=90, va="center", ha="right")
    axes[1, 0].text(-0.05, 0.5, "p(true scene | patch)", transform=axes[1, 0].transAxes, rotation=90,
                    va="center", ha="right", fontsize=7)
    return _save(fig, path)


def plot_reliability(curves, path):
    """curves: {label: (bin_conf, bin_acc, ece)}."""
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.plot([0, 1], [0, 1], "k:", label="perfect")
    for name, (c, a, ece) in curves.items():
        ax.plot(c, a, "o-", ms=3, label=f"{name} (ECE {ece:.3f})")
    ax.set_xlabel("confidence")
    ax.set_ylabel("accuracy")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    return _save(fig, path)


def plot_overconfidence(rows, path):
    """rows: {label: list of stopping_stats dicts (one per tau)}. Empirical vs nominal error."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    nominal = [r["nominal_error"] for r in next(iter(rows.values()))]
    axes[0].plot(nominal, nominal, "k:", label="nominal (perfect)")
    for name, rs in rows.items():
        axes[0].plot(nominal, [r["empirical_error"] for r in rs], "o-", label=name)
        axes[1].plot(nominal, [r["mean_patches"] for r in rs], "o-", label=name)
    for ax, yl in zip(axes, ["empirical error", "mean patches to stop"]):
        ax.set_xscale("log")
        ax.set_xlabel("nominal error (1 - tau)")
        ax.set_ylabel(yl)
        ax.grid(alpha=0.3)
    axes[0].set_yscale("log")
    axes[0].legend(fontsize=7)
    return _save(fig, path)


def plot_components(p_scene_given_comp, kl, usage, classes, path, top=16):
    """Heatmap of p(scene | component) for the `top` components by KL, plus the KL ranking."""
    order = np.argsort(-kl)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), gridspec_kw={"width_ratios": [3, 1.3]})
    sel = order[:top]
    im = axes[0].imshow(p_scene_given_comp[sel].T, aspect="auto", cmap="viridis")
    axes[0].set_yticks(range(len(classes)), classes, fontsize=7)
    axes[0].set_xticks(range(len(sel)), [f"c{c}" for c in sel], fontsize=7, rotation=90)
    axes[0].set_title("p(scene | component), top components by KL")
    fig.colorbar(im, ax=axes[0], fraction=0.03)
    axes[1].barh(range(len(order)), kl[order][::-1], color="tab:blue")
    axes[1].set_yticks(range(len(order)), [f"c{c}" for c in order[::-1]], fontsize=5)
    axes[1].set_xlabel("KL(p(scene|c) || p(scene)) [nats]")
    return _save(fig, path)


def plot_component_hist(p_scene_given_comp, usage, classes, path, top=6):
    """Per-scene histogram of component usage: p(component | scene) for the top components."""
    # p(comp | scene) ∝ p(scene | comp) * usage(comp)
    joint = p_scene_given_comp * usage[:, None]
    p_comp_scene = joint / joint.sum(0, keepdims=True).clip(1e-12)
    K = len(classes)
    cols = 5
    rows = int(np.ceil(K / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.6 * cols, 2 * rows), sharey=True)
    for k, ax in enumerate(axes.ravel()[:K]):
        ax.bar(range(p_comp_scene.shape[0]), p_comp_scene[:, k], width=1.0)
        ax.set_title(classes[k], fontsize=7)
        ax.tick_params(labelsize=6)
    for ax in axes.ravel()[K:]:
        ax.axis("off")
    fig.supxlabel("shared-GMM component", fontsize=8)
    fig.supylabel("p(component | scene)", fontsize=8)
    return _save(fig, path)


def plot_position_map(acc_map, path, title="patch accuracy by position"):
    fig, ax = plt.subplots(figsize=(4.5, 4))
    im = ax.imshow(acc_map, cmap="viridis")
    ax.set_title(title, fontsize=9)
    fig.colorbar(im, fraction=0.046)
    return _save(fig, path)


def plot_entropy_hist(ent_by_group, path):
    """ent_by_group: {label: array of per-patch entropy (bits)}."""
    fig, ax = plt.subplots(figsize=(5, 3.5))
    for name, e in ent_by_group.items():
        ax.hist(e, bins=40, alpha=0.5, density=True, label=name)
    ax.set_xlabel("patch posterior entropy (bits)")
    ax.legend(fontsize=7)
    return _save(fig, path)


def plot_ood(scores, holdout, path):
    """scores: {label: (score_in, score_out, auroc)} higher score = more in-distribution."""
    n = len(scores)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 3.4))
    axes = np.atleast_1d(axes)
    for ax, (name, (si, so, au)) in zip(axes, scores.items()):
        lo, hi = np.percentile(np.concatenate([si, so]), [1, 99])
        bins = np.linspace(lo, hi, 40)
        ax.hist(np.clip(si, lo, hi), bins=bins, alpha=0.5, density=True, label="known scenes")
        ax.hist(np.clip(so, lo, hi), bins=bins, alpha=0.5, density=True, label=f"held-out: {holdout}")
        ax.set_title(f"{name}  AUROC {au:.3f}", fontsize=8)
        ax.legend(fontsize=6)
    return _save(fig, path)
