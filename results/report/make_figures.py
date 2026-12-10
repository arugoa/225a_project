"""Rebuild report figures from saved metrics, models, and frozen features; no fitting."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import matplotlib
import numpy as np
import pandas as pd
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.analysis import mixture_vs_scene, reliability
from src.data import manifest_hash
from src.features import cache_path
from src.prep import load_artifacts, project, select

ROOT = Path(__file__).resolve().parents[2]


def main():
    torch.set_num_threads(4)
    OUT = Path(__file__).resolve().parent / "figures"
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
        }
    )
    blue, teal, orange = "#305c91", "#148778", "#c46b32"
    m = json.loads((ROOT / "results/full/metrics.json").read_text())
    o = json.loads((ROOT / "results/holdout_beach/metrics.json").read_text())["ood"]
    meta, pca, models = load_artifacts(ROOT / "models/full/model.pt", "cpu")
    df = pd.read_csv(ROOT / "dataset/manifest.csv")
    if manifest_hash(df) != meta["manifest_hash"]:
        raise ValueError("Manifest changed since training; rerun training and evaluation.")
    features = torch.load(cache_path(meta["cfg"], df), map_location="cpu", weights_only=True)
    idx, y = select(df, "test", meta["classes"])
    with torch.inference_mode():
        z = project(features["patches"], idx, pca, meta["d"], "cpu").reshape(-1, meta["d"])
        yp = y.repeat_interleave(features["patches"].shape[1])
        posts = {
            k: torch.softmax(models[k].loglik(z) + models[k].log_prior, -1)
            for k in ["gmm", "logreg"]
        }
        fig, axs = plt.subplots(1, 2, figsize=(7.05, 2.45), gridspec_kw={"width_ratios": [1.15, 1]})
        labels = [
            "All individual patches",
            "One random patch",
            "Minimum-entropy patch",
            "Whole-image CLS",
        ]
        vals = [
            m["patch"]["gmm"]["acc"],
            m["most_informative_patch"]["random_patch_accuracy"],
            m["most_informative_patch"]["accuracy"],
            m["cls_gmm"]["image_acc"],
        ]
        axs[0].barh(
            np.arange(4), np.array(vals) * 100, color=[blue, blue, teal, orange], height=0.58
        )
        for i, v in enumerate(vals):
            axs[0].text(v * 100 + 1, i, f"{v * 100:.1f}%", va="center", fontsize=9)
        axs[0].set(
            yticks=np.arange(4),
            yticklabels=labels,
            xlim=(0, 104),
            xlabel="Accuracy (%)",
            title="(a) GMM: selecting a patch helps",
        )
        axs[0].invert_yaxis()
        axs[0].axvline(100 / 15, color="#888888", ls=":", lw=1)
        axs[0].text(8, 3.65, "Chance: 6.7%", fontsize=7, color="#666666")
        for k, color, label in [("gmm", blue, "GMM"), ("logreg", teal, "Logistic")]:
            c, a, _, ece = reliability(posts[k], yp)
            axs[1].plot(c, a, "o-", ms=3, lw=1.4, color=color, label=f"{label} (ECE {ece:.3f})")
        axs[1].plot([0, 1], [0, 1], ls="--", color="#888888", lw=1)
        axs[1].set(
            xlim=(0, 1),
            ylim=(0, 1),
            xlabel="Mean predicted confidence",
            ylabel="Observed accuracy",
            title="(b) Patch confidence is miscalibrated",
        )
        axs[1].legend(frameon=False, fontsize=7, loc="upper left")
        fig.tight_layout(w_pad=1.8)
        fig.savefig(OUT / "classification.pdf", bbox_inches="tight")
        plt.close(fig)

        mix = mixture_vs_scene(models["shared_gmm"].responsibilities(z), yp, 15)
        order = np.argsort(mix["kl"])
        fig, ax = plt.subplots(figsize=(7.05, 2.45))
        im = ax.imshow(
            mix["p_scene_given_comp"][order].T,
            aspect="auto",
            cmap="Blues",
            vmin=0,
            vmax=1,
            interpolation="nearest",
        )
        short = [
            "Beach",
            "Forest",
            "Kitchen",
            "Library",
            "Bedroom",
            "Living room",
            "Street",
            "Highway",
            "Mountain",
            "Office",
            "Airport",
            "Field",
            "Bathroom",
            "Restaurant",
            "Skyscraper",
        ]
        ax.set(
            yticks=np.arange(15),
            yticklabels=short,
            xticks=[0, 7, 15, 23, 31],
            xticklabels=["1", "8", "16", "24", "32"],
            xlabel="Shared components, ordered from low to high scene specificity",
        )
        ax.tick_params(axis="y", labelsize=7)
        ax.tick_params(axis="x", labelsize=8)
        cb = fig.colorbar(im, ax=ax, pad=0.018)
        cb.set_label("p(scene | component)")
        fig.tight_layout()
        fig.savefig(OUT / "mixtures.pdf", bbox_inches="tight")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(7.05, 1.95))
        labels = ["GMM density", "GMM max posterior", "Logistic max posterior"]
        patch = [
            o["image_auroc"]["patch_gmm: log p(x)"],
            o["image_auroc"]["patch_gmm: max posterior"],
            o["image_auroc"]["patch_logreg: max posterior"],
        ]
        cls = [
            o["cls_gmm_image_auroc"]["log p(x)"],
            o["cls_gmm_image_auroc"]["max posterior"],
            o["cls_logreg_image_auroc"],
        ]
        for offset, vals, color, label in [
            (-0.17, patch, blue, "Patch scores averaged per image"),
            (0.17, cls, teal, "Whole-image CLS"),
        ]:
            ax.barh(
                np.arange(3) + offset,
                np.array(vals) - 0.5,
                left=0.5,
                height=0.29,
                color=color,
                label=label,
            )
            for i, v in enumerate(vals):
                ax.text(v + 0.006, i + offset, f"{v:.3f}", va="center", fontsize=8)
        ax.set(
            yticks=np.arange(3),
            yticklabels=labels,
            xlim=(0.5, 1.01),
            xlabel="Image-level OOD AUROC (chance = 0.5)",
        )
        ax.invert_yaxis()
        ax.legend(frameon=False, fontsize=7, loc="lower left", bbox_to_anchor=(0, 1.01), ncol=2)
        fig.tight_layout()
        fig.savefig(OUT / "ood.pdf", bbox_inches="tight")
        plt.close(fig)

        print(
            "Figures rebuilt; patch accuracies:",
            {k: (v.argmax(1) == yp).float().mean().item() for k, v in posts.items()},
        )


if __name__ == "__main__":
    main()
