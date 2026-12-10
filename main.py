"""Evaluation entry point: evaluate the trained probes on held-out images.

Experiments:
  1. Per-class GMM classification of individual PCA-reduced patches.
  2. Per-class GMM classification of raw 384-dimensional CLS tokens.
  3. Find each test image's lowest-entropy patch and use that patch for GMM classification.
  4. GMM and logistic OOD detection for a held-out scene class.
  5. Shared unsupervised GMM and patch-mixture interpretation.
  6. Calibration, mutual information, confusion matrices, heatmaps, and CLS baselines.

Usage:
  python main.py                        # evaluate models/full
  python main.py --holdout beach        # evaluate models/holdout_beach
"""

import argparse
import json

import numpy as np
import torch
from scipy.stats import spearmanr

from src import analysis as A
from src import plots as PL
from src import tracking
from src.config import ROOT, get_device, load_config, run_tag, set_seed
from src.data import load_manifest, manifest_hash
from src.features import load_features
from src.models import posterior
from src.prep import load_artifacts, project, select


def to_py(o):
    if isinstance(o, dict):
        return {k: to_py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_py(v) for v in o]
    if torch.is_tensor(o):
        return to_py(o.cpu().numpy())
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


def flatten(d, prefix=""):
    for k, v in d.items():
        if isinstance(v, dict):
            yield from flatten(v, f"{prefix}{k}/")
        elif isinstance(v, (int, float)):
            yield f"{prefix}{k}", v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--holdout", default=None)
    ap.add_argument("--no-track", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    dev = get_device()
    tag = run_tag(args.holdout)
    out = ROOT / "results" / tag
    figs = out / "figs"
    figs.mkdir(parents=True, exist_ok=True)
    tracking.init(cfg, f"eval-{tag}", out, enabled=not args.no_track)

    meta, pca, models = load_artifacts(ROOT / "models" / tag / "model.pt", dev)
    df = load_manifest(cfg)
    assert meta["manifest_hash"] == manifest_hash(df), "manifest changed since training - retrain"
    classes, d = meta["classes"], meta["d"]
    K = len(classes)
    feats = load_features(cfg, df, dev)
    patches, cls_tok, g = feats["patches"], feats["cls"], feats["grid"]
    P = patches.shape[1]

    te_idx, y = select(df, "test", classes)
    y = y.to(dev)
    M = len(te_idx)
    yp = y.repeat_interleave(P)
    Zte = project(patches, te_idx, pca, d, dev)

    def patch_ll(name, Z):
        m = models[name]
        n, p, dd = Z.shape
        return m.loglik(Z.reshape(-1, dd)).reshape(n, p, -1)

    res = {"tag": tag, "K": K, "chance": 1 / K, "n_test_images": M}
    figlist = []

    def fig(name, path):
        figlist.append((name, path))

    # patch-level results
    lls, lps = {}, {}
    res["patch"] = {}
    for name in ["gmm", "logreg"]:
        ll = patch_ll(name, Zte)
        lp = torch.log_softmax(ll + models[name].log_prior, -1)
        lls[name], lps[name] = ll, lp
        flat = lp.reshape(-1, K)
        _, _, _, ece = A.reliability(flat.exp(), yp)
        res["patch"][name] = {
            "acc": (flat.argmax(-1) == yp).float().mean().item(),
            "mi_bits": A.mutual_information_bits(flat, yp, K),
            "ece": ece,
        }

    Cte = cls_tok[te_idx].float().to(dev)
    cls_gmm = models["cls_gmm"]
    cls_gmm_lp = torch.log_softmax(cls_gmm.loglik(Cte) + cls_gmm.log_prior, -1)
    cls_gmm_pred = cls_gmm_lp.argmax(-1)
    _, _, _, cls_gmm_ece = A.reliability(cls_gmm_lp.exp(), y)
    cls_gmm_acc = (cls_gmm_pred == y).float().mean().item()
    cls_gmm_cm = A.confusion_matrix(cls_gmm_pred, y, K)

    cls_logreg = models["cls_logreg"]
    cls_logreg_lp = torch.log_softmax(cls_logreg.loglik(Cte) + cls_logreg.log_prior, -1)
    cls_logreg_acc = (cls_logreg_lp.argmax(-1) == y).float().mean().item()
    _, _, _, cls_logreg_ece = A.reliability(cls_logreg_lp.exp(), y)

    res["cls_gmm"] = {
        "image_acc": cls_gmm_acc,
        "ece": cls_gmm_ece,
        "mi_bits": A.mutual_information_bits(cls_gmm_lp, y, K),
    }
    res["cls_logreg"] = {
        "image_acc": cls_logreg_acc,
        "ece": cls_logreg_ece,
        "mi_bits": A.mutual_information_bits(cls_logreg_lp, y, K),
    }
    res["cls_logreg_image_acc"] = cls_logreg_acc
    res["max_mi_bits"] = float(np.log2(K))
    fig(
        "confusion_cls_gmm",
        PL.plot_confusion(
            cls_gmm_cm,
            classes,
            figs / "confusion_cls_gmm.png",
            "384-dimensional CLS token, per-class GMM",
        ),
    )

    # The most informative patch is chosen without labels: minimum posterior entropy.
    gmm_post = lps["gmm"].exp()
    patch_entropy = A.patch_entropy(gmm_post)
    info_idx = patch_entropy.argmin(1)
    ar = torch.arange(M, device=dev)
    rg = torch.Generator(device=dev).manual_seed(cfg["seed"])
    random_idx = torch.randint(P, (M,), generator=rg, device=dev)

    info_lp = lps["gmm"][ar, info_idx]
    random_lp = lps["gmm"][ar, random_idx]

    res["most_informative_patch"] = {
        "criterion": "minimum patch posterior entropy (lowest entropy is most confident)",
        "accuracy": (info_lp.argmax(-1) == y).float().mean().item(),
        "mean_selected_entropy_bits": patch_entropy[ar, info_idx].mean().item(),
        "ece": A.reliability(info_lp.exp(), y)[3],
        "random_patch_accuracy": (random_lp.argmax(-1) == y).float().mean().item(),
    }

    rel = {}
    for name in ["gmm", "logreg"]:
        c, a, _, ece = A.reliability(lps[name].reshape(-1, K).exp(), yp)
        rel[name] = (c, a, ece)
    fig("reliability_patch", PL.plot_reliability(rel, figs / "reliability_patch.png"))
    cm_patch = A.confusion_matrix(lps["gmm"].reshape(-1, K).argmax(-1), yp, K)
    fig(
        "confusion_patch",
        PL.plot_confusion(
            cm_patch, classes, figs / "confusion_patch.png", "single patch, per-class GMM"
        ),
    )

    # per-patch posterior heatmaps for a few test images
    sel = [
        (y == c).nonzero()[0].item()
        for c in np.linspace(0, K - 1, cfg["n_heatmap_images"]).round().astype(int)
    ]
    for name in ["logreg", "gmm"]:
        post = lps[name].exp()
        maps = [post[i, :, y[i]].reshape(g, g).cpu().numpy() for i in sel]
        fig(
            f"heatmaps_{name}",
            PL.plot_heatmaps(
                df["path"].values[te_idx[sel]],
                maps,
                [classes[y[i]] for i in sel],
                figs / f"heatmaps_{name}.png",
            ),
        )

    # mixture analysis
    sg = models["shared_gmm"]
    resp = sg.responsibilities(Zte.reshape(-1, d))
    mix = A.mixture_vs_scene(resp, yp, K)
    comp = resp.argmax(1)
    ent = patch_entropy.reshape(-1)
    C = resp.shape[1]
    comp_ent = (
        torch.stack(
            [
                ent[comp == c].mean() if (comp == c).any() else ent.new_tensor(float("nan"))
                for c in range(C)
            ]
        )
        .cpu()
        .numpy()
    )
    ok = ~np.isnan(comp_ent)
    rho = spearmanr(mix["kl"][ok], comp_ent[ok]).correlation
    order_kl = np.argsort(mix["kl"])
    res["mixture"] = {
        "nmi": mix["nmi"],
        "n_components": C,
        "spearman_kl_vs_entropy": float(rho),
        "lowest_kl_components": order_kl[:5].tolist(),
        "highest_kl_components": order_kl[-5:].tolist(),
        "mean_entropy_bits": {
            "low_kl": float(np.nanmean(comp_ent[order_kl[:5]])),
            "high_kl": float(np.nanmean(comp_ent[order_kl[-5:]])),
        },
    }
    fig(
        "components",
        PL.plot_components(
            mix["p_scene_given_comp"], mix["kl"], mix["usage"], classes, figs / "components.png"
        ),
    )
    fig(
        "component_hist",
        PL.plot_component_hist(
            mix["p_scene_given_comp"], mix["usage"], classes, figs / "component_hist.png"
        ),
    )
    lowmask = torch.isin(comp, torch.as_tensor(order_kl[:5], device=dev))
    highmask = torch.isin(comp, torch.as_tensor(order_kl[-5:], device=dev))
    fig(
        "entropy_hist",
        PL.plot_entropy_hist(
            {
                "reusable parts (lowest-KL comps)": ent[lowmask].cpu().numpy(),
                "scene-specific (highest-KL comps)": ent[highmask].cpu().numpy(),
            },
            figs / "entropy_hist.png",
        ),
    )

    # OOD with held-out class
    if meta["holdout"] is not None:
        ho = meta["holdout"]
        ho_idx = np.where(df["cls"].values == ho)[0]
        Zho = project(patches, ho_idx, pca, d, dev)
        rng = torch.Generator().manual_seed(cfg["seed"])

        def score_sets(Z3):
            n = Z3.shape[0]
            out = {}
            gmm = models["gmm"]
            Zflat = Z3.reshape(-1, d)
            lp_marg = gmm.log_marginal(Zflat)
            post = posterior(gmm.loglik(Zflat), gmm.log_prior)
            out["patch_gmm: log p(x)"] = lp_marg
            out["patch_gmm: max posterior"] = post.max(-1).values
            logreg = models["logreg"]
            out["patch_logreg: max posterior"] = (
                posterior(logreg.loglik(Zflat), logreg.log_prior).max(-1).values
            )
            return out, n

        s_in, n_in = score_sets(Zte)
        s_out, n_out = score_sets(Zho)
        res["ood"] = {
            "holdout": ho,
            "n_in_images": n_in,
            "n_ood_images": n_out,
            "patch_auroc": {},
            "image_auroc": {},
            "cls_gmm_image_auroc": {},
            "cls_logreg_image_auroc": {},
        }
        plot_scores = {}
        for k in s_in:
            a, b = s_in[k], s_out[k]
            ia = torch.randperm(len(a), generator=rng)[: cfg["ood_patch_subsample"]].to(dev)
            ib = torch.randperm(len(b), generator=rng)[: cfg["ood_patch_subsample"]].to(dev)
            res["ood"]["patch_auroc"][k] = A.auroc(a[ia].cpu().numpy(), b[ib].cpu().numpy())
            ai, bi = (
                a.reshape(n_in, P).mean(1).cpu().numpy(),
                b.reshape(n_out, P).mean(1).cpu().numpy(),
            )
            au = A.auroc(ai, bi)
            res["ood"]["image_auroc"][k] = au
            plot_scores[k] = (ai, bi, au)

        Cho = cls_tok[ho_idx].float().to(dev)
        cls_gmm = models["cls_gmm"]
        cls_gmm_in_lp = cls_gmm.log_marginal(Cte)
        cls_gmm_out_lp = cls_gmm.log_marginal(Cho)
        cls_gmm_in_post = posterior(cls_gmm.loglik(Cte), cls_gmm.log_prior).max(-1).values
        cls_gmm_out_post = posterior(cls_gmm.loglik(Cho), cls_gmm.log_prior).max(-1).values
        res["ood"]["cls_gmm_image_auroc"]["log p(x)"] = A.auroc(
            cls_gmm_in_lp.cpu().numpy(), cls_gmm_out_lp.cpu().numpy()
        )
        res["ood"]["cls_gmm_image_auroc"]["max posterior"] = A.auroc(
            cls_gmm_in_post.cpu().numpy(), cls_gmm_out_post.cpu().numpy()
        )

        cls_logreg = models["cls_logreg"]
        cls_lr_in = posterior(cls_logreg.loglik(Cte), cls_logreg.log_prior).max(-1).values
        cls_lr_out = posterior(cls_logreg.loglik(Cho), cls_logreg.log_prior).max(-1).values
        res["ood"]["cls_logreg_image_auroc"] = A.auroc(
            cls_lr_in.cpu().numpy(), cls_lr_out.cpu().numpy()
        )

        fig("ood", PL.plot_ood(plot_scores, ho, figs / "ood.png"))

    # write out
    with open(out / "metrics.json", "w") as f:
        json.dump(to_py(res), f, indent=2)
    tracking.log(dict(flatten(to_py(res))))
    for name, path in figlist:
        tracking.log_figure(name, path)
    tracking.finish()
    print(f"wrote {out / 'metrics.json'} and {len(figlist)} figures to {figs}")


if __name__ == "__main__":
    main()
