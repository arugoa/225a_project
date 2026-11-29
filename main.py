"""Evaluation entry point: run the trained models on unseen (test) data.

Steps:
  1. Load models/<tag>/model.pt and verify the manifest hash matches (no split leakage).
  2. Single-patch accuracy vs chance 1/K, mutual information, calibration, confusion matrices,
     per-position accuracy map, position-only / shuffled-label controls, CLS baseline.
  3. Sequential posterior-threshold testing: accuracy vs number of patches, random vs
     informativeness (entropy) ordering, empirical vs nominal error, tempered posterior.
  4. Mixture analysis: shared GMM vs scenes (NMI/ARI, KL ranking, component histograms),
     informative vs ambiguous patches.
  5. OOD detection of the held-out class (if the model was trained with --holdout).
  6. Write results/<tag>/metrics.json and results/<tag>/figs/*.png, log to the tracker.

Usage:
  python main.py                        # evaluate models/full
  python main.py --holdout beach        # evaluate models/holdout_beach (adds OOD experiment)
"""
import argparse
import json

import numpy as np
import torch
from scipy.stats import spearmanr

from src import analysis as A
from src import plots as PL
from src import sequential as S
from src import tracking
from src.config import ROOT, get_device, load_config, run_tag, set_seed
from src.data import load_manifest, manifest_hash
from src.features import load_features
from src.models import posterior
from src.prep import load_artifacts, positions, project, select

GEN = ["gmm", "qda", "logreg"]  # models used for the sequential experiments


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
    va_idx, yva = select(df, "val", classes)
    y, yva = y.to(dev), yva.to(dev)
    M = len(te_idx)
    yp = y.repeat_interleave(P)
    Zte = project(patches, te_idx, pca, d, dev)
    Zva = project(patches, va_idx, pca, d, dev)

    def patch_ll(name, Z):
        m = models[name]
        n, p, dd = Z.shape
        pos = positions(n, p, dev) if name in ("logreg_pos", "pos_only") else None
        return m.loglik(Z.reshape(-1, dd), pos).reshape(n, p, -1)

    res = {"tag": tag, "K": K, "chance": 1 / K, "n_test_images": M}
    figlist = []

    def fig(name, path):
        figlist.append((name, path))

    # ------------------------------------------------------------ 1. patch-level results
    lls, lps = {}, {}
    res["patch"] = {}
    for name in ["lda", "qda", "gmm", "logreg", "logreg_pos", "pos_only", "qda_shuffled"]:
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
    m = models["cls_logreg"]
    Cte = cls_tok[te_idx].float().to(dev)
    cls_ll = m.loglik(Cte)
    res["cls_logreg_image_acc"] = ((cls_ll + m.log_prior).argmax(-1) == y).float().mean().item()
    res["max_mi_bits"] = float(np.log2(K))

    # per-position accuracy map (layout confound check)
    pos_acc = (lps["logreg"].argmax(-1) == y[:, None]).float().mean(0)
    res["position"] = {"acc_map_min": pos_acc.min().item(), "acc_map_max": pos_acc.max().item(),
                       "pos_only_acc": res["patch"]["pos_only"]["acc"],
                       "gain_from_position": res["patch"]["logreg_pos"]["acc"] - res["patch"]["logreg"]["acc"]}
    fig("position_acc", PL.plot_position_map(pos_acc.reshape(g, g).cpu().numpy(), figs / "position_acc.png"))

    rel = {}
    for name in GEN:
        c, a, _, ece = A.reliability(lps[name].reshape(-1, K).exp(), yp)
        rel[name] = (c, a, ece)
    fig("reliability_patch", PL.plot_reliability(rel, figs / "reliability_patch.png"))
    cm_patch = A.confusion_matrix(lps["gmm"].reshape(-1, K).argmax(-1), yp, K)
    fig("confusion_patch", PL.plot_confusion(cm_patch, classes, figs / "confusion_patch.png",
                                             "single patch, per-class GMM"))

    # per-patch posterior heatmaps for a few test images
    sel = [(y == c).nonzero()[0].item() for c in np.linspace(0, K - 1, cfg["n_heatmap_images"]).round().astype(int)]
    for name in ["logreg", "gmm"]:
        post = lps[name].exp()
        maps = [post[i, :, y[i]].reshape(g, g).cpu().numpy() for i in sel]
        fig(f"heatmaps_{name}", PL.plot_heatmaps(df["path"].values[te_idx[sel]], maps,
                                                 [classes[y[i]] for i in sel], figs / f"heatmaps_{name}.png"))

    # ------------------------------------------------------------ 2. sequential testing
    res["sequential"] = {}
    curves, ns = {}, [1, 2, 4, 8, 16, 32, 64, 128, P]
    for name in GEN:
        ll_te, ll_va, lpri = lls[name], patch_ll(name, Zva), models[name].log_prior
        va_order = S.order_patches(ll_va, lpri, "random", cfg["seed"])
        alpha = S.fit_alpha(S.reorder(ll_va, va_order), lpri, yva)
        r = {"alpha": alpha}
        rows = {}
        for order in ["random", "entropy"]:
            idx = S.order_patches(ll_te, lpri, order, cfg["seed"])
            ll_o = S.reorder(ll_te, idx)
            for variant, a in [("naive", 1.0), ("tempered", alpha)]:
                lp = S.cumulative_logpost(ll_o, lpri, a)
                acc = S.accuracy_vs_n(lp, y)
                stats = [S.stopping_stats(lp, y, t) for t in cfg["sprt_thresholds"]]
                r[f"{order}/{variant}"] = {"acc_at_n": {n: acc[n - 1].item() for n in ns}, "stopping": stats}
                rows[f"{order}, {variant}"] = stats
                if variant == "naive":
                    curves[f"{name}/{order}"] = acc.cpu().numpy()
                if order == "random":
                    for n in (1, 8, 64, P):
                        _, _, _, ece = A.reliability(lp[:, n - 1].exp(), y)
                        r[f"{order}/{variant}"].setdefault("ece_at_n", {})[n] = ece
        res["sequential"][name] = r
        fig(f"overconfidence_{name}", PL.plot_overconfidence(rows, figs / f"overconfidence_{name}.png"))
    curves["CLS logreg (image)"] = np.full(P, res["cls_logreg_image_acc"])
    fig("acc_vs_patches", PL.plot_acc_vs_n(curves, K, figs / "acc_vs_patches.png"))

    # accumulated-posterior calibration for the GMM (naive vs tempered), random ordering
    lpri = models["gmm"].log_prior
    idx = S.order_patches(lls["gmm"], lpri, "random", cfg["seed"])
    ll_o = S.reorder(lls["gmm"], idx)
    rel_acc = {}
    for variant, a in [("naive", 1.0), ("tempered", res["sequential"]["gmm"]["alpha"])]:
        lp = S.cumulative_logpost(ll_o, lpri, a)
        for n in (8, 64):
            c, a_, _, ece = A.reliability(lp[:, n - 1].exp(), y)
            rel_acc[f"{variant}, n={n}"] = (c, a_, ece)
    fig("reliability_accumulated", PL.plot_reliability(rel_acc, figs / "reliability_accumulated.png"))
    full = S.cumulative_logpost(ll_o, lpri)[:, -1]
    cm_img = A.confusion_matrix(full.argmax(-1), y, K)
    fig("confusion_image", PL.plot_confusion(cm_img, classes, figs / "confusion_image.png",
                                             "image, all patches, per-class GMM"))

    # ------------------------------------------------------------ 3. mixture analysis
    sg = models["shared_gmm"]
    resp = sg.responsibilities(Zte.reshape(-1, d))
    mix = A.mixture_vs_scene(resp, yp, K)
    comp = resp.argmax(1)
    ent = A.patch_entropy(lps["logreg"].reshape(-1, K).exp())
    C = resp.shape[1]
    comp_ent = torch.stack([ent[comp == c].mean() if (comp == c).any() else ent.new_tensor(float("nan"))
                            for c in range(C)]).cpu().numpy()
    ok = ~np.isnan(comp_ent)
    rho = spearmanr(mix["kl"][ok], comp_ent[ok]).correlation
    order_kl = np.argsort(mix["kl"])
    res["mixture"] = {"nmi": mix["nmi"], "ari": mix["ari"], "n_components": C,
                      "spearman_kl_vs_entropy": float(rho),
                      "lowest_kl_components": order_kl[:5].tolist(), "highest_kl_components": order_kl[-5:].tolist(),
                      "mean_entropy_bits": {"low_kl": float(np.nanmean(comp_ent[order_kl[:5]])),
                                            "high_kl": float(np.nanmean(comp_ent[order_kl[-5:]]))}}
    fig("components", PL.plot_components(mix["p_scene_given_comp"], mix["kl"], mix["usage"], classes,
                                         figs / "components.png"))
    fig("component_hist", PL.plot_component_hist(mix["p_scene_given_comp"], mix["usage"], classes,
                                                 figs / "component_hist.png"))
    lowmask = torch.isin(comp, torch.as_tensor(order_kl[:5], device=dev))
    highmask = torch.isin(comp, torch.as_tensor(order_kl[-5:], device=dev))
    fig("entropy_hist", PL.plot_entropy_hist(
        {"reusable parts (lowest-KL comps)": ent[lowmask].cpu().numpy(),
         "scene-specific (highest-KL comps)": ent[highmask].cpu().numpy()}, figs / "entropy_hist.png"))

    # ------------------------------------------------------------ 4. OOD with held-out class
    if meta["holdout"] is not None:
        ho = meta["holdout"]
        ho_idx = np.where(df["cls"].values == ho)[0]
        Zho = project(patches, ho_idx, pca, d, dev)
        rng = torch.Generator().manual_seed(cfg["seed"])

        def score_sets(Z3):
            n = Z3.shape[0]
            out = {}
            for name in ["gmm", "qda"]:
                m = models[name]
                lp_marg = m.log_marginal(Z3.reshape(-1, d))
                post = posterior(m.loglik(Z3.reshape(-1, d)), m.log_prior)
                out[f"{name}: log p(x)"] = lp_marg
                out[f"{name}: max posterior"] = post.max(-1).values
            m = models["logreg"]
            out["logreg: max posterior"] = posterior(m.loglik(Z3.reshape(-1, d)), m.log_prior).max(-1).values
            return {k: v for k, v in out.items()}, n

        s_in, n_in = score_sets(Zte)
        s_out, n_out = score_sets(Zho)
        res["ood"] = {"holdout": ho, "n_in_images": n_in, "n_ood_images": n_out, "patch_auroc": {}, "image_auroc": {}}
        plot_scores = {}
        for k in s_in:
            a, b = s_in[k], s_out[k]
            ia = torch.randperm(len(a), generator=rng)[: cfg["ood_patch_subsample"]].to(dev)
            ib = torch.randperm(len(b), generator=rng)[: cfg["ood_patch_subsample"]].to(dev)
            res["ood"]["patch_auroc"][k] = A.auroc(a[ia].cpu().numpy(), b[ib].cpu().numpy())
            ai, bi = a.reshape(n_in, P).mean(1).cpu().numpy(), b.reshape(n_out, P).mean(1).cpu().numpy()
            au = A.auroc(ai, bi)
            res["ood"]["image_auroc"][k] = au
            plot_scores[k] = (ai, bi, au)
        fig("ood", PL.plot_ood(plot_scores, ho, figs / "ood.png"))

    # ------------------------------------------------------------ write out
    with open(out / "metrics.json", "w") as f:
        json.dump(to_py(res), f, indent=2)
    tracking.log(dict(flatten(to_py(res))))
    for name, path in figlist:
        tracking.log_figure(name, path)
    tracking.finish()
    print(f"wrote {out / 'metrics.json'} and {len(figlist)} figures to {figs}")


if __name__ == "__main__":
    main()
