"""Main entry point: fit all models on the training split.

Steps:
  1. Load config; set seeds; build/load the image-level train/val/test manifest.
  2. Extract (or load cached) frozen DINOv3 patch + CLS features on the GPU.
  3. Fit PCA on train patches; choose the dimension on val (held-out PPCA likelihood + QDA accuracy).
  4. Fit class-conditionals: LDA, QDA, per-class GMM (components by BIC), patch logistic
     regression, CLS logistic regression, position-only / position-aware controls, a
     shuffled-label QDA control, and the shared unlabeled GMM.
  5. Log val metrics to the tracker; save everything to models/<tag>/model.pt.

Usage:
  python train.py                       # all classes -> models/full/
  python train.py --holdout beach       # train without 'beach' for the OOD experiment
"""
import argparse

import torch

from src import tracking
from src.config import get_device, load_config, run_tag, set_seed
from src.data import load_manifest, manifest_hash
from src.features import load_features
from src.models import GMM, GMMClassifier, GaussianClassifier, LogReg, accuracy
from src.prep import positions, project, save_artifacts, select


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--holdout", default=None, help="class name to leave out entirely")
    ap.add_argument("--no-track", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    dev = get_device()
    tag = run_tag(args.holdout)
    tracking.init(cfg, f"train-{tag}", f"results/{tag}", enabled=not args.no_track)

    df = load_manifest(cfg)
    classes = [c for c in cfg["classes"] if c != args.holdout]
    K = len(classes)
    feats = load_features(cfg, df, dev)
    patches, cls_tok = feats["patches"], feats["cls"]
    P = patches.shape[1]

    tr_idx, ytr_img = select(df, "train", classes)
    va_idx, yva_img = select(df, "val", classes)
    ytr_img, yva_img = ytr_img.to(dev), yva_img.to(dev)
    print(f"{tag}: K={K} classes, {len(tr_idx)} train / {len(va_idx)} val images, {P} patches each")

    # ---- PCA, with dimension chosen on val
    g = torch.Generator().manual_seed(cfg["seed"])
    flat = patches[tr_idx].reshape(-1, patches.shape[-1])
    sub = torch.randperm(len(flat), generator=g)[: cfg["pca_fit_samples"]]
    from src.models import PCA

    pca = PCA().fit(flat[sub].to(dev))
    del flat

    Ytr_p = ytr_img.repeat_interleave(P)
    Yva_p = yva_img.repeat_interleave(P)
    va_sub = torch.randperm(len(va_idx) * P, generator=g)[:100000].to(dev)
    raw_va = patches[va_idx].reshape(-1, patches.shape[-1])[va_sub.cpu()].to(dev)
    best_d, best_acc = None, -1
    for d in cfg["pca_dims"]:
        Ztr = project(patches, tr_idx, pca, d, dev).reshape(-1, d)
        qda = GaussianClassifier("qda", cfg["reg"]).fit(Ztr, Ytr_p, K)
        Zv = pca.transform(raw_va, d)
        acc = accuracy(qda.loglik(Zv), qda.log_prior, Yva_p[va_sub])
        ll = pca.ppca_loglik(raw_va, d)
        tracking.log({"pca/d": d, "pca/val_qda_acc": acc, "pca/val_ppca_loglik": ll})
        if acc > best_acc:
            best_d, best_acc = d, acc
        del Ztr
    d = best_d
    print(f"chosen PCA dimension: {d} (val QDA acc {best_acc:.3f})")
    del raw_va

    Ztr = project(patches, tr_idx, pca, d, dev).reshape(-1, d)
    Zva = project(patches, va_idx, pca, d, dev).reshape(-1, d)
    pos_tr, pos_va = positions(len(tr_idx), P, dev), positions(len(va_idx), P, dev)

    # ---- fit models
    models = {}
    models["lda"] = GaussianClassifier("lda", cfg["reg"]).fit(Ztr, Ytr_p, K)
    models["qda"] = GaussianClassifier("qda", cfg["reg"]).fit(Ztr, Ytr_p, K)
    print("fitting per-class GMMs ...")
    models["gmm"] = GMMClassifier().fit(Ztr, Ytr_p, K, cfg["gmm_components"], cfg["gmm_covariance"],
                                        cfg["reg"], cfg["gmm_max_samples"], cfg["seed"])
    print("GMM components per class:", dict(zip(classes, models["gmm"].chosen)))
    lr = cfg["logreg"]
    kw = dict(epochs=lr["epochs"], lr=lr["lr"], wd=lr["wd"], batch_size=lr["batch_size"], seed=cfg["seed"])
    models["logreg"] = LogReg(K, **kw).fit(Ztr, Ytr_p, val=(Zva, Yva_p, None))
    models["logreg_pos"] = LogReg(K, n_pos=P, **kw).fit(Ztr, Ytr_p, pos_tr, val=(Zva, Yva_p, pos_va))
    models["pos_only"] = LogReg(K, n_pos=P, use_feat=False, **kw).fit(Ztr, Ytr_p, pos_tr, val=(Zva, Yva_p, pos_va))
    shuf = ytr_img[torch.randperm(len(ytr_img), generator=g).to(dev)].repeat_interleave(P)
    models["qda_shuffled"] = GaussianClassifier("qda", cfg["reg"]).fit(Ztr, shuf, K)

    Ctr, Cva = cls_tok[tr_idx].float().to(dev), cls_tok[va_idx].float().to(dev)
    models["cls_logreg"] = LogReg(K, epochs=300, lr=1e-2, wd=1e-3, batch_size=len(Ctr), seed=cfg["seed"]).fit(
        Ctr, ytr_img, val=(Cva, yva_img, None))

    print("fitting shared GMM ...")
    sub = torch.randperm(len(Ztr), generator=g)[:200000].to(dev)
    models["shared_gmm"] = GMM(cfg["shared_gmm_components"], "diag", cfg["reg"], seed=cfg["seed"]).fit(Ztr[sub])

    # ---- validation report
    metrics = {"pca_dim": d}
    for name in ["lda", "qda", "gmm", "logreg", "logreg_pos", "pos_only", "qda_shuffled"]:
        m = models[name]
        pos = pos_va if name in ("logreg_pos", "pos_only") else None
        ll = m.loglik(Zva, pos)
        metrics[f"val/{name}/patch_acc"] = accuracy(ll, m.log_prior, Yva_p)
        img_ll = ll.reshape(len(va_idx), P, K).sum(1)  # naive-Bayes accumulation over all patches
        metrics[f"val/{name}/image_acc_all_patches"] = accuracy(img_ll, m.log_prior, yva_img)
    m = models["cls_logreg"]
    metrics["val/cls_logreg/image_acc"] = accuracy(m.loglik(Cva), m.log_prior, yva_img)
    metrics["chance"] = 1 / K
    tracking.log(metrics)

    meta = {"cfg": cfg, "tag": tag, "holdout": args.holdout, "classes": classes, "d": d,
            "manifest_hash": manifest_hash(df), "val_metrics": metrics}
    save_artifacts(f"models/{tag}/model.pt", meta, pca, models)
    print(f"saved models/{tag}/model.pt")
    tracking.finish()


if __name__ == "__main__":
    main()
