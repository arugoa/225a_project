# What does a patch embedding say about the scene?

Bayes classification and sequential testing on frozen DINOv3 (ViT-S/16) patch embeddings.

## Pipeline

    python train.py [--config configs/default.yaml] [--holdout CLASS]
    python main.py  [--models models/] [--holdout CLASS]

- `train.py`: builds the image-level split, extracts and caches features (GPU), fits PCA,
  class-conditional models, logistic regression and the shared GMM on train, selects
  hyperparameters on val, logs to the tracker, saves artifacts to `models/`.
- `main.py`: loads `models/`, evaluates once on the unseen test split, runs all analyses
  (sequential testing, calibration, MI, mixtures, OOD), writes `results/` and logs to the tracker.

## Layout

    configs/    default hyperparameters
    dataset/    raw images + manifest.csv (path, label, split)   [images gitignored]
    features/   cached patch/CLS features                        [gitignored]
    models/     fitted artifacts                                 [gitignored]
    results/    metrics (json/csv) and figures                   [gitignored]
    src/        data, features, models, sequential, analysis, plots, tracking
    notebooks/  thin report notebook that imports src/

## Rules

1. Split by image, never by patch. PCA/GMM fits see train only.
2. Test split is touched once, in `main.py`.
3. Patch orderings use training-set information only.
4. Strip CLS and register tokens before using patch embeddings.
