# What does a patch embedding say about the scene?

Focused Bayes experiments on frozen DINOv3 (ViT-S/16) CLS and patch embeddings.

## Experiments

1. Train one GMM per scene on PCA-reduced individual patches and classify test patches.
2. Train one GMM per scene directly on raw 384-dimensional CLS tokens and classify test images.
3. Use each test patch GMM to select the lowest-entropy patch in an image, then classify from that one patch.
4. Use GMM density and confidence scores for held-out-class OOD detection.
5. Compare a shared unsupervised GMM with scene labels as a mixture interpretation experiment.

## Pipeline

    python train.py [--config configs/default.yaml] [--holdout CLASS]
    python main.py  [--config configs/default.yaml] [--holdout CLASS]

- `train.py` builds the image-level split, extracts/caches features, chooses PCA by held-out PPCA likelihood, fits patch GMMs, CLS GMMs, logistic baselines, and a shared GMM, then saves `models/<tag>/model.pt`.
- `main.py` loads the artifact, verifies the manifest hash, evaluates once on test data, writes metrics and figures to `results/<tag>/`, and logs locally or through W&B.

## Layout

    configs/    experiment configuration
    dataset/    raw images and manifest.csv  [images gitignored]
    features/   cached patch/CLS tensors     [gitignored]
    models/     fitted artifacts             [gitignored]
    results/    metrics and figures           [gitignored]
    src/        data, feature, model, analysis, plotting, and tracking code

## Rules

1. Split by image, never by patch.
2. PCA and all GMM fitting use training data only.
3. PCA dimension selection and model validation use validation data only.
4. Test data is evaluated once in `main.py`.
5. Patch GMMs receive patch embeddings labeled with the scene of their source image.
6. CLS GMMs receive only the 384-dimensional CLS token and source-image scene label.
7. Informative patches are selected from test posterior entropy, without using test labels.
