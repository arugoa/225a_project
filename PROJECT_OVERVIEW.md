# Method overview

Details behind the experiments. For the project summary, commands and results, see
[README.md](README.md).

## Pipeline

```
images ──> frozen DINOv3 ──> patch embeddings [256 × 384] ──> PCA ──> patch GMMs, patch logistic regression
                    │                                          └────> shared unlabeled GMM
                    └──────> CLS embedding [384] ──────────────────> CLS GMMs, CLS logistic regression
```

`train.py` fits everything and saves one file, `models/<tag>/model.pt`. `main.py` loads it and
runs the evaluation. The tag is `full`, or `holdout_<class>` when `--holdout` is given.

## Data

- Places365 (256 px), 15 classes listed in `configs/default.yaml`, 250 images each.
- A seeded 60/20/20 split per class, recorded in `dataset/manifest.csv`.
- The split is by image, so patches from one image never appear in two splits.
- Every patch inherits the scene label of its image.

## Features

Images are resized to 256×256. DINOv3 ViT-S/16 returns one CLS token, 4 register tokens and
a 16×16 grid of patch tokens. Register tokens are discarded. Features are cached in
`features/`, keyed by the manifest, model name and image size.

Patch tokens are contextualized by full-image attention. Their performance does not measure
what can be inferred from an independently encoded 16×16 crop.

## Models

**PCA** is fit on 300,000 training patches. The dimension (16, 24, 32 or 48) is the one with
the highest probabilistic-PCA log-likelihood on 100,000 validation patches. PCA is applied to
patches only; CLS embeddings stay 384-dimensional.

**Per-class GMM.** For each scene `y`, a diagonal-covariance mixture `p(x | y)` is fit by EM
with k-means initialisation. The number of components (1, 2, 4 or 8) is chosen per scene by
BIC on its training data. Patch GMMs use at most 40,000 patches per scene. CLS GMMs have only
150 training images per scene, and BIC picks 1 or 2 components.

Classification follows Bayes' rule:

    p(y | x) ∝ p(x | y) p(y)          p(x) = Σ_y p(x | y) p(y)

**Logistic regression** on the same inputs is the discriminative baseline. The epoch with the
best validation accuracy is kept.

**Shared GMM.** A single 32-component diagonal mixture fit to 200,000 training patches,
ignoring labels.

## Experiments

| Experiment | Definition | Reported |
|---|---|---|
| Patch classification | Classify each test patch on its own | accuracy, ECE, mutual information bound, confusion matrix, heatmaps |
| CLS classification | Classify each test image from its CLS embedding | accuracy, ECE, mutual information bound, confusion matrix |
| Informative patch | Per image, take the patch with minimum entropy `H = −Σ_y p(y\|x) log₂ p(y\|x)` and classify from it alone; compare with one random patch | accuracy, ECE |
| Mixture analysis | Assign each test patch to its most responsible shared component | NMI, `p(scene \| component)`, KL from the overall scene distribution, patch GMM entropy per component |
| OOD detection | Known: test images of the training classes. Unknown: all images of the held-out class. Patch scores are averaged per image | AUROC of `log p(x)` and of maximum posterior |

The mutual information bound is `log₂ K − cross-entropy` (in bits), which assumes balanced
classes. The population quantity is a lower bound for any classifier; held-out cross-entropy
estimates it from finite test data. The estimate can be negative when probabilities
assign too little mass to true labels.

## Preventing leakage

- Training and validation labels are the only labels used for fitting and model selection.
- In holdout runs, the held-out class is excluded from PCA and from every fitted model.
- `main.py` stops if the manifest has changed since training.
- `train.py` extracts features for all images, test images included. This is safe because the
  backbone is frozen and no labels are involved.

## Interpreting the results

- Patches within an image are correlated, so they are not independent test samples.
- NMI uses hard component assignments and ignores uncertainty in membership.
- The PCA likelihood rose with every step of the grid, so the chosen dimension reflects the
  grid's upper limit rather than a clear optimum. The same applies to the 8-component patch GMMs.
- Specificity (KL) and entropy both measure how strongly patches point to particular scenes,
  so their strong correlation is partly expected.

See the [report](results/report/report.pdf) and [README references](README.md#references) for sources and interpretations.
