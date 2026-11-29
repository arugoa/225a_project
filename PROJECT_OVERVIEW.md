# Project implementation overview

## What the project studies

This project asks: **How much scene-class information is contained in individual patches of an image, and how do frozen visual representations behave under probabilistic scene classification?**

The system uses a frozen DINOv3 ViT-S/16 image encoder to represent every 256×256 image as 256 patch embeddings plus a CLS embedding. It then:

1. reduces patch embeddings with PCA fitted on training patches;
2. fits a labeled per-class GMM to individual PCA-reduced patches;
3. fits a labeled per-class GMM directly to raw 384-dimensional CLS tokens;
4. selects the minimum-posterior-entropy patch in each test image and compares it with a random-patch baseline;
5. compares an unsupervised shared patch mixture with known scene labels; and
6. treats one scene class as unseen and evaluates GMM density-based OOD detection.

The central experimental contrast is **patch content versus image identity**: a patch is scored from the scene label of the image it came from, while no spatial or image-level classifier is used to make that patch prediction.

## Dataset and experimental split

The configured dataset is Places365-256px. The default configuration uses:

- 14 scene classes;
- 250 images per class;
- 3,500 images total;
- a 60/20/20 train/validation/test split;
- 150 train, 50 validation, and 50 test images per class.

This split is already represented in `dataset/manifest.csv`. It has one row per image and the fields:

- `path`: image location;
- `label`: numeric class index in the configuration order;
- `cls`: human-readable scene name;
- `split`: `train`, `val`, or `test`.

The `manifest.csv` in this workspace currently shows 150 train, 50 validation, and 50 test rows for each configured class. Splitting is performed by image before patches are exposed to models. It is therefore not correct to regard the 256 patches from one image as independent dataset items for fitting or split purposes.

## End-to-end workflow

### Training and validation

Run:

```powershell
python -m src.data
python train.py --config configs/default.yaml
```

`python -m src.data` downloads missing images and creates `dataset/manifest.csv`. `train.py` does the model fitting:

1. Select train and validation image indices from the manifest.
2. Extract or load DINOv3 features for all images.
3. Fit PCA on a subsample of training patches.
4. Choose the PCA dimension by maximum held-out PPCA validation log-likelihood.
5. Fit per-class patch GMMs, per-class CLS GMMs, patch/CLS logistic baselines, and a shared unlabeled GMM.
6. Record validation metrics.
7. Save all fitted parameters to `models/<tag>/model.pt`.

The normal run tag is `full`. With `--holdout beach`, the tag is `holdout_beach`, and the beach class is removed from supervised training.

### Final test evaluation

Run:

```powershell
python main.py --config configs/default.yaml
```

`main.py` loads the artifact, verifies the manifest hash, evaluates patch and CLS GMMs, minimum-entropy patches, shared mixtures, and held-out OOD scores, then writes figures and metrics.

The test split is not used during hyperparameter or model selection. Validation data select PCA dimension and logistic-regression early stopping; GMM component counts are selected by BIC on training data.

## File-by-file description

### Top-level files

- `main.py` — Evaluation entry point. Loads the saved artifact, verifies the manifest hash, evaluates patch and CLS GMMs, minimum-entropy patches, shared mixtures, and held-out OOD scores, then writes figures and metrics.
- `train.py` — Training entry point. Builds or loads the dataset manifest and features, fits PCA and every model, evaluates them on validation data, and saves fitted artifacts.
- `README.md` — Short command reference and high-level pipeline rules.
- `PROJECT_OVERVIEW.md` — This implementation guide.
- `configs/default.yaml` — Central experiment configuration. It specifies the backbone, image size, classes, dataset source, split, feature-cache settings, PCA dimensions, GMM choices, logistic-regression settings, OOD subsampling, and tracker settings.

### Configuration and entry scripts

- `configs/default.yaml`
  - sets DINOv3 ViT-S/16 at a 256×256 input size;
  - specifies 14 Places365 classes and 250 images per class;
  - uses a fixed seed of `0`;
  - chooses among PCA dimensions 16, 24, 32, and 48;
  - tries 1, 2, 4, and 8 mixture components for each per-class GMM;
  - sets the shared unsupervised GMM to 32 components;
  - defines stopping thresholds 0.9, 0.95, 0.99, and 0.999;
  - enables W&B tracking if available, with a local-logging fallback.

- `dataset/manifest.csv` — Current generated data index. It is the authoritative mapping from image paths to class labels and train/validation/test membership.
- `dataset/images/` — Raw downloaded JPEG files. It is gitignored, as are the actual image payloads, but the manifest is retained.
- `features/` — Cache directory for extracted DINOv3 patch and CLS tensors. A cache is keyed by manifest hash, backbone name, and image size.
- `models/` — Saved training artifacts. Each run is stored as `models/<tag>/model.pt`.
- `results/` — Final JSON metrics, PNG figures, and optional per-run tracking logs.

### `src/config.py`

Provides shared infrastructure:

- locates the project root relative to this module;
- loads YAML configuration;
- fixes Python, NumPy, and PyTorch seeds;
- chooses CUDA if available, otherwise CPU;
- converts class names to filesystem-safe names;
- creates run tags: `full` or `holdout_<slug>`.

### `src/data.py`

Handles Places365 acquisition and split construction.

- Downloads missing images from the Hugging Face parquet dataset.
- Uses the parquet label names to locate likely shards for each configured class.
- Writes at most `images_per_class` JPEGs per class.
- Creates a deterministic, stratified image-level split using `cfg['seed']`.
- Writes `dataset/manifest.csv`.
- Computes a short SHA-1 fingerprint of the manifest for the `main.py` sanity check.

The split is stratified by class. It shuffles each class independently and allocates 60% train, 20% validation, and 20% test. It does not shuffle or split individual patches.

### `src/features.py`

Runs frozen DINOv3 feature extraction.

- loads `AutoImageProcessor` and `AutoModel` for the configured backbone;
- loads model weights in float16;
- resizes every image to 256×256 and converts it to tensor format;
- uses batches of 64 images by default;
- stores the CLS token and every patch token from the final hidden state;
- removes both the CLS token and register tokens before patch storage;
- verifies that the patch count equals `image_size / patch_size` squared;
- caches `{patches, cls, grid}` with patch tensors shaped approximately `[N, 256, 384]` and CLS tensors shaped `[N, 384]`.

For the configured ViT-S/16 model, 256×256 produces a 16×16 spatial grid and 256 tokens. The 384 dimension is the backbone embedding width.

The feature cache is keyed by the manifest, backbone, and image size. Loading the cache avoids re-running the backbone.

### `src/prep.py`

Acts as a shared adapter between raw data and model classes.

- `select()` — selects image indices for a split and remaps class names to consecutive labels 0..K-1. This is important for the holdout run.
- `project()` — applies PCA to batches of patch embeddings and produces `[N, P, d]` tensors.
- `save_artifacts()` — serializes metadata, PCA parameters, and model states into `model.pt`.
- `load_artifacts()` — reconstructs all classes and PCA parameters on the selected device.

### `src/models.py`

Contains all learnable model implementations. PyTorch tensors and batched processing are used so the code can run on GPU.

#### Shared model interface

The per-class GMM exposes:

- `loglik(Z)`: `[n_samples, K]` class-mixture log densities;
- `log_prior`: `[K]` scene priors;
- `log_marginal(Z)`: the marginal density $p(z)=\sum_y p(z\mid y)p(y)$.

Combining `loglik + log_prior` and applying softmax gives a posterior over scenes.

#### PCA

`PCA.fit()` centers the training patches and computes a full eigen-decomposition. `transform()` projects to the first `d` components. `ppca_loglik()` estimates a probabilistic-PCA held-out likelihood, treating discarded dimensions with a single isotropic residual variance.

PCA is fitted only on training patches. In `train.py`, the validation PPCA log-likelihood is maximized across dimensions 16, 24, 32, and 48. The selected dimension is used for patch GMM and patch logistic inputs; CLS GMM inputs remain raw 384-dimensional vectors.

#### Per-class GMM classifier

`GMM` implements EM for diagonal or full-covariance Gaussian mixtures. Initialization uses random centroids followed by ten k-means iterations.

`GMMClassifier` fits an independent GMM for every scene class. It tries all component counts in `gmm_components` and chooses the model with the lowest BIC on the class-specific training patches. Fitting is subsampled to at most 40,000 patches per class.

The class log-likelihood is the GMM mixture density for that class. This is intended to capture within-class visual diversity without assuming one Gaussian patch distribution per scene.

#### Logistic regression

`LogReg` fits softmax regression with standardized inputs.

Two variants are fitted:

- patch logistic regression on PCA-reduced individual patches;
- CLS logistic regression on raw 384-dimensional CLS tokens.

Each uses validation accuracy for best-epoch restoration.

#### Shared unlabeled GMM

A separate diagonal-covariance GMM is fitted to PCA patch vectors pooled from all scene classes, without labels. This estimates 32 reusable visual mixture components. Its responsibilities are later compared with scene labels.

#### `posterior()` and `accuracy()`

These are small shared functions for converting class log-likelihoods to posteriors and calculating class accuracy.

### `src/sequential.py`

Retired module containing no active implementation. Sequential/SPRT accumulation was removed from the project. The current informative-patch experiment is instead a single-patch selection based on minimum posterior entropy.

### `src/analysis.py`

Provides the quantitative summaries:

- `mutual_information_bits()` — a balanced-prior mutual-information lower bound from held-out cross-entropy;
- `confusion_matrix()` — true versus predicted counts;
- `reliability()` — 15-bin top-confidence calibration and expected calibration error (ECE);
- `mixture_vs_scene()` — NMI, ARI, scene distribution by GMM component, component usage, and KL divergence;
- `patch_entropy()` — posterior entropy in bits;
- `auroc()` — patch/image OOD AUROC.

`mixture_vs_scene()` maps every patch to its highest-responsibility component, without using the scene label for fitting or component assignment. It then measures whether components correspond to scenes or reusable visual structures.

For OOD AUROC, higher density or posterior confidence is treated as more in-distribution. The implementation converts that to OOD ranking by negating the scores.

### `src/plots.py`

Creates all PNG figures:

- patch and CLS-GMM confusion matrices;
- reliability/calibration plots;
- patch-posterior heatmaps over input images;
- shared-GMM component heatmap and histogram;
- entropy histograms for reusable versus scene-specific components;
- OOD score distributions.

The module forces Matplotlib's non-interactive `Agg` backend and saves at 150 dpi.

### `src/tracking.py`

Provides a thin experiment-tracking wrapper.

- tries to initialize W&B using the `tracker` settings;
- falls back to local JSON Lines logging if W&B is unavailable or disabled;
- writes scalar results to `log.jsonl`;
- uploads figures to W&B when tracking succeeds.

No part of the scientific pipeline depends on W&B being operational.

## Main experiments and interpretations

### 1. Patch-level scene classification

The test image patch tensors are flattened into individual examples. Accuracy is compared with chance $1/K$. Mutual information gives a lower-bound scale in bits, where $\log_2 K$ is the maximum in this balanced setting.

The reliability analysis checks whether predicted confidence equals empirical accuracy. The confusion matrix shows whether errors reflect visually similar scenes.

### 2. CLS-token GMM classification

One GMM per scene is fitted directly to the raw 384-dimensional CLS token of training images. At test time, each test CLS token receives a posterior over scenes. This experiment asks whether the frozen global image representation itself is well described by scene-specific mixtures.

A CLS logistic regression provides a discriminative whole-image baseline.

### 3. Most-informative patch

For each test image, the patch-GMM posterior entropy is calculated over all 256 patches:

$$
H_k=-\sum_y p(y\mid z_k)\log_2 p(y\mid z_k).
$$

The patch with minimum entropy is selected because it is the most confident patch according to label-free posterior uncertainty. Its posterior is used to classify the image. Accuracy is compared with a single randomly selected patch per image.

This is not a sequential accumulation experiment: exactly one patch is used per image.

### 4. Calibration

Calibration is reported for individual patches, selected informative patches, and CLS-GMM predictions. A smaller ECE and reliability curve closer to the diagonal indicate better calibration.

### 5. Mixture interpretation

The shared GMM does not receive scene labels during fitting. It is compared with the scene label after patch assignments are made:

- NMI and ARI measure overall agreement with scene identity;
- `p(scene | component)` shows which scenes explain each component;
- KL divergence measures how much a component differs from the dataset-wide scene distribution;
- component entropy is interpreted as whether a component appears informative or ambiguous.

Low-KL components should be distributed across many scene types and may represent reusable structures. High-KL components are concentrated in particular scenes and may represent scene-specific visual parts.

### 6. Held-out/OOD experiment

For `python train.py --holdout beach` and `python main.py --holdout beach`:

- training and validation exclude beach;
- beach patches/images are present in the manifest but are not in supervised fitting;
- test scenes other than beach act as known data;
- every beach image in the manifest is an OOD set for image- and patch-level AUROC;
- patch density and max-posterior scores are compared for patch GMM and logistic baselines;
- CLS GMM density and max-posterior AUROC are compared with CLS logistic confidence.

The held-out class is not merely hidden from the final test call. The supervised class set and PCA training population are both reconstructed without it.

## Correctness and leakage protections

The implementation contains several important safeguards:

- the manifest split is made at image level before patches are flattened;
- the model state stores the manifest hash and `main.py` aborts if it changed;
- PCA is fit on training patches only;
- GMM component selection and logistic/PCA validation use training or validation data only;
- test labels are not used to fit models or select PCA/GMM/logistic configurations;
- minimum-entropy patch selection uses only test posterior entropy and not test labels;
- held-out beach is excluded from PCA and supervised fitting where requested;

## Important implementation caveats

These are details worth reviewing in the report rather than assuming the code is automatically scientifically perfect:

1. **Test feature extraction is not perfectly separated from training in the cache workflow.** `train.py` calls `load_features()` for the entire manifest before it separately selects train/validation indices. Feature extraction itself has no scene-label fitting or fine-tuning, and the backbone is frozen, but the strict rule “test data is only touched in `main.py`” is not literally implemented. The stronger interpretation is that test labels are never used by training.
2. **Patches are not independent samples.** Adjacent patches within an image are correlated. The patch GMM may estimate patch distributions correctly, but patch accuracy should not be interpreted as accuracy across independent image observations.
3. **PCA dimension is selected by held-out PPCA likelihood.** The code does not select PCA by patch classification accuracy.
4. **PCA is subsampled.** The PCA fit and the validation patch subsample are reproducible approximations rather than exhaustive calculations over every training and validation patch.
5. **GMM covariance estimation depends on the ridge.** Candidate GMM covariances receive `reg_abs = reg * mean(X.var(0))` and diagonal or full covariance handling should be reported consistently.
6. **Logistic-regression `loglik()` is defined as `log_softmax(logit) - log_prior`.** `loglik + log_prior` restores the logistic posterior logits. This is an intentional constant-normalization convention, but it means readers should not interpret `loglik` alone as a class density for log-likelihood comparisons.
7. **NMI/ARI use hard component assignments.** The shared GMM's soft responsibilities are converted to the highest component, so the numbers do not measure all of the uncertainty in component membership.
8. **The OOD set uses all 250 held-out-class images, across manifest splits.** This is valid for an entirely unseen class experiment, but for a strict train/val/test OOD protocol it would be clearer to state that the 250 images are the held-out test population rather than only choose one existing split.
9. **The README mentions a notebook layout, but no notebook currently exists in this workspace.** This is documentation rather than part of the executable pipeline.
10. **The result directories and most image/model artifacts are gitignored and currently have no generated results.** Therefore, the code is complete as a pipeline, but the manuscript should use actual metrics and figures from a completed run and disclose compute/backend details.

## Main commands

Download/build the data:

```powershell
python -m src.data
```

Train the full model:

```powershell
python train.py --config configs/default.yaml
```

Evaluate the full model:

```powershell
python main.py --config configs/default.yaml
```

Disable tracker uploads/logging:

```powershell
python train.py --config configs/default.yaml --no-track
python main.py --config configs/default.yaml --no-track
```

Run the held-out beach experiment:

```powershell
python train.py --holdout beach --no-track
python main.py --holdout beach --no-track
```

## Updated project focus (November 2026)

This section supersedes older descriptions of LDA/QDA, shuffled-label controls, position-only models, and sequential SPRT analysis.

The current implementation has four GMM-focused goals:

1. Fit a per-class GMM to PCA-reduced individual patches and measure patch classification.
2. Fit a per-class GMM directly to raw 384-dimensional CLS tokens and measure image classification.
3. Select the lowest-posterior-entropy patch for each test image using the patch GMM, then classify the image from that one patch; random-patch accuracy is reported as a baseline.
4. Use GMM density for held-out-class OOD detection, in parallel with CLS GMM and logistic baselines.

PCA is fitted only on training patches and chooses the reduction dimension 16/24/32/48 by maximum held-out PPCA validation log-likelihood. PCA is used for the patch GMM and patch logistic baseline. It is deliberately not applied to CLS GMMs: CLS GMM inputs remain the original 384 dimensions.

The removed extra analyses are LDA, QDA, shuffled-label QDA, position-aware/position-only logistic controls, and sequential SPRT accumulation. The shared unlabeled GMM and logistic baselines remain for comparison.

---

## Overall assessment

The repository now implements a focused GMM project: frozen DINOv3 patch and CLS extraction, PPCA dimensionality selection, labeled per-class GMM classification, shared unsupervised mixture analysis, minimum-entropy patch selection, logistic baselines, and held-out OOD evaluation.

The main limitation to discuss is patch correlation within an image. The informative-patch experiment avoids treating 256 patches as sequential independent observations, while the OOD and CLS experiments remain image-level or patch-level density comparisons as appropriate.
