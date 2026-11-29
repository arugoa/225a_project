# What does a patch embedding say about the scene?

A vision model such as DINOv3 turns an image into a grid of **patch embeddings**, plus one
**CLS embedding** that summarises the whole image. This project asks how much a *single patch*
reveals about the scene it came from (beach, kitchen, highway, ...), using simple probabilistic
classifiers on top of the frozen model.

## What it does

1. Takes 15 Places365 scene classes with 250 images each, split **by image** into
   150 train / 50 validation / 50 test per class.
2. Runs every image once through frozen DINOv3 ViT-S/16 at 256×256, giving 256 patch
   embeddings and 1 CLS embedding, each 384-dimensional. The model is never fine-tuned.
3. Fits one **Gaussian mixture model (GMM) per scene** and classifies with Bayes' rule,
   `p(scene | x) ∝ p(x | scene) p(scene)`. Logistic regression is the baseline.
4. Answers five questions:

| Question | How |
|---|---|
| Can one patch identify the scene? | GMM on PCA-reduced patches |
| How does that compare with the whole image? | GMM on the raw CLS embedding |
| Does picking the right patch help? | Use only the patch with the lowest posterior entropy in each image |
| Are mixture components scenes, or shared parts? | One GMM fit to all patches without labels, then compared with the labels |
| Can an unseen scene be detected? | Train without one class and score it by `p(x)` (out-of-distribution, OOD) |

See [PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md) for method details.

## Setup

Run all commands from the repository root. A CUDA GPU is strongly recommended
(developed on an 8 GB RTX 3070 Ti, Python 3.10, torch 2.8, transformers 5.6).

```bash
pip install torch torchvision transformers datasets huggingface_hub pyarrow \
            numpy pandas scipy scikit-learn matplotlib pyyaml pillow
pip install wandb      # optional, for experiment tracking
```

The DINOv3 weights are gated on Hugging Face: request access on the
[model page](https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m), then run
`hf auth login`.

## How to run

```bash
python -m src.data                       # download 3,750 images, build dataset/manifest.csv
python train.py                          # extract features, fit models -> models/full/
python main.py                           # evaluate on test -> results/full/

python train.py --holdout beach          # OOD experiment: train without 'beach'
python main.py --holdout beach           # -> results/holdout_beach/
```

- Add `--no-track` to `train.py` or `main.py` to skip Weights & Biases. If `wandb` is not
  installed or fails to start, runs log locally to `results/<tag>/log.jsonl` anyway.
- `--config` selects a different YAML file for `train.py` and `main.py`
  (`src.data` always uses `configs/default.yaml`).
- The download can take around an hour. The first training run also caches about 740 MB of
  features in `features/`; later runs reuse them.

Each evaluation writes `metrics.json` and figures (confusion matrices, calibration curve,
patch heatmaps, mixture-component plots, and the OOD histogram for holdout runs) to
`results/<tag>/`.

## Results

Test split, one seed. Chance is 6.7% (1/15).

### Classification

| Input | Model | Accuracy | ECE | Mutual information bound (bits, max 3.91) |
|---|---|---|---|---|
| Single patch | GMM | 73.3% | 0.174 | 1.58 |
| Single patch | Logistic regression | 81.8% | 0.038 | 3.06 |
| CLS (whole image) | GMM | 87.5% | 0.117 | uninformative (−1.09) |
| CLS (whole image) | Logistic regression | 87.7% | not computed | not computed |

Patch rows are averaged over all 192,000 test patches. ECE (expected calibration error) is
the gap between confidence and accuracy; lower is better.

- One patch is already highly informative about the scene.
- The GMMs are overconfident. This inflates their cross-entropy, so their mutual information
  bound is loose, and for the CLS GMM it falls below zero and says nothing.

### Choosing the patch (patch GMM, one patch per image)

| Patch used | Accuracy |
|---|---|
| Lowest posterior entropy | 84.4% |
| One random patch (single draw) | 75.7% |
| Average over all patches | 73.3% |

Picking the most confident patch recovers most of the gap to the whole-image CLS GMM (87.5%).
It uses no labels, but all 256 patches must be scored before one can be chosen.

### Shared mixture (32 components, fit without labels)

- Agreement with scene labels is moderate: NMI 0.41, ARI 0.20.
- The 5 most scene-specific components have a mean patch entropy of 0.05 bits, against
  0.63 bits for the 5 most shared ones (Spearman correlation between specificity and
  entropy: −0.92).

### Detecting an unseen scene (`beach` held out)

AUROC for telling 250 beach images from 700 test images of the other 14 scenes
(1.0 is perfect, 0.5 is chance):

| Input | Score | AUROC |
|---|---|---|
| CLS | GMM `log p(x)` | **0.938** |
| CLS | Logistic regression max posterior | 0.902 |
| CLS | GMM max posterior | 0.815 |
| Patches, averaged per image | GMM `log p(x)` | 0.893 |
| Patches, averaged per image | Logistic regression max posterior | 0.891 |
| Patches, averaged per image | GMM max posterior | 0.753 |

For the GMMs, density `p(x)` detects the unseen scene much better than posterior confidence.

## Limitations

- One random seed and one held-out class, with 50 test images per class.
- Both search grids hit their upper edge: PCA always picks 48 dimensions, and every patch
  GMM picks 8 components. Larger values may do better.
- Patches from one image are correlated, so 192,000 test patches carry far less independent
  information than that number suggests.

## Layout

```
train.py             fit all models
main.py              evaluate on the test split
configs/             experiment settings
src/                 data, features, models, analysis, plots, tracking
dataset/             manifest.csv (committed) and images
features/ models/ results/    generated, not committed
```
