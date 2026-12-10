# What does a patch embedding say about the scene?

[GitHub repository](https://github.com/arugoa/225a_project) ·
[Four-page report (PDF)](results/report/report.pdf) ·
[Report source](results/report/report.tex)

A vision model such as DINOv3 turns an image into a grid of **patch embeddings**, plus one
**CLS embedding** that summarises the whole image. This project asks how much a *single patch*
reveals about the scene it came from (beach, kitchen, highway, ...), using probabilistic
classifiers on top of the frozen model. A final-layer patch token has attended to the full
image, so this measures information in a contextual embedding, not an independently encoded crop.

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

The reference environment is Python 3.10 on Linux with an 8 GB RTX 3070 Ti. A CUDA GPU
is strongly recommended; CPU execution is supported but substantially slower. Dependencies
are pinned in `requirements.txt`. Commands below use `python3` and run from the repository root.

```bash
git clone https://github.com/arugoa/225a_project.git
cd 225a_project
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip setuptools wheel
python3 -m pip install -r requirements.txt
```

For CUDA 12.6, install the GPU wheels before the remaining requirements:

```bash
python3 -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126
python3 -m pip install -r requirements.txt
```

DINOv3 weights require access to the [gated model checkpoint](https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m).
Request access with your Hugging Face account, accept the model terms, then authenticate locally:

```bash
hf auth login
```

## Reproduce in a notebook

Open [notebooks/reproduce_report.ipynb](notebooks/reproduce_report.ipynb), or
[open it in Colab](https://colab.research.google.com/github/arugoa/225a_project/blob/main/notebooks/reproduce_report.ipynb).
Select a GPU runtime and run the cells in order. The notebook clones the repository when
needed, creates an isolated Python 3.10 environment, installs dependencies, requests gated-model
credentials, downloads data, trains and evaluates both experiments, compares results with the
reference metrics, regenerates figures, and compiles the four-page PDF. It also saves a ZIP
bundle with the results and environment information. Existing feature caches are reused;
both training runs execute again. The notebook kernel itself needs only Python and IPython.

## Reproduce the experiments

Run these in order to download the images, extract frozen features, fit every probe, and
evaluate both experiments. `--no-track` keeps logging local and requires no Weights & Biases account.

```bash
python3 -m src.data
python3 train.py --no-track
python3 main.py --no-track
python3 train.py --holdout beach --no-track
python3 main.py --holdout beach --no-track
```

The download can take about an hour. Feature extraction caches about 740 MB in `features/`;
the holdout experiment reuses those frozen features but refits PCA and all probes without beach.
The manifest records a deterministic image split. The downloader selects the first available
images per class, then splits them; it does not uniformly sample the entire Places365 dataset.

Training writes `models/full/model.pt` and `models/holdout_beach/model.pt`.
Evaluation writes `metrics.json`, `log.jsonl`, and figures under `results/full/` and
`results/holdout_beach/`: confusion matrices, calibration curves, patch heatmaps, mixture
analyses, and OOD score histograms. Each holdout score compares all 250 beach images against
700 known-class test images. Patch OOD scores are averaged per image.

- `--config path/to/config.yaml` selects training/evaluation settings. Data preparation uses
  `configs/default.yaml`; edit it before downloading if changing the dataset.
- To enable optional remote tracking, install `wandb` and omit `--no-track`.
- Cached features are keyed by the manifest, backbone, and image size. Evaluation checks the
  manifest against the trained model. After changing the data or configuration, rerun training
  before evaluation; different hyperparameter settings overwrite the same experiment tag.
- The reported numbers use seed 0. Device and library differences can change numerical results;
  setting a seed does not guarantee identical results across hardware.

## Build the report

The checked-in [PDF](results/report/report.pdf), LaTeX source, three vector figures, and
metric snapshots let readers inspect the reference run without downloading data or weights.
The report is **four pages including references**, covering the problem, probabilistic methods,
contributions, results, limitations, and implications. It links back to this repository.

Install a LaTeX distribution with `pdflatex` and the packages used by `report.tex`.
For Debian/Ubuntu:

```bash
sudo apt-get install texlive-latex-base texlive-latex-extra texlive-fonts-recommended lmodern poppler-utils
bash results/report/build.sh
pdfinfo results/report/report.pdf
```

To regenerate every report figure from a completed experiment run, then compile:

```bash
python3 results/report/make_figures.py
bash results/report/build.sh
```

Figure generation reads the saved models, cached features, manifest, and both metric files.
The report's numerical table and prose describe the reference run; if changing experimental
settings, update those values and interpretations in `report.tex` to match the new metrics.
The build script compiles twice to resolve references and rejects PDFs longer than four pages.

## Results

Test split, one seed. Chance is 6.7% (1/15).

### Classification

| Input | Model | Accuracy | ECE | Mutual information bound (bits, max 3.91) |
|---|---|---|---|---|
| Single patch | GMM | 73.3% | 0.174 | 1.58 |
| Single patch | Logistic regression | 81.8% | 0.038 | 3.06 |
| CLS (whole image) | GMM | 87.5% | 0.117 | uninformative (−1.09) |
| CLS (whole image) | Logistic regression | 87.7% | 0.049 | 3.29 |

Patch rows are averaged over all 192,000 test patches. ECE (expected calibration error) is
the occupancy-weighted absolute gap between confidence and accuracy across 15 bins; lower is better.
The patch rows use the same PCA-reduced features for both probes. A negative information bound
is vacuous: mutual information itself cannot be negative. The reported `I_LB` is the
test-set estimate of a lower bound, computed as prior label entropy minus average
cross-entropy. `K` is the number of classes; `N` is the number of evaluated predictions,
so `1/N` averages the summed log-loss. This quantity depends on the fitted classifier;
it is not an exact measurement of the embedding's mutual information. A bit is the
information needed to distinguish two equally likely possibilities; base-2 logarithms
express label uncertainty in these units. These bits do not describe memory size or
embedding dimensionality.

- One patch is already highly informative about the scene.
- The GMMs are overconfident. This inflates their cross-entropy, so their mutual information
  bound is loose, and for the CLS GMM it falls below zero and says nothing.

### Choosing the patch (patch GMM, one patch per image)

| Patch used | Accuracy |
|---|---|
| Lowest posterior entropy | 84.4% |
| One random patch (single draw) | 75.7% |
| Mean accuracy of individual patches | 73.3% |

Picking the most confident patch recovers most of the gap to the whole-image CLS GMM (87.5%).
It uses no labels, but all 256 patches must be scored before one can be chosen.

### Shared mixture (32 components, fit without labels)

- Agreement with scene labels is moderate: NMI 0.41.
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
features/ models/    local feature cache and fitted models (not committed)
results/full/ results/holdout_beach/    metric snapshots; other run outputs stay local
results/report/      report.tex, report.pdf, vector figures, build and plotting scripts
requirements.txt     pinned Python dependencies
```

## References

Methods, datasets, and software are cited in the report. Principal sources:

- Siméoni et al., [DINOv3](https://arxiv.org/abs/2508.10104), 2025;
  [ViT-S/16 checkpoint](https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m).
- Zhou et al., [Places: A 10 Million Image Database for Scene Recognition](https://doi.org/10.1109/TPAMI.2017.2723009), 2018;
  [256 px dataset distribution](https://huggingface.co/datasets/ljnlonoljpiljm/places365-256px).
- Tipping and Bishop, [Probabilistic Principal Component Analysis](https://doi.org/10.1111/1467-9868.00196), 1999.
- Dempster, Laird, and Rubin, [Maximum Likelihood from Incomplete Data via the EM Algorithm](https://doi.org/10.1111/j.2517-6161.1977.tb01600.x), 1977.
- Schwarz, [Estimating the Dimension of a Model](https://doi.org/10.1214/aos/1176344136), 1978.
- Guo et al., [On Calibration of Modern Neural Networks](https://proceedings.mlr.press/v70/guo17a.html), 2017.
- Barber and Agakov, [Information Maximization in Noisy Channels: A Variational Approach](https://proceedings.neurips.cc/paper/2003/hash/a6ea8471c120fe8cc35a2954c9b9c595-Abstract.html), 2003.
- Nalisnick et al., [Do Deep Generative Models Know What They Don't Know?](https://arxiv.org/abs/1810.09136), 2019.
