# NYC Landmark Recognizer

Take a photo of a building in Manhattan and find out which landmark it is.

This project trains image classifiers that recognize **12 New York City landmarks**. It also
measures how much ImageNet pretraining helps, compared with training from scratch. It is the
final project for **COMS W4995 Deep Learning for Computer Vision** (Columbia University, Fall 2026).

🎬 **Video presentation and demo (3 min):** https://youtu.be/V2vOKYJ8NOI

📄 **Report:** ICML format, submitted on Canvas.

## Quick start

Everything needed is in this repository, **including the dataset** (2,472 images, about 330 MB, in
`data/raw/`):

```bash
git clone https://github.com/ccf1519/nyc-landmark-recognizer.git
cd nyc-landmark-recognizer
pip install -r requirements.txt          # 1. install the packages
jupyter nbconvert --to notebook --execute train.ipynb --output train_executed.ipynb --ExecutePreprocessor.timeout=-1
                                         # 2. train and evaluate all four models (about 19 min on a laptop GPU)
python scripts/predict.py my_photo.jpg   # 3. name the landmark in any photo (uses the trained models)
```

`train.ipynb` is saved with all outputs of the run in the report, so the results can be read on
GitHub without running anything (`train.pdf` is the same notebook as PDF). Details for each step
are under [How to run](#how-to-run).

| | | | |
|---|---|---|---|
| 30 Hudson Yards | Brooklyn Bridge | Chrysler Building | Alexander Hamilton U.S. Custom House |
| Empire State Building | Flatiron Building | Grand Central Terminal | Guggenheim Museum |
| NYPL Main Branch | One World Trade Center | St. Patrick's Cathedral | Woolworth Building |

## Overview

1. **Dataset.** 4,580 openly licensed photos were collected from
   [Wikimedia Commons](https://commons.wikimedia.org). They were cleaned to **2,472 exterior
   photos from 1,146 photographers**:
   - exact and near-exact copies were removed with perceptual hashing;
   - every image was reviewed by hand (no interiors, events, close-up details, distant skylines or
     historic prints);
   - classes were balanced (at most 250 images per class and 40 per photographer);
   - edited copies of the same photo uploaded under different names (crops, HDR or B&W versions)
     were found with SIFT matching + RANSAC and removed after a side-by-side check
     (19 images).
2. **Split by photographer.** Train, validation and test (about 70/15/15) are **split by
   photographer** (keys derived from the Commons author field, with name variants such as
   "Photograph by X" / "X from City" merged), so no photographer key appears in more than one
   split. The held-out folds are chosen so that every class is tested on several photographers.
3. **Models**, all with the **same 30-epoch budget**:
   - a small CNN trained from scratch (baseline, 1.2M parameters);
   - ResNet-50 trained from scratch (same architecture as below, random weights), to compare
     training from scratch with fine-tuning;
   - ResNet-50 and EfficientNet-B0, pretrained on ImageNet and fine-tuned in two stages: 10 epochs
     training only the new head, then 20 epochs fine-tuning the last blocks.
4. **Evaluation.** Top-1/top-3 accuracy, per-class recall, confusion matrices, confidence intervals
   that resample photographers, McNemar tests, a **robustness test** with 9 synthetic
   phone-photo corruptions (blur, darkness, occlusion, …), and **Grad-CAM** to see where the
   models look.

## Results

| Model | Params | Test top-1 | Test top-3 | Mean accuracy under corruptions | Train time* |
|---|---|---|---|---|---|
| SmallCNN (scratch) | 1.2M | 80.4% | 96.5% | 65.4% | 4.3 min |
| ResNet-50 (scratch) | 23.5M | 71.6% | 92.4% | 57.2% | 8.5 min |
| **ResNet-50 (fine-tuned)** | 23.5M | **96.8%** | **98.8%** | **91.7%** | 4.1 min |
| EfficientNet-B0 (fine-tuned) | 4.0M | 95.6% | 99.1% | 87.2% | 1.9 min |

\*30 epochs on an Apple M5 Pro laptop GPU (MPS). The test set has 342 photos by
177 photographers; 95% confidence intervals are in the report.

- **Fine-tuning vs. training from scratch.** The same ResNet-50 is 25.1 points more accurate when
  fine-tuned from ImageNet weights than when trained from scratch (95% CI 20.4–30.9). Trained from
  scratch, it is even 8.8 points *worse* than the 1.2M-parameter SmallCNN: on this little data, a large
  network only pays off with pretrained features. (The two ResNet-50 runs also differ in their training
  schedule, so this compares training strategies, not only initial weights.)
- **Convergence.** The pretrained models pass 70% validation accuracy after 2 epochs; the best
  scratch model needs 19. Fine-tuning the last blocks (from epoch 11) adds 13.2–16.4 points over the best
  head-only checkpoint.
- **ResNet-50 vs. EfficientNet-B0:** the difference on clean photos is not significant (McNemar
  p = 0.45; 95% CI of the difference -1.2 to 3.6 points), but ResNet-50 is more robust under all
  nine corruptions, most of all blur (81.3% vs. 67.3%).
  EfficientNet-B0 is 2.2× faster to train and has 2.5× higher throughput.
- **Grad-CAM** shows that ResNet-50 looks at the building itself (the Chrysler crown, the Empire State
  spire, the Grand Central clock) on correctly classified photos, and often at neighboring buildings
  when it errs; see the report.

## Repository layout

```
README.md
requirements.txt             # exact package versions used for the report
train.ipynb                  # the whole experiment: data split, training, evaluation, figures
                             #   (saved with all outputs of the run in the report)
train.pdf                    # the same notebook as PDF
landmark_data.py             # image loading (EXIF-aware), Dataset class, the 9 test corruptions
data/raw/<class>/*.jpg       # the dataset: 2,472 images, one folder per landmark
data/raw/credits.csv         # title, author, license and source page of every image
scripts/predict.py           # name the landmark in your own photos (command line)
scripts/benchmark_inference.py   # parameters, GFLOPs, latency and throughput of the four models
```

Running the notebook creates `results/` (model weights, metrics, predictions, figures).

## How to run

### 1. Install

The results were produced with Python 3.15 and the exact versions in `requirements.txt`; recent
versions of the same packages should also work.

```bash
pip install -r requirements.txt
```

The code runs on an **NVIDIA GPU (CUDA)**, an **Apple-silicon GPU (MPS)**, an **Intel GPU (XPU)**,
or the **CPU**, and picks the best one automatically. The first line of the notebook's output says
which one it is using.

### 2. The dataset

The 2,472 images are already in `data/raw/<class>/`, with `data/raw/credits.csv` (author, license
and photographer of each image, used for the photographer-grouped split). Nothing needs to be
downloaded.

### 3. Train and evaluate (about 19 minutes of training on a laptop GPU)

```bash
jupyter nbconvert --to notebook --execute train.ipynb --output train_executed.ipynb --ExecutePreprocessor.timeout=-1
python scripts/benchmark_inference.py
```

You can also open `train.ipynb` in Jupyter and run all cells. All outputs go to `results/`:
- model weights (`*.pt`);
- `results_table.csv`, `metrics.json` and `convergence_table.csv`;
- `history.csv` (every epoch of every model);
- `per_class_test_metrics.csv`, `confusion_counts_*.csv`, `test_predictions.csv` and
  `test_probs_*.csv` (all class probabilities);
- `test_uncertainty.csv` and `pairwise_tests.csv` (confidence intervals, McNemar tests);
- `robustness_corruptions.csv`;
- all figures.

Useful options, set in front of the command:

| Option | Effect |
|---|---|
| `QUICK_RUN=1` | Tiny 1-epoch run to check everything works end to end (about 2 minutes; not for results) |
| `DEVICE=cpu` | Force a device (`cuda`, `mps`, `xpu` or `cpu`) instead of automatic detection |
| `RESULTS_DIR=results/my_run` | Write this run's outputs to another folder |
| `PYTORCH_ENABLE_MPS_FALLBACK=1` | On a Mac: run any operation MPS does not support on the CPU instead of failing |

Training settings (epochs, learning rates, class balancing, early stopping) are in the `CFG`
dictionary at the top of the notebook.

### 4. Recognize your own photos

After training:

```bash
python scripts/predict.py my_photo.jpg
```

Example output:

```
my_photo.jpg:
  Custom House                99.9%
  NYPL Main Branch             0.1%
  St. Patrick's Cathedral      0.0%
```

Options:
- `--model efficientnet_b0`, `--model resnet50_scratch` or `--model smallcnn` to use another
  trained model;
- `--top 5` to show more guesses.

Phone photos are rotated correctly (EXIF). iPhone `.HEIC` files work if `pillow-heif` is installed.

To test the models on a set of your own photos, put them in `data/own_test/<class>/`, using the
class folder names from `data/raw/`. The notebook then evaluates them automatically (section 9.1).

## Data and credits

- **Images:** all images come from Wikimedia Commons under free licenses: Creative Commons BY or
  BY-SA (2,269 images), CC0 or public domain (199), and a few others (Free Art License,
  GFDL 1.2, attribution-only; 4 images). They are redistributed here (resized to 640 px wide)
  under those licenses: the title, author, license and source page of every image are listed in
  [`data/raw/credits.csv`](data/raw/credits.csv). Each image keeps its own license; it is not
  covered by any license of the code.
- **Pretrained weights:** ImageNet weights from [torchvision](https://pytorch.org/vision/)
  (ResNet-50: He et al., 2016; EfficientNet-B0: Tan & Le, 2019).
- **Methods:** Grad-CAM (Selvaraju et al., 2017); corruption-robustness evaluation in the style of
  Hendrycks & Dietterich (2019); SIFT (Lowe, 2004) and RANSAC (Fischler & Bolles, 1981) for the
  duplicate search. Full references are in the report.


## Author

Clark Chen, Columbia University (individual project).
