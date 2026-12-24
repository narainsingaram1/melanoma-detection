# 🔬 Melanoma Detection with GAN-Based Class Balancing

[![CI](https://github.com/narainsingaram1/melanoma-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/narainsingaram1/melanoma-detection/actions/workflows/ci.yml)

**[▶ Live demo](https://narainsingaram1.github.io/melanoma-detection/)**: upload a dermoscopy image and get calibrated class probabilities, a "refer to a dermatologist" check and a Grad-CAM map. The model runs in your browser, so images never leave your device.

Classifies dermoscopy photos into seven skin-lesion types. The current model is a 15M-parameter ConvNeXt-Nano trained on two datasets and taught by three larger models. The project began as a study of GAN-based class balancing on **HAM10000**; that work is kept below as v1 to v3.

## 🏆 Current model (v4)

Same 1,502 HAM10000 test images for both models, no lesion shared with training, 95% lesion-level bootstrap intervals in brackets:

| | Current: ConvNeXt-Nano, distilled | Previous: EfficientNet-B0 |
|---|---|---|
| Melanoma AUROC | **0.951** [0.932, 0.968] | 0.912 [0.885, 0.936] |
| Macro AUROC | **0.983** [0.978, 0.988] | 0.961 [0.952, 0.969] |
| Melanoma sensitivity at 90% specificity | 0.820 [0.739, 0.903] | 0.731 [0.619, 0.824] |
| Accuracy of the top class | **87.9%** | 82.6% |
| Balanced accuracy of the top class | **77.6%** | 71.0% |
| Melanomas flagged by triage | **97.0%** | 95.2% |
| Benign lesions cleared by triage | 65.2% | 64.5% |
| Calibration error (lower is better) | 0.032 | **0.020** |

The sensitivity gain is not statistically clear (paired difference 0.090, interval -0.005 to 0.194).

**On photos from elsewhere it is weaker**, with the same settings:

| Test set | Images | Melanoma AUROC | Melanomas flagged | Benign cleared |
|---|---|---|---|---|
| HAM10000 | 1,502 | 0.951 | 97.0% | 65.2% |
| BCN20000 (Barcelona; other lesions were used in training) | 1,864 | 0.887 | 85.2% | 61.7% |
| Other ISIC 2019 images (never trained on) | 2,903 | 0.876 | 90.4% | 60.7% |

**How it was built**

1. **More data:** 16,286 training images from HAM10000 and BCN20000, split by lesion, with near-duplicates of held-out images removed. The loss is adjusted for each source's class mix ([`src/multi_site.py`](src/multi_site.py)).
2. **Three teachers:** ConvNeXt-Base at 384 px and DINOv2-Base at 280 and 378 px, chosen on validation data.
3. **Distillation:** the small model learns from the teachers' averaged predictions. On HAM10000 it matches a combination of seven large models (melanoma AUROC 0.951 vs 0.949). On the other two sets the seven are better on some measures. The website's model (seed 0) was chosen on validation data. To check the teachers' effect, the same model was then trained with and without them on three seeds. The gain is small, but it was positive for every seed on every test set ([`experiments/paper_stats.py`](experiments/paper_stats.py)):

   | Melanoma AUROC, mean of three runs | Without teachers | Distilled | Gain, 95% interval |
   |---|---|---|---|
   | HAM10000 | 0.940 | 0.949 | +0.010 [0.003, 0.018] |
   | BCN20000 | 0.873 | 0.885 | +0.012 [0.003, 0.021] |
   | Other ISIC 2019 images | 0.857 | 0.874 | +0.017 [0.010, 0.025] |

   The intervals cover the choice of test lesions, not variation between training runs. On BCN20000 one seed gained only 0.002. The website's run has the highest melanoma AUROC of the three distilled runs on each test set, by at most 0.006.
4. **Safety settings:** temperature scaling and conformal thresholds are fitted on HAM10000 validation images.

**Known limits:** the check for non-skin pictures catches 89% of ordinary photos but only 45% of text pages and 35% of drawings with coloured shapes. It also wrongly rejects 19 of the 1,502 test lesions, including 7 of 21 vascular lesions (no melanomas). Test sets were looked at in several rounds of this project, so treat small differences with caution.

```bash
pip install timm onnx onnxruntime markdown
python -m scripts.build_kaggle --user <kaggle-username>        # training jobs (free Kaggle GPUs)
python -m experiments.pick_round                                # choose models on validation data only
python -m experiments.small_test                                # test results -> results/cloud_distil/small_test.json
python -m experiments.paper_stats                               # three-seed comparison, triage rules -> results/paper_stats.json
python -m scripts.build_kaggle_web --user <kaggle-username>    # features and prepared test photos
python -m scripts.build_web_next                                # website model, settings and Results page
python -m http.server 8766 --directory web_next                 # local preview
```

Image data and weights are not in this repository. The trained browser model is served from the `gh-pages` branch. Training data: HAM10000 (Tschandl et al., 2018) and BCN20000 (Combalia et al., 2019), both CC BY-NC 4.0, so non-commercial use only.

## 📋 Table of Contents

- [Current model (v4)](#-current-model-v4)
- [Overview](#overview)
- [Dataset](#dataset)
- [Architecture](#architecture)
- [Results](#results)
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Technical Details](#technical-details)

## 🎯 Overview

### The Problem
Skin cancer datasets suffer from severe class imbalance — melanoma (the most dangerous type) has far fewer training samples than common benign lesions. A naive classifier gets "lazy" and defaults to predicting the majority class, achieving deceptively high accuracy while failing to detect the cases that matter most.

### The Solution
This project implements a 5-phase pipeline:
1. **Baseline CNN** — Custom architecture to establish benchmark performance
2. **Transfer Learning** — EfficientNet-B0 fine-tuning for improved feature extraction
3. **GAN Augmentation** — Conditional DCGAN generates synthetic melanoma/dermatofibroma images to balance training data
4. **Explainability** — Grad-CAM visualizations show which image regions drive predictions
5. **Deployment** — Gradio web interface for interactive diagnosis

## 🧪 v2: Leakage-free evaluation & controlled ablation

The v1 numbers in `results/*.json` used an **image-level** split. HAM10000 has ~10k
images of ~7.5k lesions, so photos of the same lesion landed in both train and test,
which inflates test scores (`python -m experiments.leakage_report` quantifies this).
v2 fixes the methodology:

| | v1 | v2 |
|---|---|---|
| Split | random by image | **stratified by `lesion_id`** (no lesion in two splits; unit-tested) |
| Comparison | different recipe per model | **identical recipe**, only the imbalance strategy changes |
| Seeds | 1 | 1 so far (seed 0); the runner supports several, reported as mean ± std |
| Metrics | accuracy, macro F1 | + **balanced accuracy, macro AUROC, melanoma sensitivity @ 90% specificity**, lesion-level **bootstrap 95% CIs** |
| Synthetic data | raw Tanh output in [-1, 1] fed to an ImageNet-normalized classifier | converted to pixels → same augmentation + normalization as real images |
| GAN quality | not measured | **FID / KID** per class vs. a real-vs-real reference |

Variants (`experiments/run_ablation.py`): `plain` (unweighted CE), `weighted_loss`
(class-weighted CE), `oversample` (class-balanced sampler), `dcgan` (weighted CE +
3,000 synthetic mel/df images), `baseline_cnn` (custom CNN reference). `dcgan` vs.
`weighted_loss` isolates the effect of the GAN.

```bash
python download_data.py
python -m experiments.leakage_report            # v1 leakage stats -> results/leakage_report.json
python -m experiments.run_ablation --smoke      # 1-minute pipeline check
python -m experiments.run_ablation              # full run -> results/ablation/summary.md
python -m pytest                                # split / metric / GAN unit tests
```

Model selection uses validation balanced accuracy for every variant (validation loss
is not comparable across weighted and unweighted losses).

## 🚀 Deployment

```
trained run ──► scripts/build_release.py ──► models/
                 • temperature scaling (calibration)        model_info.json  (committed)
                 • Mahalanobis OOD detector                  ood_stats.npz
                 • ONNX export (+ INT8 attempt)              classifier_fp32.onnx / classifier.pth
                 • accuracy + CPU latency per engine
models/ ──► api/main.py   FastAPI + ONNX Runtime (Docker, no PyTorch)
        └─► app.py        Gradio UI + Grad-CAM (Hugging Face Spaces)
```

**Safeguards for public use:** calibrated probabilities; rejection of non-lesion images
(Mahalanobis distance on penultimate features, threshold set on validation lesions);
10 MB upload limit; per-IP rate limiting; images processed in memory and never stored;
disclaimer on every response. Full numbers: `results/release_report.json`.

```bash
# 1. Build release artifacts from a trained run
python -m scripts.build_release --run results/ablation/<variant>/seed0 --ood-dir <folder of non-lesion photos>

# 2a. REST API (ONNX Runtime)
uvicorn api.main:app --port 8000            # or: docker build -t melanoma-api . && docker run -p 8000:8000 melanoma-api
curl -F "file=@assets/samples/mel_ISIC_0024367.jpg;type=image/jpeg" localhost:8000/predict

# 2b. Gradio demo -> Hugging Face Spaces
python app.py                                # local
bash scripts/make_space.sh && hf upload <user>/melanoma-detection build/hf_space . --repo-type space
```

### Browser demo (GitHub Pages)

The live site is `web_next/` (v4, see the top of this page). This section describes the previous version, kept in `web/`: a static site that runs the model with ONNX Runtime Web, so it
needs no server and costs nothing to host. `scripts/build_web.py` exports one ONNX graph
that returns calibrated probabilities, the Mahalanobis OOD score and an exact Grad-CAM map
for each class (the head after the last conv block is pool → Linear → ReLU → Linear, so the
gradient has a closed form). It then checks all three outputs against the PyTorch app on the
sample images. `web/app.js` ports Pillow's bilinear resize, so browser and Python inputs are
identical.

```bash
python -m scripts.build_web                  # web/model/lesion.onnx, web/data/, web/samples/
python -m http.server 8765 --directory web   # local preview
# deploy: push the site folder's contents (plus an empty .nojekyll, without web_next/check/) to gh-pages
```

CI (`.github/workflows/ci.yml`) runs the split, metric, GAN and API tests on every push.

### Why the v3 demo served `plain`, not `dcgan`

`dcgan` has the best balanced accuracy (0.804 vs 0.754 for `weighted_loss`), but its
DCGAN images are far from realistic (FID 349 vs a real-vs-real reference of 68), and
training on them taught the classifier that noise-like textures are lesions. At the same
OOD threshold, `dcgan` rejects only ~58% of random-noise images and ~56% of non-lesion
photos, and labels most of the noise it accepts as melanoma or dermatofibroma; `plain`
rejects 100% and 92%. `plain` also has the best macro AUROC (0.961) and melanoma
sensitivity at 90% specificity (0.701), so it is the safer model for a public demo.
Better generative models (StyleGAN2-ADA, diffusion) are the planned fix for the GAN path.

## 🛡️ v3: Conformal triage, a guarantee on missed cancers

A top-1 label hides how unsure the model is. Referring only when the v3 model's top class
is malignant catches **60% of test melanomas**: a melanoma at 47% next to a nevus at 48% is cleared. v3 adds **class-conditional split conformal prediction**
([`src/conformal.py`](src/conformal.py)). Each class *c* gets its own threshold *q<sub>c</sub>*,
fitted only on validation images of class *c*. The prediction set is every class with
1 − p<sub>c</sub>(x) ≤ q<sub>c</sub>, and it carries a finite-sample guarantee:

> if a lesion's true class is *c*, then *c* is in its set with probability ≥ 1 − α<sub>c</sub>

Because the guarantee holds per class, it can be stricter for the dangerous classes
(α = 0.05 for mel/bcc/akiec, 0.10 for the benign ones). A marginal guarantee would let rare
cancers be under-covered. **Triage rule:** an image is *low risk* only if its set holds no
malignant or pre-malignant class; otherwise it is referred. Results on the held-out test split,
with lesion-level bootstrap 95% CIs:

| v3 model (EfficientNet-B0, `plain`) | Melanomas referred | All malignant referred | Benign cleared |
|---|---|---|---|
| refer if the top class is malignant | 59.9% | 71.7% | 92.9% |
| one threshold on total malignant probability, set on validation | 94.6% | 96.9% | 67.7% |
| **conformal triage** (α 0.10 / 0.05) | **95.2%** [91.7, 98.2] | **97.2%** [95.1, 99.0] | **64.5%** [61.4, 67.8] |

The gain comes from choosing a sensitive operating point: a single calibrated threshold triages
about as well as the sets, which add a list of plausible diagnoses. The guarantee is an average, not
a promise for one test set: melanoma was in its set for 92.2% of test images. Over 2,000 random
re-splits by lesion, mean coverage matches the targets (mel 0.951, akiec 0.961, bcc 0.954, nv 0.901
at a 0.90 target). It assumes new images resemble the calibration images and does not
hold elsewhere. For the v4 model on other sources, see the top of this page. Code: [`experiments/audit_conformal_claims.py`](experiments/audit_conformal_claims.py). The browser demo shows the set and the triage verdict for every image.
`results/conformal/deployed/` has the full grid of α values, the triage trade-off curve and a
selective-prediction curve.

```bash
python -m experiments.conformal_report --source deployed --name deployed
python -m pytest tests/test_conformal.py   # coverage guarantee checked by simulation
```

## 📊 Dataset

**HAM10000** — "Human Against Machine with 10,000 training images"

| Class | Full Name | Count | Type |
|-------|-----------|-------|------|
| nv | Melanocytic Nevi | ~6,705 | Benign (majority) |
| mel | Melanoma | ~1,113 | **Malignant (rare)** |
| bkl | Benign Keratosis | ~1,099 | Benign |
| bcc | Basal Cell Carcinoma | ~514 | Malignant |
| akiec | Actinic Keratoses | ~327 | Pre-malignant |
| vasc | Vascular Lesions | ~142 | Benign |
| df | Dermatofibroma | ~115 | **Benign (rare)** |

- **Source**: [Kaggle - HAM10000](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000)
- **Publication**: Tschandl et al., "The HAM10000 dataset", Scientific Data, 2018

## 🏗 Architecture

### Baseline CNN
4 convolutional blocks with BatchNorm, Dropout, and Global Average Pooling.
```
Conv(3→32) → BN → ReLU → Conv(32→32) → BN → ReLU → MaxPool → Dropout(0.25)
Conv(32→64) → BN → ReLU → Conv(64→64) → BN → ReLU → MaxPool → Dropout(0.25)
Conv(64→128) → BN → ReLU → Conv(128→128) → BN → ReLU → MaxPool → Dropout(0.25)
Conv(128→256) → BN → ReLU → Conv(256→256) → BN → ReLU → MaxPool → Dropout(0.25)
GlobalAvgPool → FC(256→128) → ReLU → Dropout(0.5) → FC(128→7)
```

### Transfer Learning (EfficientNet-B0)
- Pre-trained on ImageNet
- Two-stage fine-tuning: classifier head first, then full network
- Custom head: Dropout → FC(1280→512) → ReLU → Dropout → FC(512→7)

### Conditional DCGAN
- **Generator**: Latent vector (z=100) + class embedding → 5 transposed conv blocks → 224×224×3 image
- **Discriminator**: Image + class embedding → 5 conv blocks → Real/Fake prediction
- Label smoothing for training stability

## 📈 Results

Results are saved to `results/` directory including:
- Per-class precision, recall, F1-score
- Confusion matrices for all models
- Training curves
- Model comparison charts
- Grad-CAM visualizations

## 🚀 Installation

```bash
# Clone or navigate to the project
cd melanoma-detection-gan

# Install dependencies
pip install -r requirements.txt

# Download dataset
python download_data.py
```

## 💻 Usage

### Run All Phases (Recommended)
```bash
python run_all.py
```
This runs Phases 1-4 sequentially and saves all results.

### Run Individual Phases
```bash
# Phase 1: Baseline CNN
python -m src.train_baseline

# Phase 2: Transfer Learning
python -m src.train_transfer

# Phase 3: GAN + Augmented Retraining
python -m src.train_gan

# Phase 4: Grad-CAM (requires trained model)
python -m src.gradcam
```

### Launch Web Demo (Phase 5)
```bash
python app.py
```
Open `http://localhost:7860` in your browser.

## 📁 Project Structure

```
melanoma-detection-gan/
├── app.py                    # Gradio web interface (Phase 5)
├── run_all.py                # Master script (Phases 1-4)
├── download_data.py          # Dataset download script
├── requirements.txt          # Dependencies
├── README.md                 # This file
├── data/
│   └── ham10000/             # Symlink to HAM10000 dataset
├── src/
│   ├── __init__.py
│   ├── utils.py              # Shared constants and utilities
│   ├── dataset.py            # Data loading and preprocessing
│   ├── baseline_cnn.py       # Custom CNN architecture
│   ├── transfer_model.py     # EfficientNet-B0 transfer model
│   ├── dcgan.py              # DCGAN Generator + Discriminator
│   ├── gradcam.py            # Grad-CAM implementation
│   ├── evaluate.py           # Metrics and visualization
│   ├── train_baseline.py     # Phase 1 training
│   ├── train_transfer.py     # Phase 2 training
│   └── train_gan.py          # Phase 3 training
└── results/                  # All outputs (models, plots, metrics)
    ├── best_baseline.pth
    ├── best_transfer.pth
    ├── best_gan_augmented.pth
    ├── generator.pth
    ├── *_confusion_matrix.png
    ├── *_training_curves.png
    ├── model_comparison.png
    ├── gradcam_transfer/
    ├── gradcam_baseline/
    └── gradcam_gan_augmented/
```

## 🔧 Technical Details

### Training Configuration
- **Image size**: 224×224
- **Batch size**: 32
- **Optimizer**: Adam (lr=1e-3 for baseline, 1e-4 for fine-tuning)
- **Loss**: Class-weighted CrossEntropyLoss
- **Augmentation**: Random flip, rotation, color jitter
- **Early stopping**: Patience=10

### Key Design Decisions
1. **Class-weighted loss** compensates for imbalance without oversampling
2. **Two-stage transfer learning** prevents catastrophic forgetting of pretrained features
3. **Conditional GAN** generates class-specific images rather than random samples
4. **Label smoothing** in GAN training prevents discriminator overconfidence
5. **Stratified splits** ensure class distribution is preserved in train/val/test

### Hardware
- Optimized for Apple Silicon (MPS) with CUDA and CPU fallback
- Training times vary by hardware (expect ~30-60 min total on MPS)

## 📚 Keywords

CNN • Transfer Learning • GANs • Generative Modeling • Class Imbalance • Medical Imaging • Model Evaluation • Precision/Recall/F1 • Explainable AI (Grad-CAM) • PyTorch • Data Augmentation • EfficientNet • DCGAN • Deployment

## ⚠️ Disclaimer

This project is for educational and research purposes only. It is NOT a medical diagnostic tool. Always consult a qualified healthcare professional for medical advice.
