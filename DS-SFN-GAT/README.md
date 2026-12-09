<div align="center">

# DS-SFN-GAT

### A Dual-Stream Spatial-Frequency Network with Graph Attention Fusion for Robust Detection of AI-Generated Images

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Dataset](https://img.shields.io/badge/Dataset-CIFAKE-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24450808.svg)](https://doi.org/10.5281/zenodo.24450808)

**Shaila Sharmin · Sultanul Arifeen Hamim · Sultan Alfarhood · Mohammad Firoz Mridha · Dunren Che · Tessema Mengistu · Mejdl Safran**

</div>

---

## Code Availability

| | |
|---|---|
| **GitHub repository** | https://github.com/Arifeenhamim/DS-SFN-GAT |
| **Archived version (Zenodo DOI)** | https://doi.org/10.5281/zenodo.24450808 |
| **Dataset (CIFAKE, Kaggle)** | https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images |

This repository contains the full code used to produce the results reported in the manuscript submitted to *PeerJ Computer Science*.

---

## Table of Contents

1. [Title](#1-title)
2. [Description](#2-description)
3. [Dataset Information](#3-dataset-information)
4. [Code Information](#4-code-information)
5. [Usage Instructions](#5-usage-instructions)
6. [Requirements](#6-requirements)
7. [Methodology](#7-methodology)
8. [Results](#8-results)
9. [Citations](#9-citations)
10. [License & Contribution Guidelines](#10-license--contribution-guidelines)

---

## 1. Title

**DS-SFN-GAT: A Dual-Stream Spatial-Frequency Network with Graph Attention Fusion for Robust Detection of AI-Generated Images**

---

## 2. Description

AI tools can now make images that look like real photos. **DS-SFN-GAT** is a deep learning model that looks at an image and decides whether it is **real** or **AI-generated**.

The model looks at each image in three ways:

| Branch | What it looks at | Why it helps |
|---|---|---|
| **Spatial** | The normal image pixels | Learns texture, edges and colour |
| **Frequency** | The image after a Fast Fourier Transform (FFT) | AI generators leave small patterns here that are hard to see in the normal image |
| **Reconstruction** | How well a small autoencoder can rebuild the image | Real photos have camera noise that is hard to rebuild; AI images are easier to rebuild |

A **graph attention fusion module** joins the spatial and frequency features. This result is combined with the reconstruction features, and a small classifier gives the final answer.

### Model overview

```mermaid
flowchart LR
    A[Input image<br/>32 × 32 RGB] --> B[Spatial branch<br/>ResNet, 4 stages]
    A --> C[FFT<br/>log-magnitude]
    C --> D[Frequency branch<br/>Learnable high-pass filter + CNN]
    A --> E[Reconstruction branch<br/>Autoencoder]
    B -- 512 --> F[Graph Attention Fusion<br/>4 heads]
    D -- 256 --> F
    E -- rebuild error --> G[Error encoder]
    F -- 512 --> H[Concatenate<br/>640]
    G -- 128 --> H
    H --> I[MLP classifier]
    I --> J{Real or Fake}
```

---

## 3. Dataset Information

We use the **CIFAKE** dataset (third-party data) by Bird and Lotfi (2024).

| Property | Value |
|---|---|
| Dataset name | CIFAKE: Real and AI-Generated Synthetic Images |
| Source | Kaggle |
| URL | https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images |
| Original paper | Bird and Lotfi (2024), *IEEE Access*, https://doi.org/10.1109/ACCESS.2024.3356122 |
| Total images | 120,000 colour images |
| Image size | 32 × 32 pixels |
| Real images | 60,000 (from CIFAR-10) |
| Fake images | 60,000 (made with Stable Diffusion v1.4) |
| Labels | REAL = 0, FAKE = 1 (FAKE is the positive class) |

The dataset is not included in this repository. Please download it from the Kaggle URL above. After you unzip it, the folders should look like this:

```
cifake/
├── train/
│   ├── REAL/
│   └── FAKE/
└── test/
    ├── REAL/
    └── FAKE/
```

**How we split the data.** We do not use the original CIFAKE train/test split. Instead, we put all 120,000 images together and split them into **70% training, 15% validation and 15% test**. We use stratified sampling (`sklearn.model_selection.train_test_split`) with **random seed 42**, so every set has the same number of real and fake images.

| Set | Real | Fake | Total |
|---|---:|---:|---:|
| Training | 42,000 | 42,000 | 84,000 |
| Validation | 9,000 | 9,000 | 18,000 |
| Test | 9,000 | 9,000 | 18,000 |
| **Total** | **60,000** | **60,000** | **120,000** |

---

## 4. Code Information

### 4.1 Files

```
DS-SFN-GAT/
├── README.md           This file
├── requirements.txt    Python packages needed
├── LICENSE             Code licence (MIT)
└── DS-SFN-GAT.ipynb    Full code with saved outputs
```

### 4.2 Notebook cells

| Cell | What it does |
|---|---|
| **1** | Loads and splits the data, builds the model, trains it for 40 epochs, tests the best checkpoint, and saves all result figures |
| **2** | Draws smoothed training and validation curves (accuracy and loss) |
| **3** | Explanation maps: enlarges a test image with SwinIR (32 → 512 px, for display only), then draws Grad-CAM, Score-CAM, Layer-CAM, SHAP and Grad-CAM++ maps |
| **4** | Draws a gradient saliency map |

Cells 3 and 4 use the trained model from cell 1, so run all cells in the same session.

### 4.3 Main classes in the code

| Class | What it does | Output |
|---|---|---|
| `CIFAKEDataset` | Returns three views of each image: normalised pixels, FFT spectrum, and raw pixels | 3 tensors of 3 × 32 × 32 |
| `CIFARBackbone` (`spatial_bb`) | Spatial branch: stem + 4 stages × 2 ResBlocks (64 → 128 → 256 → 512 channels) | 512 features |
| `LearnableHighPassFilter` + `SpectralBranch` (`spec_branch`) | Laplacian high-pass filter with a learnable gate, then 4 conv layers (3 → 32 → 64 → 128 → 256) | 256 features |
| `GATFusion` (`gat_fusion`) | Joins spatial and frequency features with 4-head attention and a feed-forward layer | 512 features |
| `ReconBranch` (`recon_branch`) | Autoencoder that rebuilds the image and encodes the rebuild error | 128 features + rebuilt image |
| `DSSFNGAT` | Full model: joins 512 + 128 = 640 features and gives one score | Real / Fake |

### 4.4 Trainable parameters

| Part | Parameters |
|---|---:|
| Spatial backbone | 11,168,832 |
| Spectral branch | 388,924 |
| GAT fusion | 2,890,240 |
| Reconstruction branch | 138,755 |
| Classifier head | 164,353 |
| **Total** | **14,751,104** |

---

## 5. Usage Instructions

### Option A: On Kaggle (recommended)

1. Upload `DS-SFN-GAT.ipynb` to Kaggle.
2. Click **Add Input** and add the CIFAKE dataset (URL in Section 3).
3. In **Settings**, turn on a **GPU** and turn on **Internet** (needed for cell 3).
4. Check that `DATASET_ROOT` in cell 1 points to the dataset path shown in Kaggle.
5. Click **Run All**.

### Option B: On your own computer

**Step 1.** Download the code:

```bash
git clone https://github.com/Arifeenhamim/DS-SFN-GAT.git
cd DS-SFN-GAT
```

**Step 2.** Install the packages:

```bash
pip install -r requirements.txt
```

**Step 3.** Download CIFAKE from Kaggle and unzip it.

**Step 4.** Open `DS-SFN-GAT.ipynb` and change the paths at the top of cell 1:

```python
DATASET_ROOT = Path("/path/to/cifake")
OUTPUT_DIR   = Path("./outputs")
CKPT_DIR     = Path("./checkpoints")
```

**Step 5.** Run all the cells from top to bottom.

### What you get

| File | What it shows |
|---|---|
| `checkpoints/ds_sfn_gat_best.pt` | The saved best model (lowest validation loss) |
| `outputs/training_curves.png` | Loss, accuracy and validation AUC for each epoch |
| `outputs/roc_pr_curves.png` | ROC curve and precision–recall curve on the test set |
| `outputs/confusion_matrix.png` | Confusion matrix on the test set |
| `outputs/score_distribution.png` | How the predicted scores are spread for real and fake images |

The final test metrics are printed at the end of cell 1.

---

## 6. Requirements

You need **Python 3.10 or newer** and a **GPU with CUDA**.

Packages (listed in `requirements.txt`):

```
torch          torchvision    numpy         scipy
scikit-learn   pillow         matplotlib    seaborn
tqdm           ipywidgets     opencv-python
timm           einops         shap
```

`timm`, `einops` and `shap` are only needed for the explanation maps (cell 3). Cell 3 also downloads the SwinIR code and weights from GitHub (https://github.com/JingyunLiang/SwinIR), so it needs an internet connection.

To install the packages, run:

```bash
pip install -r requirements.txt
```

**Hardware used:** one NVIDIA Tesla T4 GPU (16 GB) on Kaggle, with float16 mixed precision. Training for 40 epochs took about **1.9 hours**. On GPUs that support bfloat16 (for example A100), the code uses bfloat16 automatically.

---

## 7. Methodology

### 7.1 Preparing the images

| Input | Steps |
|---|---|
| **Pixel input** | Normalise each colour channel with the CIFAR-10 mean (0.4914, 0.4822, 0.4465) and std (0.2023, 0.1994, 0.2010) |
| **Frequency input** | ① 2D FFT on each colour channel and move the zero frequency to the centre → ② take log(1 + \|FFT\|) → ③ scale each channel to 0–1 |
| **Raw input** | Pixels in the range 0–1, used by the reconstruction branch |
| **Augmentation** *(training only)* | Random left-right flip (p = 0.5) and random crop (32 × 32 with 4-pixel padding) |

All three inputs are made from the same (augmented) image. Validation and test images are not augmented.

### 7.2 The model, step by step

1. The **spatial branch** turns the image into **512** features.
2. The **frequency branch** turns the frequency input into **256** features. Its high-pass filter starts as a Laplacian filter, and a learnable gate decides how much to use it.
3. The **graph attention module** projects both feature sets to 512 dimensions, applies 4-head attention (128 per head), and then a feed-forward layer (512 → 2048 → 512) with residual connections and layer normalisation. Output: **512** features.
4. The **reconstruction branch** rebuilds the image (bottleneck 32 × 4 × 4) and turns the rebuild error |X − X̂| into **128** features.
5. The **classifier** joins everything (**640** features) and passes it through `Linear(640→256) → ReLU → Dropout(0.3) → Linear(256→1)`.

### 7.3 Loss function

The model learns two tasks at the same time: classifying the image and rebuilding the image.

<div align="center">

**Total loss = Classification loss (BCE) + 0.3 × Rebuild loss (MSE)**

</div>

### 7.4 Training settings

| Setting | Value | | Setting | Value |
|---|---|---|---|---|
| Optimizer | AdamW | | Dropout | 0.3 |
| Learning rate | 0.0003 | | Rebuild loss weight | 0.3 |
| Weight decay | 0.01 | | Gradient clipping | 1.0 |
| LR schedule | Cosine annealing | | Mixed precision | float16 (T4) |
| Epochs | 40 | | Attention heads | 4 |
| Batch size | 256 | | Random seed | 42 |

After each epoch, we compute the total loss on the validation set. We keep the model with the **lowest validation loss** and use it for the final test. The test set is used **only once**, at the very end.

### 7.5 Evaluation

We report accuracy, precision, recall, F1-score, ROC-AUC, average precision and MCC. FAKE is the positive class, and the decision threshold is 0.5.

**Note on explanation maps:** CIFAKE images are very small (32 × 32), so cell 3 enlarges them with SwinIR before drawing the maps. The enlarging is only for display; the model always receives the original 32 × 32 image.

---

## 8. Results

Results on the CIFAKE test set (18,000 images), using the checkpoint with the lowest validation loss (epoch 24 of 40):

<div align="center">

| Accuracy | F1-score | Precision | Recall | ROC-AUC | Average Precision | MCC |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **97.66%** | **0.9766** | **0.9755** | **0.9778** | **0.9974** | **0.9974** | **0.9532** |

</div>

**Confusion matrix (test set):**

| | Predicted Real | Predicted Fake |
|---|---:|---:|
| **Actual Real (9,000)** | 8,779 | 221 |
| **Actual Fake (9,000)** | 200 | 8,800 |

These results are saved in the outputs of `DS-SFN-GAT.ipynb`.

---

## 9. Citations

If you use this code, please cite our paper:

```bibtex
@article{sharmin2026dssfngat,
  title   = {DS-SFN-GAT: A Dual-Stream Spatial-Frequency Network with Graph Attention Fusion
             for Robust Detection of AI-Generated Images},
  author  = {Sharmin, Shaila and Hamim, Sultanul Arifeen and Alfarhood, Sultan and
             Mridha, Mohammad Firoz and Che, Dunren and Mengistu, Tessema and Safran, Mejdl},
  journal = {PeerJ Computer Science},
  year    = {2026},
  note    = {Under review}
}
```

To cite the code itself, please use the Zenodo DOI: https://doi.org/10.5281/zenodo.24450808

**Dataset used in this research:**

- Bird, J. J. and Lotfi, A. (2024). CIFAKE: Image Classification and Explainable Identification of AI-Generated Synthetic Images. *IEEE Access*, 12, 15642–15650. https://doi.org/10.1109/ACCESS.2024.3356122
- Krizhevsky, A. (2009). Learning Multiple Layers of Features from Tiny Images (CIFAR-10). Technical report, University of Toronto.

**Methods used in the code:**

- Selvaraju, R. R. et al. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization. *ICCV*.
- Chattopadhay, A. et al. (2018). Grad-CAM++: Generalized Gradient-Based Visual Explanations for Deep Convolutional Networks. *WACV*.
- Wang, H. et al. (2020). Score-CAM: Score-Weighted Visual Explanations for Convolutional Neural Networks. *CVPR Workshops*.
- Jiang, P.-T. et al. (2021). LayerCAM: Exploring Hierarchical Class Activation Maps for Localization. *IEEE TIP*.
- Lundberg, S. M. and Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. *NeurIPS*.
- Liang, J. et al. (2021). SwinIR: Image Restoration Using Swin Transformer. *ICCV Workshops*. https://github.com/JingyunLiang/SwinIR

---

## 10. License & Contribution Guidelines

**License.** This code is shared under the **MIT License** (see [`LICENSE`](LICENSE)). The CIFAKE dataset and the SwinIR code and weights are third-party materials and keep their own licences.

**Questions and problems.** If you find a bug or have a question, please [open an issue](https://github.com/Arifeenhamim/DS-SFN-GAT/issues). Please include:
- the error message
- the cell that caused it
- your Python, PyTorch and CUDA versions

**Contributions.** Pull requests are welcome. Please explain what you changed and why, and do not change the default settings that reproduce the reported results.
