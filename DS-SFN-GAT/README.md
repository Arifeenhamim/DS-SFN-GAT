<div align="center">

# DS-SFN-GAT

### A Dual-Stream Spatial-Frequency Network with Graph Attention Fusion for Robust Detection of AI-Generated Images

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Dataset](https://img.shields.io/badge/Dataset-CIFAKE-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Journal](https://img.shields.io/badge/PeerJ-Computer%20Science-orange)](https://peerj.com/computer-science/)

**Shaila Sharmin · Sultanul Arifeen Hamim · Sultan Alfarhood · Mohammad Firoz Mridha · Dunren Che · Tessema Mengistu · Mejdl Safran**

</div>

---

## 📑 Table of Contents

1. [Description](#-1-description)
2. [Results](#-2-results)
3. [Dataset Information](#-3-dataset-information)
4. [Code Information](#-4-code-information)
5. [Requirements](#%EF%B8%8F-5-requirements)
6. [How to Use](#-6-how-to-use)
7. [Methodology](#-7-methodology)
8. [Citations](#-8-citations)
9. [License and Contributions](#-9-license-and-contributions)

---

## 📌 1. Description

AI tools can now make images that look like real photos. **DS-SFN-GAT** is a deep learning model that looks at an image and decides whether it is **real** or **AI-generated**.

The model looks at each image in three ways:

| Branch | What it looks at | Why it helps |
|---|---|---|
| 🖼️ **Spatial** | The normal image pixels | Learns texture, edges and colour |
| 📶 **Frequency** | The image after a Fast Fourier Transform (FFT) | AI generators leave small patterns here that are hard to see in the normal image |
| 🔁 **Reconstruction** | How well a small autoencoder can rebuild the image | Real photos have camera noise that is hard to rebuild, while AI images are easier to rebuild |

A **graph attention fusion module** joins the spatial and frequency features. The spatial features "look at" the frequency features and pick the most useful parts. This result is combined with the reconstruction features, and a small classifier gives the final answer.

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

## 📊 2. Results

Results on the CIFAKE test set (18,000 images):

<div align="center">

| Accuracy | F1-score | Precision | Recall | ROC-AUC | MCC |
|:---:|:---:|:---:|:---:|:---:|:---:|
| **98.20%** | **0.9820** | **0.9803** | **0.9838** | **0.9976** | **0.9640** |

</div>

With five-fold cross-validation, the accuracy is **0.9820 ± 0.0005**.

---

## 📂 3. Dataset Information

### 3.1 CIFAKE (main dataset)

We use the **CIFAKE** dataset by Bird and Lotfi (2024).

🔗 **Download:** https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images

| Property | Value |
|---|---|
| Total images | 120,000 colour images |
| Image size | 32 × 32 pixels |
| Real images | 60,000 (from CIFAR-10) |
| Fake images | 60,000 (made with Stable Diffusion v1.4) |
| Labels | REAL = 0, FAKE = 1 |

> **Note:** The dataset is not included in this repository. Please download it from Kaggle.

After you unzip it, the folders should look like this:

```
cifake/
├── train/
│   ├── REAL/
│   └── FAKE/
└── test/
    ├── REAL/
    └── FAKE/
```

**How we split the data.** We do not use the original CIFAKE train/test split. Instead, we put all 120,000 images together. Then we split them into **70% training, 15% validation and 15% test**. We use stratified sampling with **random seed 42**, so each set has the same number of real and fake images.

| Set | Real | Fake | Total |
|---|---:|---:|---:|
| Training | 42,000 | 42,000 | 84,000 |
| Validation | 9,000 | 9,000 | 18,000 |
| Test | 9,000 | 9,000 | 18,000 |
| **Total** | **60,000** | **60,000** | **120,000** |

### 3.2 Tiny GenImage (extra experiment)

To check whether the model also works on images from other generators, we used small parts of the **GenImage** dataset (Zhu et al., 2023).

🔗 **Source:** https://github.com/GenImage-Dataset/GenImage

- **Generators:** BigGAN, VQDM, SD1.5, WuKong, ADM and GLIDE
- **Images per generator:** 5,000 real and 5,000 fake, picked with a fixed random seed
- **Image size:** resized from 64 × 64 to 32 × 32
- **Setup:** the model is trained and tested on each generator separately

---

## 🧩 4. Code Information

### 4.1 Files

```
DS-SFN-GAT/
├── README.md           This file
├── requirements.txt    Python packages needed
├── LICENSE             Code licence (MIT)
└── DS-SFN-GAT.ipynb    Full code: data, model, training, testing and explanation maps
```

### 4.2 Main parts of the code

| Part | What it does | Output |
|---|---|---|
| **Data loading** | Joins the CIFAKE folders, makes the 70/15/15 split, and prepares a pixel input and a frequency input for each image | Data loaders |
| **`spatial_bb`** | Small ResNet with 4 stages (64 → 128 → 256 → 512 channels) | 512 features |
| **`spec_branch`** | Learnable high-pass filter + 4 conv layers (3 → 32 → 64 → 128 → 256 channels) | 256 features |
| **GAT fusion** | Joins spatial and frequency features with 4-head attention and a feed-forward layer | 512 features |
| **`recon_branch`** | Autoencoder that rebuilds the image and encodes the rebuild error | 128 features |
| **Classifier** | Joins 512 + 128 = 640 features and gives one score | Real / Fake |
| **Training and testing** | Trains the model, keeps the best checkpoint, and reports test results | Metrics and figures |
| **Explanation maps** | Grad-CAM, Grad-CAM++, Score-CAM, Layer-CAM, SHAP and saliency maps | Heatmaps |

The model has about **16.64 million** trainable parameters.

---

## ⚙️ 5. Requirements

You need **Python 3.10 or newer** and a **GPU with CUDA**.

Main packages:

```
torch          torchvision    numpy         scipy
scikit-learn   pillow         matplotlib    seaborn
tqdm           opencv-python  shap          ipywidgets
```

The exact versions we used are listed in `requirements.txt`. To install them, run:

```bash
pip install -r requirements.txt
```

> **Hardware used:** one NVIDIA A100 GPU (80 GB). Training for 40 epochs took about **4.2 hours**. A smaller GPU will also work, but training will be slower.

---

## 🚀 6. How to Use

### Option A: On your own computer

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

**Step 4.** Open `DS-SFN-GAT.ipynb` and change the dataset path:

```python
DATASET_ROOT = Path("/path/to/cifake")
```

**Step 5.** Run all the cells from top to bottom.

### Option B: On Kaggle

1. Upload `DS-SFN-GAT.ipynb` to Kaggle.
2. Click **Add Input** and add the CIFAKE dataset.
3. Turn on a **GPU**.
4. Change `DATASET_ROOT` to the dataset path shown in Kaggle.
5. Click **Run All**.

### What you get

| File | What it shows |
|---|---|
| `checkpoints/ds_sfn_gat_best.pt` | The saved best model |
| `outputs/training_curves.png` | Accuracy and loss during training |
| `outputs/confusion_matrix.png` | Confusion matrix on the test set |
| `outputs/roc_curve.png` | ROC curve |
| `outputs/score_distribution.png` | How the predicted scores are spread |
| `outputs/xai_*.png` | Explanation maps (Grad-CAM, SHAP and others) |

---

## 🔬 7. Methodology

### 7.1 Preparing the images

| Input | Steps |
|---|---|
| **Pixel input** | Normalise each colour channel with the CIFAR-10 mean (0.4914, 0.4822, 0.4465) and std (0.2023, 0.1994, 0.2010) |
| **Frequency input** | ① Apply 2D FFT and move the zero frequency to the centre → ② take log(1 + \|FFT\|) → ③ scale values to 0–1 |
| **Augmentation** *(training only)* | Random left-right flip and random crop (32 × 32 with 4-pixel padding) |

Validation and test images are not augmented.

### 7.2 The model, step by step

1. The **spatial branch** turns the image into **512** features.
2. The **frequency branch** turns the frequency input into **256** features. Its high-pass filter starts as a Laplacian filter, and the model learns how much to use it.
3. The **graph attention module** joins these into **512** features using 4 attention heads.
4. The **reconstruction branch** rebuilds the image and turns the rebuild error into **128** features.
5. The **classifier** joins everything (**640** features) and passes it through `Linear(640→256) → ReLU → Dropout(0.3) → Linear(256→1)`.

### 7.3 Loss function

The model learns two tasks at the same time: classifying the image and rebuilding the image.

<div align="center">

**Total loss = Classification loss (BCE) + 0.3 × Rebuild loss (MSE)**

</div>

We chose **0.3** after testing 0.1, 0.2, 0.3 and 0.5 on the validation set.

### 7.4 Training settings

| Setting | Value | | Setting | Value |
|---|---|---|---|---|
| Optimizer | AdamW | | Dropout | 0.3 |
| Learning rate | 0.0003 | | Rebuild loss weight | 0.3 |
| Weight decay | 0.01 | | Gradient clipping | 1.0 |
| LR schedule | Cosine annealing | | Mixed precision | bfloat16 |
| Epochs | 40 | | Attention heads | 4 |
| Batch size | 256 | | Random seed | 42 |

After each epoch, we check the validation loss. We keep the model with the **lowest validation loss** and use it for the final test. The test set is used **only once**, at the very end.

### 7.5 Evaluation

We report **accuracy, precision, recall, F1-score, ROC-AUC and MCC**. FAKE is the positive class.

We also ran these extra experiments:

| Experiment | What we did |
|---|---|
| **Ablation study** | Removed parts of the model to see how much each part helps |
| **Loss weight test** | Tried rebuild loss weights of 0.1, 0.2, 0.3 and 0.5 |
| **Noise test** | Added Gaussian, speckle and Poisson noise to test images at levels 0.05, 0.10 and 0.20 |
| **Five-fold cross-validation** | Checked that results stay stable across different splits |
| **Other generators** | Tested on six generators from GenImage |
| **Explanation maps** | Used Grad-CAM, Grad-CAM++, Score-CAM, Layer-CAM, SHAP and saliency maps to see which parts of the image the model uses |

> **Note on explanation maps:** CIFAKE images are very small (32 × 32), so we enlarge them with SwinIR before showing the maps. The enlarging is only for display.

---

## 📚 8. Citations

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

<details>
<summary><b>Datasets and methods we used (click to expand)</b></summary>

- Bird, J. J. and Lotfi, A. (2024). CIFAKE: Image Classification and Explainable Identification of AI-Generated Synthetic Images. *IEEE Access*. https://doi.org/10.1109/ACCESS.2024.3356122
- Krizhevsky, A. (2009). Learning Multiple Layers of Features from Tiny Images (CIFAR-10). University of Toronto.
- Zhu, M. et al. (2023). GenImage: A Million-Scale Benchmark for Detecting AI-Generated Image. *NeurIPS Datasets and Benchmarks*.
- Selvaraju, R. R. et al. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization. *ICCV*.
- Chattopadhay, A. et al. (2018). Grad-CAM++: Generalized Gradient-Based Visual Explanations for Deep Convolutional Networks. *WACV*.
- Wang, H. et al. (2020). Score-CAM: Score-Weighted Visual Explanations for Convolutional Neural Networks. *CVPR Workshops*.
- Jiang, P.-T. et al. (2021). LayerCAM: Exploring Hierarchical Class Activation Maps for Localization. *IEEE TIP*.
- Lundberg, S. M. and Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. *NeurIPS*.
- Liang, J. et al. (2021). SwinIR: Image Restoration Using Swin Transformer. *ICCV Workshops*.

</details>

---

## 📄 9. License and Contributions

**License.** This code is shared under the **MIT License** (see [`LICENSE`](LICENSE)). The CIFAKE and GenImage datasets have their own licences.

**Questions and problems.** If you find a bug or have a question, please [open an issue](https://github.com/Arifeenhamim/DS-SFN-GAT/issues). Please include:
- the error message
- the cell that caused it
- your Python, PyTorch and CUDA versions

**Contributions.** Pull requests are welcome. Please explain what you changed and why.

**Contact.** Corresponding author: **Mejdl Safran** ([mejdl@ksu.edu.sa](mailto:mejdl@ksu.edu.sa))

---

<div align="center">

⭐ If you find this work useful, please give the repository a star.

</div>
