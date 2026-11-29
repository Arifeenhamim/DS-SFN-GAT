# DS-SFN-GAT: A Dual-Stream Spatial-Frequency Network with Graph Attention Fusion for Robust Detection of AI-Generated Images

This repository has the code for our paper:

> Sharmin, S., Hamim, S. A., Alfarhood, S., Mridha, M. F., Che, D., Mengistu, T., and Safran, M.
> *DS-SFN-GAT: A Dual-Stream Spatial-Frequency Network with Graph Attention Fusion for Robust Detection of AI-Generated Images.* Submitted to *PeerJ Computer Science*.

---

## 1. Description

AI tools can now make images that look like real photos. DS-SFN-GAT is a deep learning model that looks at an image and decides whether it is **real** or **AI-generated**.

The model looks at each image in three different ways:

1. **Spatial branch.** A residual CNN looks at the normal image pixels. It learns texture, edges and colour.
2. **Frequency branch.** We convert the image to the frequency domain with the Fast Fourier Transform (FFT). AI generators often leave small patterns there that are hard to see in the normal image. A learnable high-pass filter and a small CNN pick up these patterns.
3. **Reconstruction branch.** A small autoencoder tries to rebuild the image. Real photos contain camera noise that is hard to rebuild, while AI images are easier to rebuild. The rebuild error therefore gives a useful extra signal.

The spatial and frequency features are joined by a **graph attention fusion module**. Here the spatial features "look at" the frequency features and decide which parts are most useful. The joined features are then combined with the reconstruction features, and a small classifier gives the final answer.

On the CIFAKE test set, DS-SFN-GAT gets these results:

| Metric | Result |
|---|---|
| Accuracy | 98.20% |
| F1-score | 0.9820 |
| Precision | 0.9803 |
| Recall | 0.9838 |
| ROC-AUC | 0.9976 |
| MCC | 0.9640 |

With five-fold cross-validation, the accuracy is 0.9820 ± 0.0005.

---

## 2. Dataset Information

### 2.1 CIFAKE (main dataset)

We use the **CIFAKE** dataset by Bird and Lotfi (2024). You can download it from Kaggle:
https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images

About the dataset:

- 120,000 colour images, each 32 × 32 pixels
- 60,000 real images, taken from CIFAR-10
- 60,000 fake images, made with Stable Diffusion v1.4
- Labels: REAL = 0, FAKE = 1

We do not include the dataset in this repository. Please download it from Kaggle. After you unzip it, the folders should look like this:

```
cifake/
├── train/
│   ├── REAL/
│   └── FAKE/
└── test/
    ├── REAL/
    └── FAKE/
```

**How we split the data.** We do not use the original CIFAKE train/test split. Instead, we put all 120,000 images together. Then we split them into training (70%), validation (15%) and test (15%) sets. We use stratified sampling with random seed 42, so every set has the same number of real and fake images.

| Set | Real | Fake | Total |
|---|---|---|---|
| Training | 42,000 | 42,000 | 84,000 |
| Validation | 9,000 | 9,000 | 18,000 |
| Test | 9,000 | 9,000 | 18,000 |
| **Total** | **60,000** | **60,000** | **120,000** |

### 2.2 Tiny GenImage (extra experiment)

To check whether the model works on images from other generators, we also used small parts of the **GenImage** dataset (Zhu et al., 2023):
https://github.com/GenImage-Dataset/GenImage

We used six generators: BigGAN, VQDM, SD1.5, WuKong, ADM and GLIDE. For each one, we took 5,000 real and 5,000 fake images with a fixed random seed. We resized them from 64 × 64 to 32 × 32 and split them the same way as CIFAKE. We trained and tested the model on each generator separately.

---

## 3. Code Information

### 3.1 Files

```
DS-SFN-GAT/
├── README.md           This file
├── requirements.txt    Python packages needed
├── LICENSE             Code licence
└── DS-SFN-GAT.ipynb    Full code: data loading, model, training, testing and explanation maps
```

### 3.2 Main parts of the code

| Part | What it does |
|---|---|
| Data loading | Joins the CIFAKE folders, makes the 70/15/15 split, and prepares a pixel input and a frequency input for each image |
| `spatial_bb` | Spatial branch. A small ResNet with 4 stages (64 → 128 → 256 → 512 channels). Outputs a 512-length feature vector. |
| `spec_branch` | Frequency branch. A learnable high-pass filter, then 4 conv layers (3 → 32 → 64 → 128 → 256 channels). Outputs a 256-length feature vector. |
| GAT fusion | Joins the spatial and frequency features with 4-head attention, then a feed-forward layer. Outputs a 512-length vector. |
| `recon_branch` | Autoencoder that rebuilds the image. The rebuild error is turned into a 128-length vector. |
| Classifier | Joins the 512 + 128 features (640 in total) and gives one output score. |
| Training and testing | Trains the model, keeps the best checkpoint, and reports test results |
| Explanation maps | Grad-CAM, Grad-CAM++, Score-CAM, Layer-CAM, SHAP and saliency maps |

The model has about **16.64 million** trainable parameters.

---

## 4. Requirements

You need Python 3.10 or newer and a GPU with CUDA. The main packages are:

```
torch
torchvision
numpy
scipy
scikit-learn
pillow
matplotlib
seaborn
tqdm
opencv-python
shap
ipywidgets
```

The exact versions we used are in `requirements.txt`. To install them, run:

```bash
pip install -r requirements.txt
```

We trained the model on one NVIDIA A100 GPU (80 GB). Training for 40 epochs took about 4.2 hours. A smaller GPU will also work, but training will be slower.

---

## 5. How to Use

### 5.1 On your own computer

1. Download the code:
   ```bash
   git clone https://github.com/Arifeenhamim/DS-SFN-GAT.git
   cd DS-SFN-GAT
   ```
2. Install the packages (see Section 4).
3. Download CIFAKE from Kaggle and unzip it.
4. Open `DS-SFN-GAT.ipynb` and change the dataset path to where you saved CIFAKE:
   ```python
   DATASET_ROOT = Path("/path/to/cifake")
   ```
5. Run all the cells from top to bottom.

The notebook will split the data, train the model for 40 epochs, and save the best model. It then tests that model and shows the results and figures.

### 5.2 On Kaggle

1. Upload `DS-SFN-GAT.ipynb` to Kaggle.
2. Click **Add Input** and add the CIFAKE dataset.
3. Turn on a GPU.
4. Change `DATASET_ROOT` to the dataset path shown in Kaggle.
5. Run all the cells.

### 5.3 What you get

| File | What it shows |
|---|---|
| `checkpoints/ds_sfn_gat_best.pt` | The saved best model |
| `outputs/training_curves.png` | Accuracy and loss during training |
| `outputs/confusion_matrix.png` | Confusion matrix on the test set |
| `outputs/roc_curve.png` | ROC curve |
| `outputs/score_distribution.png` | How the predicted scores are spread |
| `outputs/xai_*.png` | Explanation maps (Grad-CAM, SHAP and others) |

---

## 6. Methodology

### 6.1 Preparing the images

**Pixel input.** We normalise each colour channel with the CIFAR-10 mean (0.4914, 0.4822, 0.4465) and standard deviation (0.2023, 0.1994, 0.2010).

**Frequency input.** We make the frequency input for each colour channel in three steps:
1. Apply the 2D FFT and move the zero frequency to the centre.
2. Take the log of the magnitude: log(1 + |FFT|).
3. Scale the values to the range 0 to 1.

**Data augmentation.** During training only, we randomly flip images left-right and use a random crop (32 × 32 with 4 pixels of padding). Validation and test images are not changed.

### 6.2 The model

1. The spatial branch turns the image into a 512-length feature vector.
2. The frequency branch turns the frequency input into a 256-length feature vector. Its high-pass filter starts as a Laplacian filter, and the model learns how much to use it.
3. The graph attention module joins these two vectors into one 512-length vector. It uses 4 attention heads.
4. The reconstruction branch rebuilds the image and turns the rebuild error into a 128-length vector.
5. The classifier joins the two vectors (640 in total). It passes them through Linear(640 → 256), ReLU, Dropout(0.3) and Linear(256 → 1) to get the final score.

### 6.3 Loss function

The model learns two tasks at the same time: classifying the image and rebuilding the image. The total loss is:

**Total loss = classification loss (BCE) + 0.3 × rebuild loss (MSE)**

We chose the value 0.3 by testing 0.1, 0.2, 0.3 and 0.5 on the validation set.

### 6.4 Training settings

| Setting | Value |
|---|---|
| Optimizer | AdamW |
| Learning rate | 0.0003 |
| Weight decay | 0.01 |
| Learning rate schedule | Cosine annealing |
| Epochs | 40 |
| Batch size | 256 |
| Dropout | 0.3 |
| Rebuild loss weight | 0.3 |
| Gradient clipping | 1.0 |
| Mixed precision | Yes (bfloat16) |
| Attention heads | 4 |
| Random seed | 42 |

After each epoch, we check the loss on the validation set. We keep the model with the **lowest validation loss** and use it for the final test. The test set is used only once, at the very end.

### 6.5 Evaluation

We report accuracy, precision, recall, F1-score, ROC-AUC and MCC. FAKE is the positive class.

We also ran these extra experiments:

- **Ablation study.** We removed parts of the model to see how much each part helps.
- **Loss weight test.** We tried rebuild loss weights of 0.1, 0.2, 0.3 and 0.5.
- **Noise test.** We added Gaussian, speckle and Poisson noise to the test images at three levels (0.05, 0.10 and 0.20).
- **Five-fold cross-validation.** We checked that the results stay stable across different splits.
- **Other generators.** We tested the model on six generators from GenImage (see Section 2.2).
- **Explanation maps.** We used Grad-CAM, Grad-CAM++, Score-CAM, Layer-CAM, SHAP and saliency maps to see which parts of the image the model uses. CIFAKE images are very small (32 × 32), so we enlarge them with SwinIR before showing the maps. The enlarging is only for display.

---

## 7. Citations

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

We also used these datasets and methods:

- Bird, J. J. and Lotfi, A. (2024). CIFAKE: Image Classification and Explainable Identification of AI-Generated Synthetic Images. *IEEE Access*. https://doi.org/10.1109/ACCESS.2024.3356122
- Krizhevsky, A. (2009). Learning Multiple Layers of Features from Tiny Images (CIFAR-10). University of Toronto.
- Zhu, M. et al. (2023). GenImage: A Million-Scale Benchmark for Detecting AI-Generated Image. *NeurIPS Datasets and Benchmarks*.
- Selvaraju, R. R. et al. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization. *ICCV*.
- Chattopadhay, A. et al. (2018). Grad-CAM++: Generalized Gradient-Based Visual Explanations for Deep Convolutional Networks. *WACV*.
- Wang, H. et al. (2020). Score-CAM: Score-Weighted Visual Explanations for Convolutional Neural Networks. *CVPR Workshops*.
- Jiang, P.-T. et al. (2021). LayerCAM: Exploring Hierarchical Class Activation Maps for Localization. *IEEE TIP*.
- Lundberg, S. M. and Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. *NeurIPS*.
- Liang, J. et al. (2021). SwinIR: Image Restoration Using Swin Transformer. *ICCV Workshops*.

---

## 8. License and Contributions

**License.** This code is shared under the MIT License (see the `LICENSE` file). The CIFAKE and GenImage datasets have their own licences.

**Questions and problems.** If you find a bug or have a question, please open an issue here:
https://github.com/Arifeenhamim/DS-SFN-GAT/issues

When you report a problem, please include the error message and tell us which cell caused it. Please also give your Python, PyTorch and CUDA versions.

**Contributions.** Pull requests are welcome. Please explain what you changed and why.

**Contact.** Corresponding author: Mejdl Safran (mejdl@ksu.edu.sa)
