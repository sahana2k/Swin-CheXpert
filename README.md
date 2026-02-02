# Multi-Label Chest X-Ray Classification using Swin Transformer

This repository contains the PyTorch implementation for **classifying 5 common lung pathologies** (Atelectasis, Cardiomegaly, Consolidation, Edema, Pleural Effusion) using a **Swin Transformer (Tiny)** backbone.

The project establishes a robust baseline for medical image analysis as part of a larger initiative to build a "Foundation Model" for heterogeneous medical data.

## 📊 Project Overview

* **Task:** Multi-Label Binary Classification (5 Classes).
* **Dataset:** [CheXpert](https://stanfordmlgroup.github.io/competitions/chexpert/) (Stanford ML Group).
* **Model:** Swin Transformer (`swin_tiny_patch4_window7_224`) pre-trained on ImageNet-1K.
* **Innovation:** Implementation of a custom **5-Head Classification Layer** to handle multi-label dependencies effectively.
* **Performance:** Achieved **0.7019 Mean AUC** and **82.58% Mean Accuracy** on the validation set.

---

## 🏗️ Architecture

The model utilizes a **Hierarchical Vision Transformer (Swin Transformer)** as the feature extractor. Unlike standard ViTs, Swin computes self-attention within shifted local windows, making it highly efficient for high-resolution medical images where local texture details (like nodules) and global context (like heart size) are both critical.

### Key Modifications
1.  **Backbone:** `Swin-Tiny` (28M parameters) for computational efficiency.
2.  **Classification Head:** Replaced the standard ImageNet head with **5 parallel linear heads**.
    * *Input:* 768-dimensional feature vector from the Swin encoder.
    * *Output:* $5 \times 2$ logits (Binary Positive/Negative prediction for each disease).
3.  **Loss Function:** `BCEWithLogitsLoss` adapted for multi-head output to handle class imbalance and label uncertainty.

---

## 📈 Results

The model was fine-tuned for **50 epochs** on an 80/20 split of the CheXpert training set.

| Metric | Score | Note |
| :--- | :--- | :--- |
| **Peak Mean AUC** | **0.7019** | Achieved at Epoch 46 |
| **Peak Accuracy** | **82.58%** | Achieved at Epoch 46 |
| **Validation Loss** | **0.4081** | Converged minimum |

### Visualization of Training Progress
*(Note: Add the images generated previously to your repo's `/images` folder and link them here)*

| AUC Growth | Validation Accuracy |
| :---: | :---: |
| ![AUC Curve](images/final_auc_curve_0_50.png) | ![Accuracy Curve](images/accuracy_curve_full_0_49.png) |

---

## 🔧 Setup and Usage

### 1. Prerequisites
* Python 3.8+
* PyTorch 1.12+
* CUDA 11.0+ (Recommended for GPU training)

### 2. Installation
```bash
git clone [https://github.com/YOUR_USERNAME/Swin-CheXpert.git](https://github.com/YOUR_USERNAME/Swin-CheXpert.git)
cd Swin-CheXpert
pip install -r requirements.txt
