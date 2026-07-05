# 🌵🏜️ vs 🌲🌳 Desert vs. Forest Image Classification Pipeline

An end-to-end computer vision pipeline implemented in **PyTorch** that classifies landcover imagery into two distinct environmental categories: **Desert (Class 0)** and **Forest (Class 1)**. 

This project evaluates and compares three different training strategies: building a **Shallow CNN from scratch**, applying **Transfer Learning (Feature Extraction)** with a frozen ResNet18 backbone, and performing **Full Fine-Tuning** on an unfrozen ResNet18.

---

## 📊 Performance & Model Comparison

A head-to-head comparison of the three training approaches evaluated on the 20% validation split:

| Model Architecture | Training Strategy | Epochs | Learning Rate | Final Loss | Validation Accuracy | Key Takeaway |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Shallow CNN** | Train from Scratch | 2 | `0.001` | `0.1154` | **98.13%** | Extremely fast; proves the binary visual distinction is relatively easy to capture. |
| **Frozen ResNet18** | Feature Extraction | 15 | `0.001` | `0.1056` | **98.75%** | Highly stable convergence using pre-trained ImageNet spatial representations. |
| **Unfrozen ResNet18** | **Full Fine-Tuning** | **15** | **`0.0001`** | **`0.0389`** | **100.00%** | **🏆 Winning Model:** Achieves flawless zero-error classification on validation data. |

---

## 📁 Dataset Details

This project utilizes the **[Forest vs. Desert Dataset from Kaggle](https://www.kaggle.com/datasets/akhiljethwa/forest-vs-desert)**.

* **Total Images:** 1,604 images (JPEG/PNG formats).
* **Train / Validation Split:** 80% Training (1,283 images) | 20% Validation (321 images).
* **Stratification:** Splitting is stratified (`stratify=all_labels`) to ensure an exact 50/50 class balance across both training and validation sets.

---

## 🛠️ Tech Stack & Key Libraries

* **Deep Learning Framework:** `PyTorch` & `Torchvision`
* **Data Augmentation:** `Albumentations` (High-performance multi-threaded image transformations)
* **Image Processing:** `OpenCV` (Disk I/O and BGR $\rightarrow$ RGB conversion)
* **Data Splitting:** `Scikit-Learn` (`train_test_split`)
* **Data Visualization:** `Matplotlib` (Automated training/validation curve plotting)

---

## ⚙️ Architecture & Methodology

### 1. Robust Augmentation Pipeline
To prevent overfitting and simulate real-world sensor variability, training images pass through an Albumentations pipeline:
* **Spatial Transforms:** `Resize(256, 256)`, `RandomCrop(224, 224)`, and `HorizontalFlip(p=0.5)`.
* **Photometric Transforms:** `ColorJitter` (brightness, contrast, saturation, hue) and `GaussNoise` (simulating ISO grain/sensor noise).
* **Standardization:** Normalized using standard ImageNet channel statistics:
  $$\mu = (0.485, 0.456, 0.406), \quad \sigma = (0.229, 0.224, 0.225)$$

### 2. Custom Dataset Blueprint (`DesertForestDataset`)
A custom subclass of `torch.utils.data.Dataset` engineered to lazily read images from disk via OpenCV, apply the augmentation pipelines, and cast labels into float tensors formatted for binary classification.

### 3. Models Evaluated
* **Shallow CNN:** A lightweight 3-block convolutional network (`3->16->32->64` channels) paired with `MaxPool2d`, `ReLU`, Dropout ($p=0.5$), and two Dense linear layers.
* **Frozen ResNet18:** Weights are locked ($\nabla_{\text{weights}} = \emptyset$) to act as a pure feature extractor. Only the newly attached custom classifier head is updated.
* **Unfrozen ResNet18 (Fine-Tuning):** All layers are unlocked and updated using a conservative learning rate ($1 \times 10^{-4}$) to adapt pre-trained weights to the target domain without destructive weight divergence.

---

## 🚀 Installation & Usage

### 1. Prerequisites
Install the required dependencies via pip:
```bash
pip install torch torchvision albumentations opencv-python matplotlib scikit-learn