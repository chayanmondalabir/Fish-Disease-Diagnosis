<div align="center">

# 🐟 Fish-Disease-Diagnosis

### Comparative Deep CNN Architectures for Automated Fish Disease Diagnosis in Aquaculture

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Research-blueviolet?style=flat-square)]()
[![Accuracy](https://img.shields.io/badge/Best%20Accuracy-97%25-success?style=flat-square)]()

*Transfer-learning pipeline that benchmarks five pre-trained CNNs — InceptionV3, InceptionResNetV2, Modified MobileNetV2, DenseNet121, and NASNetMobile — for multi-class fish disease classification.*

[Overview](#-overview) •
[Dataset](#-dataset) •
[Methodology](#-methodology) •
[Results](#-results) •
[Getting Started](#-getting-started) •
[Citation](#-citation)

</div>

---

## 📖 Overview

Fish diseases threaten both the ecological balance of aquatic ecosystems and the economic viability of aquaculture. Early, accurate diagnosis is critical for effective disease management — yet manual inspection is slow, subjective, and hard to scale.

**Fish-Disease_Diagnosis** applies transfer learning to automatically detect and classify **8 categories of fish health conditions** from images, comparing five state-of-the-art CNN architectures to identify the most reliable model for real-world deployment.

> 🏆 **Modified MobileNetV2** was the top performer, reaching **97% accuracy**, **97.01% precision**, **97% recall**, and a **96.99% F1-score** — outperforming every other architecture tested.

## ✨ Highlights

- 🧠 **5 CNN architectures benchmarked** under identical hyperparameters for a fair, systematic comparison
- 🗂️ **Custom 4,742-image dataset** built by merging four public fish-disease datasets into 8 unified classes
- ⚙️ **End-to-end pipeline** — normalization, PCA-based feature extraction, train/test/val split, transfer learning, evaluation
- 📊 **Full evaluation suite** — accuracy, precision, recall, F1-score, confusion matrices, and per-class breakdowns
- 📈 **Outperforms prior literature** on fish disease detection benchmarks

## 🐠 Disease Classes

| # | Class | Type |
|---|-------|------|
| A | Bacterial diseases – Aeromoniasis | Bacterial |
| B | Bacterial gill disease | Bacterial |
| C | Bacterial red disease | Bacterial |
| D | Fungal diseases – Saprolegniasis | Fungal |
| E | Healthy fish | — |
| F | Other diseases | Mixed |
| G | Parasitic diseases | Parasitic |
| H | Viral diseases – White tail disease | Viral |

## 🗂 Dataset

The custom dataset combines four publicly available sources into a single, balanced 8-class dataset of **4,742 images**, split **60% train / 20% test / 20% validation**.

| Class | Total | Train | Test | Validation |
|---|---:|---:|---:|---:|
| Bacterial diseases – Aeromoniasis | 350 | 210 | 70 | 70 |
| Bacterial gill disease | 356 | 214 | 71 | 71 |
| Bacterial red disease | 381 | 229 | 76 | 76 |
| Fungal diseases – Saprolegniasis | 350 | 210 | 70 | 70 |
| Healthy fish | 1,337 | 802 | 267 | 268 |
| Other diseases | 1,252 | 751 | 250 | 251 |
| Parasitic diseases | 350 | 210 | 70 | 70 |
| Viral diseases – White tail disease | 366 | 220 | 73 | 73 |
| **Total** | **4,742** | **2,846** | **947** | **949** |

> Source datasets: Fresh Water Fish Disease Dataset, SalmonScan, a 7-class aquaculture fusion dataset, and RULI FISH.

## 🧪 Methodology

```
Dataset → Normalization → Train/Test/Val Split → PCA Feature Extraction
        → Pre-trained CNN (frozen base) → GlobalAveragePooling2D
        → Dense(1024, ReLU) → Dense(num_classes, Softmax) → Prediction
```

**Training configuration** (kept constant across all five models for a fair comparison):

| Parameter | Value |
|---|---|
| Input size | 224 × 224 |
| Batch size | 32 |
| Optimizer | Adam |
| Learning rate | 0.0001 |
| Loss function | Categorical Cross-Entropy |
| Epochs | 20 |
| Feature reduction | PCA |

## 📊 Results

### Model comparison

| Model | Precision (%) | Recall (%) | F1 (%) | Accuracy (%) |
|---|---:|---:|---:|---:|
| InceptionV3 | 96.73 | 96.72 | 96.71 | 96.72 |
| InceptionResNetV2 | 94.58 | 94.56 | 94.55 | 94.56 |
| **Modified MobileNetV2** 🏆 | **97.01** | **97.00** | **96.99** | **97.00** |
| DenseNet121 | 96.83 | 96.81 | 96.82 | 96.81 |
| NASNetMobile | 95.56 | 95.50 | 95.50 | 95.50 |

### Comparison with prior work

| Method | Year | Classes | Performance (%) |
|---|---|---:|---:|
| YOLO | 2024 | 2 | 92.2 |
| SVM | 2022 | 2 | 94.12 |
| HOG + FAST | 2017 | 2 | 86 |
| ML | 2024 | 2 | 94 |
| CNN | 2022 | 2 | 94.44 |
| PCA + K-Means | 2015 | 11 | 91 |
| CNN | 2025 | 7 | 82.81 |
| MobileNetV2 + LSTM | 2021 | 8 | 85 |
| ML + LR | 2019 | 2 | 92.8 |
| CNN | 2022 | 3 | 96.7 |
| **Modified MobileNetV2 (this work)** | **2025** | **8** | **97** |

## 🚀 Getting Started

### Prerequisites

```bash
python >= 3.9
tensorflow >= 2.x
scikit-learn
numpy
pandas
matplotlib
```

### Installation

```bash
git clone https://github.com/<your-username>/Fish-Disease-Diagnosis.git
cd Fish-Disease-Diagnosis
pip install -r requirements.txt
```

### Usage

```bash
# Train a baseline model (e.g. InceptionV3, DenseNet121, NASNetMobile)
python code/baselines/train.py --model inceptionv3 --epochs 20 --batch_size 32

# Train the proposed model (Modified MobileNetV2)
python code/proposed/train.py --epochs 20 --batch_size 32

# Evaluate a trained model on the test set
python code/proposed/evaluate.py --weights checkpoints/mobilenetv2_best.h5
```

> 🛠️ Adjust script names/flags above once your actual training and evaluation scripts are added under `code/`.

## 📁 Project Structure

```
Fish-Disease_Diagnosis/
├── code/
│   ├── baselines/          # InceptionV3, InceptionResNetV2, DenseNet121, NASNetMobile
│   └── proposed/           # Modified MobileNetV2 (best-performing model)
│
├── results/
│   ├── training_curves/    # Loss & accuracy convergence plots per model
│   ├── confusion_matrices/ # Per-model confusion matrices
│   ├── f1_scores/          # Per-class F1-score charts
│   └── tables/             # Classification performance & comparison tables
│
└── diagrams/                # Methodology & architecture diagrams
```

## 🔮 Future Work

- [ ] Train/validate on 30–50 epochs to further reduce overfitting
- [ ] Explore additional data augmentation and optimization strategies
- [ ] Test on larger, more diverse fish image samples
- [ ] Deploy as a real-time, IoT-enabled aquaculture monitoring system

## 📄 Citation

If you use this work, please cite the paper:

> **Chayan Mondal Abir** and **Madhumitha Kulandaivel**, "A Comparative Analysis of Deep CNN Architectures for Automated Fish Disease Diagnosis in Aquaculture," *International Journal of Soft Computing and Artificial Intelligence (IJSCAI)*, vol. 13, no. 2, pp. 84–90, November 2025.
> [📖 Read Paper](http://iraj.in/journal/IJSCAI//paper_detail.php?paper_id=22341&name=A_Comparative_Analysis_of_Deep_CNN_Architectures_for_Automated_Fish_Disease_Diagnosis_in_Aquaculture) | [🏅 Certificate](https://drive.google.com/file/d/1OIsAzPhK08M3aiqLub6BG35K-by2Vk6S/view?usp=sharing)

```bibtex
@article{mondal2025fishdiseasediagnosis,
  title   = {A Comparative Analysis of Deep CNN Architectures for Automated Fish Disease Diagnosis in Aquaculture},
  author  = {Mondal Abir, Chayan and Kulandaivel, Madhumitha},
  journal = {International Journal of Soft Computing And Artificial Intelligence (IJSCAI)},
  volume  = {13},
  number  = {2},
  pages   = {84--90},
  year    = {2025},
  month   = {November},
  issn    = {2321-404X},
  url     = {http://iraj.in/journal/IJSCAI//paper_detail.php?paper_id=22341&name=A_Comparative_Analysis_of_Deep_CNN_Architectures_for_Automated_Fish_Disease_Diagnosis_in_Aquaculture}
}
```

## 👥 Authors

- **Chayan Mondal Abir** — Dept. of Computer Science and Engineering, SRM Institute of Science and Technology, Kattankulathur, India — `abirchayan2000@gmail.com`
- **Madhumitha Kulandaivel** — Dept. of Computing Technologies, SRM Institute of Science and Technology, Kattankulathur, India — `madhumik1@srmist.edu.in`

## 📝 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

<div align="center">

If this project helped you, consider giving it a ⭐!

</div>
