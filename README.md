# Deep Feature Embedding & Face Recognition via Angular Margin Loss

This repository contains a complete PyTorch implementation and comparative analysis of standard **Softmax Loss** versus **Inter-class Angular Margin (IAM) Loss** (inspired by ArcFace/CosFace architectures). The project focuses on representation learning and demonstrating how angular margin constraints significantly improve feature discrimination on a hypersphere—a fundamental concept in modern Face Recognition pipelines.

---

## 1. Overview & Objectives
Standard Convolutional Neural Networks (CNNs) trained with Softmax Cross-Entropy often fail to produce highly discriminative feature representations for open-set recognition tasks like face verification. The objective of this project is to:
* Implement a custom **Angular Margin Classifier** in PyTorch from scratch.
* Apply $L_2$ normalization to both feature embeddings and classifier weights to project them onto a unit hypersphere where $\cos(\theta)$ directly represents linear similarity.
* Introduce an explicit angular margin $m$ to enforce **intra-class compactness** and **inter-class discrepancy**.
* Analyze and visualize decision boundaries and class separations using **PCA** and empirical angular measurements.

---

## 2. Methodology & Architecture

### Data Pipeline & Preprocessing
* A synthetic 10-class dataset (`20,000` samples of $14 \times 14$ grayscale images) was generated with Gaussian distributions to rigorously test class separability.
* Exploratory Data Analysis (EDA) includes feature covariance matrix visualization, histograms, and a baseline Mean Distance Classifier which established linear separation baselines.

### Model Architectures
1. **Baseline Softmax CNN:** A standard 2-block convolutional network (`Conv2D -> BatchNorm -> ReLU -> MaxPool`) extracting 32-dimensional features before classification.
2. **Angular Margin CNN (Embedding Network):** Features a modified linear layer projecting convolutional outputs into a dense **128-dimensional embedding space**, followed by a custom classifier layer implementing:
   $$\text{Logits} = s \cdot (\cos(\theta_{y, i}) - m)$$
   where $m=0.3$ is the angular margin and $s=30.0$ is the logit scaling factor.

---

## 3. Key Results & Empirical Analysis

While both models achieve high classification accuracy on the test set, examining the geometric geometry of the extracted embeddings reveals the massive superiority of margin-based optimization:

| Metric / Analysis | Softmax CNN | Angular Margin CNN |
| :--- | :---: | :---: |
| **Test Accuracy** | **100.00%** | **95.75%** |
| **Embedding Dimension** | 32 | 128 (Normalized) |
| **Mean Inter-class Angle** | **69.15°** | **94.98°** |
| **Feature Space Geometry** | Locally clustered, overlapping margins | Widely separated, near-orthogonal centers |

### What Do These Results Mean?
* **Superior Angular Separation:** The Mean Inter-class Angle increased drastically from **69.15°** (Softmax) to **94.98°** (Angular Margin). An angle close to 90° indicates that class centers are nearly orthogonal on the unit hypersphere, maximizing the decision boundary between different classes.
* **Regularization Effect:** By penalizing the cosine distance during training, the Angular Margin Loss acts as a strong geometric regularizer, preventing the model from merely finding a trivial linear boundary and forcing it to learn tight, robust, and robust clusters suitable for verification tasks.

---

## Repository Structure
```text              
├── Angular-Margin-Loss.ipynb                   # Complete PyTorch implementation, training & PCA plots
├── README.md                   # Project documentation
