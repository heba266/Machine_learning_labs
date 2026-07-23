# Machine Learning Labs

> **Hands-on implementations of core ML algorithms — from KNN and neural networks built from scratch to PyTorch-based digit recognition and unsupervised clustering**

---

## 📋 Overview

This repository contains my **Machine Learning course labs and assignments** from the Computer &amp; Communication Engineering program at Alexandria University. Each lab demonstrates a fundamental ML concept with clean, well-documented implementations in Jupyter Notebooks and Python scripts.

The work progresses from **classical ML algorithms** (KNN) to **neural networks from scratch** (NumPy), then to **deep learning with PyTorch** (MNIST digit recognition), and finally **unsupervised learning** (clustering).

---

## 🗂 Repository Structure

```
Machine_learning_labs/
├── lab1/                              # KNN & Neural Networks from Scratch
│   ├── knn.ipynb                      # KNN classifier implementation
│   ├── neural_network.ipynb           # Neural network built from scratch (NumPy)
│   ├── ML_assignment_1.ipynb          # Assignment 1 solution
│   ├── merged_notebook.ipynb          # Combined KNN + NN notebook
│   ├── merged_notebook2.ipynb         # Extended version
│   ├── 8589_8652_9119_assignment/     # Group assignment files
│   ├── Assignment 1.pdf               # Assignment specification
│   ├── knn.html / knn.pdf             # Exported outputs
│   └── neural_network.pdf             # Exported output
│
├── lab2/                              # PyTorch Neural Networks & Digit Recognition
│   ├── numbers_recognition.py         # MNIST digit classifier (PyTorch)
│   ├── neural_network.ipynb           # Neural network in PyTorch
│   ├── cleaned.ipynb                  # Data cleaning & preprocessing
│   ├── main.py                        # Main training script
│   └── Assignment  2.pdf              # Assignment specification
│
├── lab3/                              # Classification / Regression Assignment
│   ├── Assignment  3.pdf              # Assignment specification
│   └── Assignment 3_attachments/      # Supporting data files
│
├── lab4/                              # Unsupervised Learning — Clustering
│   ├── clustering.ipynb               # K-Means & clustering algorithms
│   ├── clustering2 .ipynb             # Extended clustering analysis
│   └── Assignment 4.pdf               # Assignment specification
│
├── requirements.txt                   # Python dependencies
└── .gitignore
```

---

## 🔬 Lab Breakdown

### Lab 1: KNN Classification &amp; Neural Networks from Scratch

**Key Implementations:**

| Component | Description |
|-----------|-------------|
| **KNN Classifier** | Implemented K-Nearest Neighbors from scratch — Euclidean distance computation, k-value tuning, and accuracy evaluation on classification datasets |
| **Neural Network (NumPy)** | Built a feedforward neural network **from scratch using only NumPy** — forward propagation, backpropagation, gradient descent, and weight updates |

**Concepts Covered:**
- Distance metrics (Euclidean, Manhattan)
- Hyperparameter tuning (k-value selection)
- Activation functions (Sigmoid, ReLU)
- Loss functions (Cross-Entropy, MSE)
- Backpropagation and chain rule
- Learning rate and convergence

---

### Lab 2: PyTorch Neural Networks &amp; MNIST Digit Recognition

**Key Implementation — `numbers_recognition.py`:**

```python
# 3-Layer Neural Network for MNIST
class NeuralNet(nn.Module):
    def __init__(self):
        super(NeuralNet, self).__init__()
        self.model = nn.Sequential(
            nn.Flatten(),                    # 28×28 → 784
            nn.Linear(28*28, 128), nn.ReLU(),  # Input → Hidden 1
            nn.Linear(128, 64), nn.ReLU(),      # Hidden 1 → Hidden 2
            nn.Linear(64, 10)                    # Hidden 2 → Output (10 digits)
        )
```

**Pipeline:**
1. **Data Loading:** MNIST dataset via `torchvision.datasets`
2. **Train/Val/Test Split:** 60% / 20% / 20% (stratified)
3. **DataLoader:** Batch size 64 with shuffling
4. **Model:** 3-layer fully connected network (784 → 128 → 64 → 10)
5. **Training:** CrossEntropyLoss + SGD optimizer (lr=0.01)

**Concepts Covered:**
- PyTorch tensors and autograd
- `nn.Module` and `nn.Sequential`
- DataLoader and batching
- Stratified train/val/test splitting
- Cross-entropy loss for multi-class classification

---

### Lab 3: Classification / Regression Assignment

Applied ML techniques to a structured dataset with feature engineering, model selection, and performance evaluation. Includes data preprocessing, model training, and result analysis.

---

### Lab 4: Unsupervised Learning — Clustering

**Key Implementations:**

| Component | Description |
|-----------|-------------|
| **K-Means Clustering** | Implemented K-Means from scratch — centroid initialization, iterative assignment, convergence analysis |
| **Cluster Evaluation** | Elbow method for optimal k selection, Silhouette score analysis |
| **Dimensionality Reduction** | PCA for visualization of high-dimensional clusters |

**Concepts Covered:**
- K-Means algorithm and convergence
- Elbow method and inertia analysis
- Silhouette coefficient for cluster quality
- PCA for cluster visualization
- Feature scaling and normalization

---

## 🛠 Installation &amp; Setup

```bash
# Clone the repository
git clone https://github.com/heba266/Machine_learning_labs.git
cd Machine_learning_labs

# Install dependencies
pip install -r requirements.txt
```

### Key Dependencies

- **Python 3.7+**
- **NumPy** — Neural network from scratch
- **PyTorch + torchvision** — MNIST digit recognition
- **Scikit-learn** — Data splitting, evaluation metrics
- **Matplotlib** — Visualizations and cluster plots
- **Pandas** — Data manipulation
- **Jupyter** — Interactive notebooks

---

## 🚀 Usage

### Run KNN Classifier (Lab 1)

```bash
jupyter notebook lab1/knn.ipynb
```

### Run Neural Network from Scratch (Lab 1)

```bash
jupyter notebook lab1/neural_network.ipynb
```

### Run MNIST Digit Recognition (Lab 2)

```bash
python lab2/numbers_recognition.py
```

### Run Clustering Analysis (Lab 4)

```bash
jupyter notebook lab4/clustering.ipynb
```

---

## 📊 Topics Summary

| Lab | Topic | Algorithms | Framework |
|-----|-------|------------|-----------|
| 1 | Supervised Learning | KNN, Feedforward NN | NumPy (from scratch) |
| 2 | Deep Learning | Multi-layer Perceptron | PyTorch |
| 3 | Classification/Regression | Feature Engineering, Model Selection | Scikit-learn |
| 4 | Unsupervised Learning | K-Means, PCA | NumPy, Scikit-learn |

---

## 🔗 Related Projects

| Repository | Description |
|------------|-------------|
| [bev_cnn](https://github.com/heba266/bev_cnn) | CNN-based multi-camera Bird's-Eye-View generation |
| [uber_data_analysis](https://github.com/heba266/uber_data_analysis) | Uber trip analysis with PCA + K-Means clustering |
| [advanced-ecommerce-analytics](https://github.com/heba266/advanced-ecommerce-analytics) | E-commerce data analysis and case studies |
| [people_management_analysis](https://github.com/heba266/people_management_analysis) | HR analytics with transformer-based NLP |

---

## 👤 Author

**Heba El-Afifi** — Computer &amp; Communication Engineering, Alexandria University  
📧 iheba3930@gmail.com | 🐙 [github.com/heba266](https://github.com/heba266)

---

## 📄 License

This project is released under the MIT License.
