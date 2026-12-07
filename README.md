# CIFAR-10 Image Classification: Multi-Model Comparison

## 1. Project Overview

This project implements and compares three image classification models on the CIFAR-10 dataset:

1. **ResNet-50** – A deep learning model based on residual convolutional neural networks, pretrained on ImageNet and fine-tuned on CIFAR-10.
2. **Support Vector Machine (SVM)** – A classical machine learning classifier using a calibrated linear SVM.
3. **K-Nearest Neighbors (KNN)** – A distance-weighted instance-based classifier.

The project includes model evaluation scripts, saved trained models, benchmark results, and an interactive Streamlit dashboard for image classification and performance comparison.

## 2. Dataset: CIFAR-10

CIFAR-10 is a widely used image classification dataset containing:

- 60,000 color images.
- Image dimensions: 32 × 32 pixels.
- 50,000 training images.
- 10,000 test images.
- 10 object categories.

The ten classes are:

Airplane, Automobile, Bird, Cat, Deer, Dog, Frog, Horse, Ship, and Truck.

Each image belongs to exactly one of these categories.

## 3. Models and Methodology

### 3.1 ResNet-50

ResNet-50 is a 50-layer residual convolutional neural network.

- Uses pretrained ImageNet weights.
- Fine-tuned for CIFAR-10 classification.
- Learns hierarchical visual features through convolutional layers.
- Uses residual connections to improve information and gradient flow.

### 3.2 Support Vector Machine (SVM)

The SVM model uses a calibrated linear classifier.

Its preprocessing and classification pipeline consists of:

1. StandardScaler.
2. PCA with 50 components.
3. Calibrated Linear SVM.

The PCA transformation reduces the original 3,072 pixel features to 50 features.

### 3.3 K-Nearest Neighbors (KNN)

KNN is an instance-based machine learning algorithm.

Its pipeline consists of:

1. StandardScaler.
2. PCA with 50 components.
3. KNeighborsClassifier with k = 5.
4. Distance-based weighting.

The classifier uses the five nearest training samples to make predictions, giving closer neighbors greater influence.

## 4. Benchmark Results

The following results are obtained from the project's saved benchmark metrics.

| Metric | ResNet-50 | SVM | KNN |
|---|---:|---:|---:|
| Test Accuracy | 94.90% | 37.33% | 41.24% |
| Macro Precision | 94.88% | 36.79% | 44.74% |
| Macro Recall | 94.90% | 37.33% | 41.24% |
| Macro F1-Score | 94.89% | 36.80% | 41.12% |
| Weighted F1-Score | 94.90% | 36.80% | 41.12% |
| Average Inference Latency | 12.5 ms | 0.02437 ms | 0.3196 ms |

### 4.1 Results Analysis

- **ResNet-50** achieves the highest classification accuracy, reaching 94.90%.
- **KNN** achieves higher accuracy than SVM, with 41.24% compared to 37.33%.
- **SVM** has the lowest average inference latency among the three models.
- The results demonstrate the advantage of learned deep visual representations over the classical PCA-based approaches in this image classification task.

## 5. Repository Structure

```text
deep_pattern_project/
|
|-- app.py
|-- train_knn.py
|-- train_svm.py
|-- evaluate_resnet.py
|-- cifar10_using_resnet50.ipynb
|-- resnet50_cifar10.pth
|-- requirements.txt
|-- README.md
|-- .gitignore
|-- .gitattributes
|
|-- sample_images/
|   |-- airplane.png
|   |-- automobile.png
|   |-- bird.png
|   |-- cat.png
|   |-- deer.png
|   |-- dog.png
|   |-- frog.png
|   |-- horse.png
|   |-- ship.png
|   |-- truck.png
|
|-- saved_models/
    |-- svm_pipeline.joblib
    |-- knn_pipeline.joblib
    |-- svm_metrics.json
    |-- knn_metrics.json
    |-- benchmark_metrics.json
```

## 6. Installation

### Requirements

- Python 3.9 or later.
- pip.
- Git (optional).

### Create a Virtual Environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Install Dependencies

```powershell
pip install -r requirements.txt
```

## 7. Training and Evaluation

### Train KNN

```powershell
python train_knn.py
```

This script trains and evaluates the KNN pipeline and saves the resulting model and metrics under `saved_models/`.

### Train SVM

```powershell
python train_svm.py
```

This script trains and evaluates the calibrated linear SVM pipeline and saves the resulting model and metrics under `saved_models/`.

### Evaluate ResNet-50

```powershell
python evaluate_resnet.py
```

This script loads the saved ResNet-50 weights, evaluates the model, and updates the benchmark metrics. It also extracts sample images for the dashboard.

## 8. Running the Dashboard

Start the Streamlit application:

```powershell
python -m streamlit run app.py
```

Streamlit will display a local URL in the terminal. Open that URL in a web browser to access the dashboard.

## 9. Dashboard Features

The dashboard provides:

- Model performance comparison.
- Accuracy, precision, recall, and F1-score visualization.
- Per-class performance analysis.
- Confusion matrix visualization.
- Image upload for classification.
- Built-in sample image gallery.
- Individual predictions using ResNet-50, SVM, and KNN.
- Side-by-side comparison of predictions from all three models.
- Prediction confidence and inference latency information.

## 10. Technologies Used

- Python
- PyTorch
- Torchvision
- Scikit-learn
- NumPy
- Pandas
- Joblib
- Streamlit
- Plotly
- Pillow

## 11. Project Purpose

The main objective of this project is to study and compare deep learning and classical machine learning approaches for image classification.

By evaluating ResNet-50, SVM, and KNN on the same dataset, the project highlights differences in classification performance, feature representation, and inference speed.
