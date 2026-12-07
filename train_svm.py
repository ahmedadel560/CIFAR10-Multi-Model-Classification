"""
train_svm.py
Train and evaluate a Support Vector Machine (SVM) model on CIFAR-10 using
StandardScaler + PCA dimensionality reduction on the full 50,000 training dataset.
Saves the trained pipeline to saved_models/svm_pipeline.joblib and
metrics to saved_models/svm_metrics.json.
"""

import os
import time
import json
import numpy as np
import joblib
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report
)

CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

def load_cifar10_data(n_train_samples=None):
    print("Loading full CIFAR-10 dataset (50,000 training, 10,000 test)...")
    try:
        import datasets
        print("Loading from HuggingFace cached dataset...")
        ds = datasets.load_dataset("cifar10")
        if n_train_samples and n_train_samples < 50000:
            print(f"Sampling {n_train_samples} training examples...")
            train_split = ds["train"].shuffle(seed=42).select(range(n_train_samples))
        else:
            train_split = ds["train"]

        X_train = np.array([np.array(im) for im in train_split["img"]]).reshape(len(train_split), -1).astype(np.float32) / 255.0
        y_train = np.array(train_split["label"])

        X_test = np.array([np.array(im) for im in ds["test"]["img"]]).reshape(10000, -1).astype(np.float32) / 255.0
        y_test = np.array(ds["test"]["label"])

    except Exception as e:
        print(f"HuggingFace dataset loader encountered: {e}. Falling back to torchvision...")
        from torchvision import datasets as tv_datasets
        train_set = tv_datasets.CIFAR10(root="./data", train=True, download=True)
        test_set = tv_datasets.CIFAR10(root="./data", train=False, download=True)
        X_train_full = train_set.data.reshape(len(train_set.data), -1).astype(np.float32) / 255.0
        y_train_full = np.array(train_set.targets)
        X_test = test_set.data.reshape(len(test_set.data), -1).astype(np.float32) / 255.0
        y_test = np.array(test_set.targets)

        if n_train_samples and n_train_samples < len(X_train_full):
            np.random.seed(42)
            indices = np.random.choice(len(X_train_full), n_train_samples, replace=False)
            X_train = X_train_full[indices]
            y_train = y_train_full[indices]
        else:
            X_train, y_train = X_train_full, y_train_full

    print(f"Training shape: {X_train.shape}, Test shape: {X_test.shape}")
    return X_train, y_train, X_test, y_test

def train_and_eval_svm(X_train, y_train, X_test, y_test, n_components=50, C=1.0):
    print("\nInitializing Pipeline: StandardScaler -> PCA(50) -> Calibrated Linear SVM...")
    base_svc = LinearSVC(C=C, dual=False, max_iter=2000, random_state=42)
    calibrated_svm = CalibratedClassifierCV(estimator=base_svc, cv=3)

    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('pca', PCA(n_components=n_components, random_state=42)),
        ('svm', calibrated_svm)
    ])

    print("Fitting SVM Pipeline on all 50,000 samples...")
    t0 = time.time()
    pipeline.fit(X_train, y_train)
    train_time = time.time() - t0
    print(f"Training completed in {train_time:.2f} seconds.")

    pca_var = float(np.sum(pipeline.named_steps['pca'].explained_variance_ratio_) * 100)
    print(f"Total variance explained by {n_components} PCA components: {pca_var:.2f}%")

    print("\nEvaluating on 10,000 Test Images...")
    t1 = time.time()
    y_pred = pipeline.predict(X_test)
    eval_time = time.time() - t1
    avg_latency_ms = (eval_time / len(X_test)) * 1000.0

    acc = float(accuracy_score(y_test, y_pred) * 100.0)
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(y_test, y_pred, average='macro', zero_division=0)
    p_weighted, r_weighted, f1_weighted, _ = precision_recall_fscore_support(y_test, y_pred, average='weighted', zero_division=0)
    cm = confusion_matrix(y_test, y_pred).tolist()

    p_per_class, r_per_class, f1_per_class, support_per_class = precision_recall_fscore_support(
        y_test, y_pred, average=None, zero_division=0
    )
    per_class_metrics = {}
    for idx, name in enumerate(CLASSES):
        per_class_metrics[name] = {
            "precision": float(p_per_class[idx] * 100.0),
            "recall": float(r_per_class[idx] * 100.0),
            "f1_score": float(f1_per_class[idx] * 100.0),
            "support": int(support_per_class[idx])
        }

    print("\n=== SVM Classification Report ===")
    print(classification_report(y_test, y_pred, target_names=CLASSES, digits=4))
    print(f"Overall Accuracy: {acc:.2f}%")
    print(f"Macro F1-Score: {f1_macro * 100:.2f}%")
    print(f"Avg Inference Latency: {avg_latency_ms:.2f} ms/image")

    metrics = {
        "model_name": "Support Vector Machine (SVM)",
        "model_type": "Classical ML (Linear Hyperplane + Platt Calibration)",
        "kernel": "Linear (Calibrated)",
        "C": C,
        "pca_components": n_components,
        "pca_variance_explained": pca_var,
        "accuracy": acc,
        "macro_precision": float(p_macro * 100.0),
        "macro_recall": float(r_macro * 100.0),
        "macro_f1": float(f1_macro * 100.0),
        "weighted_f1": float(f1_weighted * 100.0),
        "training_time_seconds": float(train_time),
        "avg_latency_ms": float(avg_latency_ms),
        "confusion_matrix": cm,
        "per_class": per_class_metrics,
        "classes": CLASSES
    }

    return pipeline, metrics

def update_benchmark_file(svm_metrics, benchmark_path="saved_models/benchmark_metrics.json"):
    os.makedirs(os.path.dirname(benchmark_path), exist_ok=True)
    benchmark_data = {}
    if os.path.exists(benchmark_path):
        try:
            with open(benchmark_path, "r") as f:
                benchmark_data = json.load(f)
        except Exception:
            benchmark_data = {}

    benchmark_data["svm"] = svm_metrics
    with open(benchmark_path, "w") as f:
        json.dump(benchmark_data, f, indent=4)
    print(f"Updated benchmark records in {benchmark_path}")

def main():
    os.makedirs("saved_models", exist_ok=True)
    X_train, y_train, X_test, y_test = load_cifar10_data(n_train_samples=None)
    pipeline, metrics = train_and_eval_svm(X_train, y_train, X_test, y_test)

    model_path = "saved_models/svm_pipeline.joblib"
    print(f"Saving SVM pipeline to {model_path}...")
    joblib.dump(pipeline, model_path)

    metrics_path = "saved_models/svm_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=4)
    print(f"Saved metrics to {metrics_path}")

    update_benchmark_file(metrics)
    print("SVM training & evaluation completed successfully!")

if __name__ == "__main__":
    main()
