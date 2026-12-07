"""
evaluate_resnet.py
Load the fine-tuned ResNet-50 model from resnet50_cifar10.pth, evaluate on
the CIFAR-10 test set, save metrics, and extract sample images for the dashboard.
"""

import os
import time
import json
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import numpy as np
from PIL import Image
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

def build_resnet50_model():
    """Build the exact ResNet50 architecture used during training."""
    model = models.resnet50(weights=None)
    model.fc = nn.Sequential(
        nn.Dropout(p=0.5),
        nn.Linear(2048, 1024),
        nn.BatchNorm1d(1024),
        nn.ReLU(inplace=True),
        nn.Dropout(p=0.5),
        nn.Linear(1024, 512),
        nn.BatchNorm1d(512),
        nn.ReLU(inplace=True),
        nn.Dropout(p=0.5),
        nn.Linear(512, 10)
    )
    return model

def load_resnet50_weights(model_path="resnet50_cifar10.pth", device="cpu"):
    if not os.path.exists(model_path):
        # Also check fallback locations
        alt_path = os.path.join("saved_models", os.path.basename(model_path))
        if os.path.exists(alt_path):
            model_path = alt_path
        else:
            raise FileNotFoundError(f"Model file not found at {model_path} or {alt_path}")

    model = build_resnet50_model()
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    print(f"Loaded ResNet-50 weights from {model_path} onto {device}")
    return model

def extract_sample_images(test_dataset, output_dir="sample_images"):
    """Save 1 representative image per class for interactive demo testing."""
    os.makedirs(output_dir, exist_ok=True)
    saved_classes = set()
    raw_data = test_dataset.data
    raw_targets = test_dataset.targets

    for img_arr, label_idx in zip(raw_data, raw_targets):
        class_name = CLASSES[label_idx]
        if class_name not in saved_classes:
            out_path = os.path.join(output_dir, f"{class_name}.png")
            if not os.path.exists(out_path):
                img = Image.fromarray(img_arr)
                img.save(out_path)
            saved_classes.add(class_name)
        if len(saved_classes) == len(CLASSES):
            break
    print(f"Extracted {len(saved_classes)} sample images into {output_dir}/")

def evaluate_resnet(model, test_loader, device="cpu"):
    print("\nEvaluating ResNet-50 on CIFAR-10 Test Set (10,000 images)...")
    all_preds = []
    all_labels = []

    t0 = time.time()
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            preds = outputs.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())
    total_eval_time = time.time() - t0

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    avg_latency_ms = (total_eval_time / len(all_labels)) * 1000.0

    acc = float(accuracy_score(all_labels, all_preds) * 100.0)
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(all_labels, all_preds, average='macro', zero_division=0)
    p_weighted, r_weighted, f1_weighted, _ = precision_recall_fscore_support(all_labels, all_preds, average='weighted', zero_division=0)
    cm = confusion_matrix(all_labels, all_preds).tolist()

    # Per-class metrics
    p_per_class, r_per_class, f1_per_class, support_per_class = precision_recall_fscore_support(
        all_labels, all_preds, average=None, zero_division=0
    )
    per_class_metrics = {}
    for idx, name in enumerate(CLASSES):
        per_class_metrics[name] = {
            "precision": float(p_per_class[idx] * 100.0),
            "recall": float(r_per_class[idx] * 100.0),
            "f1_score": float(f1_per_class[idx] * 100.0),
            "support": int(support_per_class[idx])
        }

    print("\n=== ResNet-50 Classification Report ===")
    print(classification_report(all_labels, all_preds, target_names=CLASSES, digits=4))
    print(f"Overall Accuracy: {acc:.2f}%")
    print(f"Macro F1-Score: {f1_macro * 100:.2f}%")
    print(f"Avg Inference Latency: {avg_latency_ms:.2f} ms/image")

    metrics = {
        "model_name": "ResNet-50 (Deep Learning)",
        "model_type": "Deep Residual Convolutional Network (Transfer Learning)",
        "backbone": "ResNet-50 (Pretrained ImageNet weights)",
        "accuracy": acc,
        "macro_precision": float(p_macro * 100.0),
        "macro_recall": float(r_macro * 100.0),
        "macro_f1": float(f1_macro * 100.0),
        "weighted_f1": float(f1_weighted * 100.0),
        "avg_latency_ms": float(avg_latency_ms),
        "confusion_matrix": cm,
        "per_class": per_class_metrics,
        "classes": CLASSES
    }

    return metrics

def update_benchmark_file(resnet_metrics, benchmark_path="saved_models/benchmark_metrics.json"):
    os.makedirs(os.path.dirname(benchmark_path), exist_ok=True)
    benchmark_data = {}
    if os.path.exists(benchmark_path):
        try:
            with open(benchmark_path, "r") as f:
                benchmark_data = json.load(f)
        except Exception:
            benchmark_data = {}

    benchmark_data["resnet50"] = resnet_metrics
    with open(benchmark_path, "w") as f:
        json.dump(benchmark_data, f, indent=4)
    print(f"Updated benchmark records in {benchmark_path}")

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    test_dataset = datasets.CIFAR10(
        root="./data",
        train=False,
        download=True,
        transform=transform
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=128,
        shuffle=False,
        num_workers=0
    )

    # Extract sample images for demo testing in Streamlit
    extract_sample_images(test_dataset, output_dir="sample_images")

    model = load_resnet50_weights("resnet50_cifar10.pth", device=device)
    metrics = evaluate_resnet(model, test_loader, device=device)

    # Save metrics
    os.makedirs("saved_models", exist_ok=True)
    metrics_path = "saved_models/resnet_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=4)
    print(f"Saved metrics to {metrics_path}")

    update_benchmark_file(metrics)
    print("ResNet-50 evaluation completed successfully!")

if __name__ == "__main__":
    main()
