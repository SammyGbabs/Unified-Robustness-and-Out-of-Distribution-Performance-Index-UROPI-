"""Evaluate CIFAR-10 vs CIFAR-10-C accuracy using a pretrained RobustBench model."""

from __future__ import annotations

import argparse
import os
import sys

import torch
from robustbench.utils import load_model
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from src.datasets.cifar10c import create_cifar10c_dataloader


def evaluate_accuracy(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> float:
    """Compute top-1 accuracy for a model over a DataLoader."""

    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
            total += labels.size(0)

    return 100.0 * correct / total if total > 0 else 0.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate CIFAR-10-C loader accuracy.")
    parser.add_argument("--data-root", type=str, default="./data", help="Root for datasets.")
    parser.add_argument("--batch-size", type=int, default=256, help="Batch size for evaluation.")
    parser.add_argument("--num-workers", type=int, default=2, help="DataLoader workers.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = load_model(model_name="Standard", dataset="cifar10", threat_model="Linf")
    model = model.to(device)
    model.eval()

    transform = transforms.Compose([transforms.ToTensor()])

    clean_dataset = datasets.CIFAR10(
        root=args.data_root,
        train=False,
        download=True,
        transform=transform,
    )
    clean_loader = DataLoader(
        clean_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    corruption_loader = create_cifar10c_dataloader(
        root=args.data_root,
        corruption_type="gaussian_noise",
        severity=1,
        transform=transform,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    clean_acc = evaluate_accuracy(model, clean_loader, device)
    corruption_acc = evaluate_accuracy(model, corruption_loader, device)

    print(f"Clean CIFAR-10 accuracy: {clean_acc:.2f}%")
    print("CIFAR-10-C (gaussian_noise, severity=1) accuracy: " f"{corruption_acc:.2f}%")


if __name__ == "__main__":
    main()
