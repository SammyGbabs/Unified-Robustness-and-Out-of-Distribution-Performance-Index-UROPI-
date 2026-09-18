"""Tests for CIFAR-10-C dataset utilities."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from src.datasets.cifar10c import CIFAR10CDataset


def _write_fake_cifar10c(root: str, corruption_type: str = "gaussian_noise", total: int = 50) -> None:
    data_dir = os.path.join(root, "CIFAR-10-C")
    os.makedirs(data_dir, exist_ok=True)

    images = np.zeros((total, 32, 32, 3), dtype=np.uint8)
    labels = (np.arange(total) % 10).astype(np.int64)

    np.save(os.path.join(data_dir, f"{corruption_type}.npy"), images)
    np.save(os.path.join(data_dir, "labels.npy"), labels)


def test_cifar10c_length(tmp_path: Path) -> None:
    _write_fake_cifar10c(str(tmp_path), total=50)
    dataset = CIFAR10CDataset(root=str(tmp_path), corruption_type="gaussian_noise", severity=1)
    assert len(dataset) == 10


def test_cifar10c_sample_retrieval(tmp_path: Path) -> None:
    _write_fake_cifar10c(str(tmp_path), total=50)
    dataset = CIFAR10CDataset(root=str(tmp_path), corruption_type="gaussian_noise", severity=1)
    image, label = dataset[0]

    assert isinstance(image, torch.Tensor)
    assert image.shape == (3, 32, 32)
    assert isinstance(label, int)


def test_invalid_corruption_type_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="corruption_type"):
        CIFAR10CDataset(root=str(tmp_path), corruption_type="not_real", severity=1)


def test_invalid_severity_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="severity"):
        CIFAR10CDataset(root=str(tmp_path), corruption_type="gaussian_noise", severity=0)
