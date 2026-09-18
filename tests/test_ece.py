"""Tests for Expected Calibration Error (ECE)."""

from __future__ import annotations

import os
import sys

import pytest
import torch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from src.metrics.ece import compute_ece


def test_ece_perfect_predictions() -> None:
    logits = torch.tensor([[10.0, -10.0], [-10.0, 10.0]])
    labels = torch.tensor([0, 1])
    ece = compute_ece(logits, labels, n_bins=15)
    assert ece == 0.0


def test_ece_random_predictions() -> None:
    torch.manual_seed(7)
    logits = torch.randn(128, 5)
    labels = torch.randint(0, 5, (128,))
    ece = compute_ece(logits, labels, n_bins=15)
    assert 0.0 <= ece <= 1.0
    assert ece > 0.0


def test_ece_matches_torchmetrics() -> None:
    torchmetrics = pytest.importorskip("torchmetrics")

    torch.manual_seed(11)
    logits = torch.randn(256, 10)
    labels = torch.randint(0, 10, (256,))

    probabilities = torch.softmax(logits, dim=1)
    ece = compute_ece(logits, labels, n_bins=15)

    try:
        metric = torchmetrics.classification.CalibrationError(
            task="multiclass",
            num_classes=10,
            n_bins=15,
            norm="l1",
        )
    except TypeError:
        metric = torchmetrics.classification.MulticlassCalibrationError(num_classes=10, n_bins=15, norm="l1")

    torchmetrics_ece = float(metric(probabilities, labels).item())
    difference = abs(ece - torchmetrics_ece)

    assert difference < 1e-6, f"ECE difference {difference} too large"
