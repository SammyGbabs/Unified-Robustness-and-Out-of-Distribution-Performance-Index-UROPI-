"""Smoke tests for AutoAttack wrapper."""

from __future__ import annotations

import os
import sys

import pytest
import torch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from src.attacks.autoattack_wrapper import run_autoattack_stub


def test_autoattack_smoke() -> None:
    pytest.importorskip("autoattack")

    torch.manual_seed(3)
    model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3 * 8 * 8, 10))

    images = torch.rand(100, 3, 8, 8)
    labels = torch.randint(0, 10, (100,))

    accuracy = run_autoattack_stub(model, images, labels, eps=1.0 / 255.0, attacks_to_run=["apgd-ce"])

    assert isinstance(accuracy, float)
    assert 0.0 <= accuracy <= 1.0
