"""Tests for Mean Corruption Error (mCE)."""

from __future__ import annotations

import os
import sys

import pytest

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from src.metrics.mce import compute_mce


def test_mce_toy_example() -> None:
    corruption_errors = {
        "noise": [0.2, 0.3, 0.4],
        "blur": [0.1, 0.2, 0.1],
    }
    alexnet_baseline = {
        "noise": [0.4, 0.6, 0.5],
        "blur": [0.2, 0.4, 0.2],
    }

    expected_noise = (0.2 + 0.3 + 0.4) / 3 / ((0.4 + 0.6 + 0.5) / 3)
    expected_blur = (0.1 + 0.2 + 0.1) / 3 / ((0.2 + 0.4 + 0.2) / 3)
    expected = (expected_noise + expected_blur) / 2

    assert compute_mce(corruption_errors, alexnet_baseline) == pytest.approx(expected)


def test_mce_shape_validation() -> None:
    corruption_errors = {"noise": [0.2, 0.3]}
    alexnet_baseline = {"noise": [0.4]}

    with pytest.raises(ValueError, match="same number of severities"):
        compute_mce(corruption_errors, alexnet_baseline)
