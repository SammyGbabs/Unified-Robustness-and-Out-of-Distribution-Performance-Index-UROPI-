"""Tests for the UROPI composite index and ranking stability score."""

from __future__ import annotations

import os
import sys

import pytest

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from src.uropi import ranking_stability_score, uropi


def _metrics(acc: float, adv_acc: float, mce: float, ece: float) -> dict[str, float]:
    return {"acc": acc, "adv_acc": adv_acc, "mce": mce, "ece": ece}


def test_uropi_uniform_weights_matches_hand_computation() -> None:
    metrics = _metrics(acc=0.9, adv_acc=0.5, mce=0.6, ece=0.05)
    weights = [0.25, 0.25, 0.25, 0.25]
    expected = 0.25 * (0.9 + 0.5 + (1 - 0.6) + (1 - 0.05))
    assert uropi(metrics, weights) == pytest.approx(expected)


def test_uropi_accuracy_only_weight_recovers_accuracy() -> None:
    metrics = _metrics(acc=0.87, adv_acc=0.3, mce=0.7, ece=0.1)
    assert uropi(metrics, [1.0, 0.0, 0.0, 0.0]) == pytest.approx(0.87)


def test_uropi_can_go_negative_when_mce_exceeds_one() -> None:
    metrics = _metrics(acc=0.4, adv_acc=0.0, mce=1.5, ece=0.5)
    score = uropi(metrics, [0.0, 0.0, 1.0, 0.0])
    assert score == pytest.approx(-0.5)


def test_uropi_clip_bounds_score_in_unit_interval() -> None:
    metrics = _metrics(acc=0.4, adv_acc=0.0, mce=1.5, ece=0.5)
    score = uropi(metrics, [0.0, 0.0, 1.0, 0.0], clip=True)
    assert score == pytest.approx(0.0)


def test_uropi_rejects_weights_not_summing_to_one() -> None:
    metrics = _metrics(acc=0.9, adv_acc=0.5, mce=0.6, ece=0.05)
    with pytest.raises(ValueError, match="sum to 1"):
        uropi(metrics, [0.5, 0.5, 0.5, 0.5])


def test_uropi_rejects_negative_weights() -> None:
    metrics = _metrics(acc=0.9, adv_acc=0.5, mce=0.6, ece=0.05)
    with pytest.raises(ValueError, match="non-negative"):
        uropi(metrics, [1.2, -0.2, 0.0, 0.0])


def test_uropi_rejects_wrong_length_weights() -> None:
    metrics = _metrics(acc=0.9, adv_acc=0.5, mce=0.6, ece=0.05)
    with pytest.raises(ValueError, match="length 4"):
        uropi(metrics, [0.5, 0.5, 0.0])


def test_uropi_rejects_missing_metric_keys() -> None:
    metrics = {"acc": 0.9, "adv_acc": 0.5, "mce": 0.6}
    with pytest.raises(ValueError, match="missing"):
        uropi(metrics, [0.25, 0.25, 0.25, 0.25])


def test_ranking_stability_top1_fractions_sum_to_one() -> None:
    model_metrics = {
        "A": _metrics(acc=0.95, adv_acc=0.30, mce=0.40, ece=0.05),
        "B": _metrics(acc=0.85, adv_acc=0.70, mce=0.30, ece=0.10),
        "C": _metrics(acc=0.80, adv_acc=0.50, mce=0.25, ece=0.02),
    }
    scores = ranking_stability_score(model_metrics, n_samples=500, top_k=1, seed=0)
    assert set(scores) == {"A", "B", "C"}
    assert sum(scores.values()) == pytest.approx(1.0)


def test_ranking_stability_dominant_model_scores_one() -> None:
    # Model "best" Pareto-dominates the others on every axis, so it must be
    # rank 1 for every priority vector regardless of how weights are sampled.
    model_metrics = {
        "best": _metrics(acc=0.95, adv_acc=0.80, mce=0.20, ece=0.02),
        "mid": _metrics(acc=0.85, adv_acc=0.60, mce=0.40, ece=0.05),
        "worst": _metrics(acc=0.70, adv_acc=0.40, mce=0.60, ece=0.10),
    }
    scores = ranking_stability_score(model_metrics, n_samples=200, top_k=1, seed=42)
    assert scores["best"] == pytest.approx(1.0)
    assert scores["mid"] == pytest.approx(0.0)
    assert scores["worst"] == pytest.approx(0.0)


def test_ranking_stability_flips_between_mirror_specialists() -> None:
    # Two models that mirror each other across the four axes. By symmetry of
    # Dirichlet(1,1,1,1) each should take rank 1 on roughly half the samples,
    # proving the index produces real ranking flips rather than always
    # favoring one model.
    model_metrics = {
        "clean_calib_specialist": _metrics(acc=0.95, adv_acc=0.15, mce=0.85, ece=0.05),
        "adv_corruption_specialist": _metrics(acc=0.15, adv_acc=0.95, mce=0.05, ece=0.85),
    }
    scores = ranking_stability_score(model_metrics, n_samples=2000, top_k=1, seed=7)
    assert scores["clean_calib_specialist"] == pytest.approx(0.5, abs=0.05)
    assert scores["adv_corruption_specialist"] == pytest.approx(0.5, abs=0.05)
    assert sum(scores.values()) == pytest.approx(1.0)


def test_ranking_stability_topk_equal_num_models_is_all_ones() -> None:
    model_metrics = {
        "A": _metrics(acc=0.9, adv_acc=0.3, mce=0.4, ece=0.05),
        "B": _metrics(acc=0.7, adv_acc=0.6, mce=0.3, ece=0.10),
    }
    scores = ranking_stability_score(model_metrics, n_samples=100, top_k=2, seed=1)
    for value in scores.values():
        assert value == pytest.approx(1.0)


def test_ranking_stability_is_reproducible_with_seed() -> None:
    model_metrics = {
        "A": _metrics(acc=0.9, adv_acc=0.3, mce=0.4, ece=0.05),
        "B": _metrics(acc=0.7, adv_acc=0.6, mce=0.3, ece=0.10),
        "C": _metrics(acc=0.8, adv_acc=0.5, mce=0.5, ece=0.07),
    }
    first = ranking_stability_score(model_metrics, n_samples=300, seed=123)
    second = ranking_stability_score(model_metrics, n_samples=300, seed=123)
    assert first == second


def test_ranking_stability_rejects_bad_topk() -> None:
    model_metrics = {
        "A": _metrics(acc=0.9, adv_acc=0.3, mce=0.4, ece=0.05),
        "B": _metrics(acc=0.7, adv_acc=0.6, mce=0.3, ece=0.10),
    }
    with pytest.raises(ValueError, match="top_k"):
        ranking_stability_score(model_metrics, n_samples=10, top_k=5)


def test_ranking_stability_dirichlet_samples_lie_on_simplex() -> None:
    # Indirect check: with the dominant fixture above, top-1 fractions must sum
    # to one and every individual value must be a probability.
    model_metrics = {
        "A": _metrics(acc=0.95, adv_acc=0.80, mce=0.20, ece=0.02),
        "B": _metrics(acc=0.85, adv_acc=0.60, mce=0.40, ece=0.05),
    }
    scores = ranking_stability_score(model_metrics, n_samples=400, top_k=1, seed=0)
    assert sum(scores.values()) == pytest.approx(1.0)
    for value in scores.values():
        assert 0.0 <= value <= 1.0


def test_uropi_rejects_non_finite_metric() -> None:
    metrics = _metrics(acc=float("nan"), adv_acc=0.5, mce=0.6, ece=0.05)
    with pytest.raises(ValueError, match="finite"):
        uropi(metrics, [0.25, 0.25, 0.25, 0.25])
