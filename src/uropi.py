"""UROPI: Unified Robustness and Out-of-Distribution Performance Index.

A parameterized composite robustness score that combines clean accuracy,
adversarial robustness, corruption tolerance, and calibration into a single
scalar under a user-specified deployment-priority vector.

UROPI(w) = w_acc * acc
        + w_adv * adv_acc
        + w_mce * (1 - mce)
        + w_ece * (1 - ece)

where w is a non-negative 4-vector that sums to one (a point on the 3-simplex
over 4 dimensions).
"""

from __future__ import annotations

from typing import Dict, Mapping, Sequence

import numpy as np


METRIC_KEYS = ("acc", "adv_acc", "mce", "ece")
WEIGHT_SUM_TOLERANCE = 1e-6


def _validate_metrics(metrics: Mapping[str, float]) -> None:
    missing = [key for key in METRIC_KEYS if key not in metrics]
    if missing:
        raise ValueError(f"metrics is missing required keys: {missing}. Expected {list(METRIC_KEYS)}.")
    for key in METRIC_KEYS:
        value = metrics[key]
        if not np.isfinite(value):
            raise ValueError(f"metrics[{key!r}] must be finite, got {value}.")


def _validate_weights(weights: Sequence[float]) -> np.ndarray:
    array = np.asarray(weights, dtype=np.float64)
    if array.shape != (4,):
        raise ValueError(f"weights must have length 4, got shape {array.shape}.")
    if np.any(array < 0):
        raise ValueError(f"weights must be non-negative, got {array.tolist()}.")
    total = float(array.sum())
    if abs(total - 1.0) > WEIGHT_SUM_TOLERANCE:
        raise ValueError(f"weights must sum to 1, got sum={total}.")
    return array


def uropi(metrics: Mapping[str, float], weights: Sequence[float], clip: bool = False) -> float:
    """Compute the UROPI composite score.

    Args:
        metrics: Mapping with keys "acc", "adv_acc", "mce", "ece". Acc and
            adv_acc are higher-is-better in [0, 1]. mce is lower-is-better and
            can exceed 1 (worse-than-AlexNet on corruptions). ece is
            lower-is-better in [0, 1].
        weights: Length-4 non-negative sequence summing to 1, ordered as
            (acc, adv_acc, mce, ece).
        clip: If True, clip (1 - mce) and (1 - ece) to [0, 1] before combining.
            Default False so worse-than-baseline models receive an honest
            negative signal on the failing axis.

    Returns:
        UROPI score as a Python float. With clip=True the score lies in
        [0, 1]. With clip=False the score can be negative if mce > 1.
    """

    _validate_metrics(metrics)
    weight_array = _validate_weights(weights)

    components = np.array(
        [
            metrics["acc"],
            metrics["adv_acc"],
            1.0 - metrics["mce"],
            1.0 - metrics["ece"],
        ],
        dtype=np.float64,
    )
    if clip:
        components = np.clip(components, 0.0, 1.0)

    return float(np.dot(weight_array, components))


def _score_models_over_samples(
    model_metrics: Mapping[str, Mapping[str, float]],
    weight_samples: np.ndarray,
    clip: bool,
) -> tuple[list[str], np.ndarray]:
    """Score every model against every sampled weight vector.

    Returns the model name order and a [num_models, num_samples] score matrix.
    """

    model_names = list(model_metrics.keys())
    component_rows = []
    for name in model_names:
        metrics = model_metrics[name]
        _validate_metrics(metrics)
        component_rows.append(
            [
                metrics["acc"],
                metrics["adv_acc"],
                1.0 - metrics["mce"],
                1.0 - metrics["ece"],
            ]
        )
    components = np.asarray(component_rows, dtype=np.float64)
    if clip:
        components = np.clip(components, 0.0, 1.0)

    scores = components @ weight_samples.T
    return model_names, scores


def ranking_stability_score(
    model_metrics: Mapping[str, Mapping[str, float]],
    n_samples: int = 1000,
    top_k: int = 3,
    seed: int | None = None,
    clip: bool = False,
    alpha: Sequence[float] | None = None,
) -> Dict[str, float]:
    """Fraction of sampled priority vectors over which each model stays in top-k.

    Priority vectors are sampled from Dirichlet(alpha). With the default
    alpha=(1,1,1,1), sampling is uniform over the 4-simplex. Passing a
    different alpha lets you test sensitivity to non-uniform priors (e.g.
    alpha=(3, 0.2, 3, 3) simulates deployments that rarely prioritize the
    adversarial axis).

    Args:
        model_metrics: Mapping of model name to a metrics dict with the four
            UROPI keys. All models are evaluated against the same priority
            vectors so scores are comparable.
        n_samples: Number of priority vectors to sample. Defaults to 1000.
        top_k: Rank threshold. A model "stays in top-k" on a sample if its
            UROPI score is among the k highest. Defaults to 3 per Section 12
            of the proposal. Use top_k=1 for the H2 hypothesis check.
        seed: Optional seed for the Dirichlet sampler.
        clip: Forwarded to UROPI score computation. See uropi() for details.
        alpha: Optional length-4 Dirichlet concentration parameters. Defaults
            to (1, 1, 1, 1) -- uniform over the 4-simplex.

    Returns:
        Mapping from model name to top-k stability fraction in [0, 1].
    """

    if not model_metrics:
        raise ValueError("model_metrics must contain at least one model.")
    if n_samples <= 0:
        raise ValueError(f"n_samples must be positive, got {n_samples}.")
    num_models = len(model_metrics)
    if not 1 <= top_k <= num_models:
        raise ValueError(f"top_k must be in [1, {num_models}], got {top_k}.")

    alpha_array = np.ones(4) if alpha is None else np.asarray(alpha, dtype=np.float64)
    if alpha_array.shape != (4,):
        raise ValueError(f"alpha must have length 4, got shape {alpha_array.shape}.")

    rng = np.random.default_rng(seed)
    weight_samples = rng.dirichlet(alpha=alpha_array, size=n_samples)

    model_names, scores = _score_models_over_samples(model_metrics, weight_samples, clip)

    ranking = np.argsort(-scores, axis=0)
    ranks = np.empty_like(ranking)
    sample_indices = np.arange(scores.shape[1])
    for k in range(num_models):
        ranks[ranking[k], sample_indices] = k

    in_top_k = ranks < top_k
    fractions = in_top_k.mean(axis=1)

    return {name: float(fractions[i]) for i, name in enumerate(model_names)}