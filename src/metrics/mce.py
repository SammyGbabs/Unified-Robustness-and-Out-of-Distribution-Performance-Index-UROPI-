"""Mean Corruption Error (mCE) metrics."""

from __future__ import annotations

from typing import Dict, List, Sequence


def _validate_mce_inputs(
    corruption_errors: Dict[str, Sequence[float]],
    alexnet_baseline_errors: Dict[str, Sequence[float]],
) -> None:
    if not corruption_errors:
        raise ValueError("corruption_errors must not be empty.")
    if corruption_errors.keys() != alexnet_baseline_errors.keys():
        raise ValueError("corruption_errors and alexnet_baseline_errors must have the same keys.")

    for corruption_type, errors in corruption_errors.items():
        baseline = alexnet_baseline_errors[corruption_type]
        if not errors:
            raise ValueError(f"corruption_errors for {corruption_type} must not be empty.")
        if not baseline:
            raise ValueError(f"alexnet_baseline_errors for {corruption_type} must not be empty.")
        if len(errors) != len(baseline):
            raise ValueError(
                "Each corruption type must have the same number of severities in both inputs. "
                f"{corruption_type} has {len(errors)} vs {len(baseline)}."
            )


def compute_mce(
    corruption_errors: Dict[str, List[float]],
    alexnet_baseline_errors: Dict[str, List[float]],
) -> float:
    """Compute Mean Corruption Error (mCE) following Hendrycks & Dietterich.

    For each corruption type, compute the average error across severities and
    normalize by the AlexNet baseline average error for that corruption. The
    final mCE is the mean of these normalized errors across corruption types.

    Args:
        corruption_errors: Mapping from corruption type to list of error rates
            (e.g., [0.30, 0.32, 0.40, 0.45, 0.50]).
        alexnet_baseline_errors: Mapping from corruption type to baseline error
            rates for the same severities.

    Returns:
        Mean corruption error as a Python float.

    Example:
        >>> errors = {"noise": [0.2, 0.3]}
        >>> baseline = {"noise": [0.4, 0.5]}
        >>> compute_mce(errors, baseline)
        0.625
    """

    _validate_mce_inputs(corruption_errors, alexnet_baseline_errors)

    normalized_errors = []
    for corruption_type, errors in corruption_errors.items():
        baseline = alexnet_baseline_errors[corruption_type]

        mean_error = sum(errors) / len(errors)
        mean_baseline = sum(baseline) / len(baseline)

        if mean_baseline == 0:
            raise ValueError(f"AlexNet baseline error for {corruption_type} must be non-zero.")

        normalized_errors.append(mean_error / mean_baseline)

    return sum(normalized_errors) / len(normalized_errors)
