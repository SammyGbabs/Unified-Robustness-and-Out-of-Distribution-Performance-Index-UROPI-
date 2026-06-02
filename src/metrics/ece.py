"""Expected Calibration Error (ECE) metrics."""

from __future__ import annotations

from typing import Tuple

import torch


def _validate_ece_inputs(logits: torch.Tensor, labels: torch.Tensor, n_bins: int) -> Tuple[int, int]:
    if logits.ndim != 2:
        raise ValueError(f"logits must be 2D [N, C], got shape {tuple(logits.shape)}.")
    if labels.ndim != 1:
        raise ValueError(f"labels must be 1D [N], got shape {tuple(labels.shape)}.")
    if logits.shape[0] != labels.shape[0]:
        raise ValueError(
            "logits and labels must have the same number of samples: "
            f"{logits.shape[0]} vs {labels.shape[0]}."
        )
    if not isinstance(n_bins, int) or n_bins <= 1:
        raise ValueError("n_bins must be an integer greater than 1.")

    return logits.shape[0], logits.shape[1]


def compute_ece(logits: torch.Tensor, labels: torch.Tensor, n_bins: int = 15) -> float:
    """Compute Expected Calibration Error (ECE) with confidence binning.

    ECE partitions predictions by confidence into equally spaced bins and
    aggregates the gap between average confidence and accuracy within each bin.

    Args:
        logits: Model outputs with shape [N, C].
        labels: Ground truth labels with shape [N].
        n_bins: Number of confidence bins. Defaults to 15.

    Returns:
        Expected calibration error as a Python float.

    Example:
        >>> import torch
        >>> logits = torch.tensor([[10.0, -1.0], [-1.0, 10.0]])
        >>> labels = torch.tensor([0, 1])
        >>> compute_ece(logits, labels)
        0.0
    """

    num_samples, _ = _validate_ece_inputs(logits, labels, n_bins)
    if num_samples == 0:
        return 0.0

    probabilities = torch.softmax(logits, dim=1)
    confidences, predictions = torch.max(probabilities, dim=1)
    accuracies = predictions.eq(labels).to(torch.float32)

    bin_edges = torch.linspace(0.0, 1.0, n_bins + 1, device=confidences.device)
    bin_indices = torch.bucketize(confidences, bin_edges, right=True) - 1
    bin_indices = torch.clamp(bin_indices, 0, n_bins - 1)

    ece = torch.zeros(1, device=confidences.device, dtype=torch.float64)

    for bin_id in range(n_bins):
        mask = bin_indices == bin_id
        count = int(mask.sum().item())
        if count == 0:
            continue

        bin_confidence = confidences[mask].mean().to(torch.float64)
        bin_accuracy = accuracies[mask].mean().to(torch.float64)
        ece += (count / num_samples) * torch.abs(bin_accuracy - bin_confidence)

    return float(ece.item())
