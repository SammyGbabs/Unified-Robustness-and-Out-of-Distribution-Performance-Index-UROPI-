"""AutoAttack wrapper for quick adversarial accuracy checks."""

from __future__ import annotations

from typing import Iterable, List, Optional, Sequence

import torch


def _get_device(model: torch.nn.Module) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def run_autoattack_stub(
    model: torch.nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    eps: float = 8.0 / 255.0,
    attacks_to_run: Optional[Sequence[str]] = None,
) -> float:
    """Run AutoAttack on exactly 100 images and report adversarial accuracy.

    This is a lightweight wrapper intended for smoke testing that the attack
    pipeline runs end-to-end. It is not a full benchmark.

    Args:
        model: PyTorch model to attack.
        images: Input tensor of shape [N, C, H, W].
        labels: Ground truth labels of shape [N].
        eps: Perturbation budget for Linf attacks.
        attacks_to_run: Optional list of attacks to run. Defaults to ["apgd-ce"].

    Returns:
        Adversarial accuracy as a Python float in [0, 1].

    Example:
        >>> import torch
        >>> model = torch.nn.Linear(4, 2)
        >>> images = torch.rand(120, 1, 2, 2)
        >>> labels = torch.randint(0, 2, (120,))
        >>> run_autoattack_stub(model, images, labels)
        0.0
    """

    if images.ndim != 4:
        raise ValueError(f"images must be 4D [N, C, H, W], got {tuple(images.shape)}.")
    if labels.ndim != 1:
        raise ValueError(f"labels must be 1D [N], got {tuple(labels.shape)}.")
    if images.shape[0] != labels.shape[0]:
        raise ValueError(
            "images and labels must have the same number of samples: "
            f"{images.shape[0]} vs {labels.shape[0]}."
        )
    if images.shape[0] < 100:
        raise ValueError("images must contain at least 100 samples for the stub evaluation.")

    from autoattack import AutoAttack

    model.eval()
    device = _get_device(model)

    sample_count = 100
    images = images[:sample_count].to(device)
    labels = labels[:sample_count].to(device)

    attacks = list(attacks_to_run) if attacks_to_run is not None else ["apgd-ce"]
    adversary = AutoAttack(
        model,
        norm="Linf",
        eps=eps,
        version="custom",
        attacks_to_run=attacks,
        device=device,
    )

    adversarial_images = adversary.run_standard_evaluation(images, labels, bs=sample_count)

    with torch.inference_mode():
        logits = model(adversarial_images)
        predictions = logits.argmax(dim=1)
        accuracy = predictions.eq(labels).to(torch.float32).mean().item()

    return float(accuracy)
