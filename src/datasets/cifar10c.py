"""CIFAR-10-C dataset utilities."""

from __future__ import annotations

import os
from typing import Callable, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets.utils import download_and_extract_archive

CIFAR10C_URL = "https://zenodo.org/record/2535967/files/CIFAR-10-C.tar?download=1"
CIFAR10C_ARCHIVE_NAME = "CIFAR-10-C.tar"
CIFAR10C_DIRNAME = "CIFAR-10-C"

SUPPORTED_CORRUPTIONS: Tuple[str, ...] = (
    "gaussian_noise",
    "shot_noise",
    "impulse_noise",
    "defocus_blur",
    "glass_blur",
    "motion_blur",
    "zoom_blur",
    "snow",
    "frost",
    "fog",
    "brightness",
    "contrast",
    "elastic_transform",
    "pixelate",
    "jpeg_compression",
)

SEVERITY_MIN = 1
SEVERITY_MAX = 5


class CIFAR10CDataset(Dataset):
    """PyTorch Dataset for CIFAR-10-C severity slices.

    Each corruption file contains five severity levels concatenated. This
    dataset exposes a single severity level (1-5).
    """

    def __init__(
        self,
        root: str,
        corruption_type: str,
        severity: int,
        transform: Optional[Callable] = None,
    ) -> None:
        self.root = os.path.expanduser(root)
        self.corruption_type = corruption_type
        self.severity = severity
        self.transform = transform

        self._validate_inputs()
        self._data_dir = os.path.join(self.root, CIFAR10C_DIRNAME)
        self._ensure_data_available()
        self._load_data()

    def __len__(self) -> int:
        return self._per_severity

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        if index < 0 or index >= self._per_severity:
            raise IndexError(f"Index {index} is out of range for dataset length {self._per_severity}.")

        real_index = self._start + index
        image = self._images[real_index]
        label = int(self._labels[real_index])

        if self.transform is not None:
            image = self.transform(Image.fromarray(image))
        else:
            image = torch.from_numpy(image).permute(2, 0, 1).contiguous()

        return image, label

    def _validate_inputs(self) -> None:
        if self.corruption_type not in SUPPORTED_CORRUPTIONS:
            supported = ", ".join(SUPPORTED_CORRUPTIONS)
            raise ValueError(
                f"Unsupported corruption_type '{self.corruption_type}'. Supported types: {supported}."
            )
        if not isinstance(self.severity, int) or not (SEVERITY_MIN <= self.severity <= SEVERITY_MAX):
            raise ValueError("severity must be an integer in [1, 5].")

    def _ensure_data_available(self) -> None:
        corruption_path = os.path.join(self._data_dir, f"{self.corruption_type}.npy")
        labels_path = os.path.join(self._data_dir, "labels.npy")
        if os.path.exists(corruption_path) and os.path.exists(labels_path):
            return

        os.makedirs(self.root, exist_ok=True)
        download_and_extract_archive(
            url=CIFAR10C_URL,
            download_root=self.root,
            filename=CIFAR10C_ARCHIVE_NAME,
        )

    def _load_data(self) -> None:
        corruption_path = os.path.join(self._data_dir, f"{self.corruption_type}.npy")
        labels_path = os.path.join(self._data_dir, "labels.npy")

        if not os.path.exists(corruption_path):
            raise FileNotFoundError(
                f"Missing corruption file: {corruption_path}. Ensure CIFAR-10-C is downloaded."
            )
        if not os.path.exists(labels_path):
            raise FileNotFoundError(
                f"Missing labels file: {labels_path}. Ensure CIFAR-10-C is downloaded."
            )

        images = np.load(corruption_path, mmap_mode="r")
        labels = np.load(labels_path, mmap_mode="r")

        if images.shape[0] != labels.shape[0]:
            raise ValueError(
                "Corruption images and labels have different lengths: "
                f"{images.shape[0]} vs {labels.shape[0]}."
            )
        if images.shape[0] % SEVERITY_MAX != 0:
            raise ValueError(
                "Corruption file does not split evenly into 5 severities. "
                f"Found {images.shape[0]} total samples."
            )

        self._images = images
        self._labels = labels
        self._per_severity = images.shape[0] // SEVERITY_MAX
        self._start = (self.severity - 1) * self._per_severity
        self._end = self._start + self._per_severity


def create_cifar10c_dataloader(
    root: str,
    corruption_type: str,
    severity: int,
    transform: Optional[Callable] = None,
    batch_size: int = 128,
    shuffle: bool = False,
    num_workers: int = 2,
    pin_memory: bool = False,
    persistent_workers: bool = False,
) -> DataLoader:
    """Create a DataLoader for a specific CIFAR-10-C corruption severity."""

    dataset = CIFAR10CDataset(
        root=root,
        corruption_type=corruption_type,
        severity=severity,
        transform=transform,
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers and num_workers > 0,
    )
