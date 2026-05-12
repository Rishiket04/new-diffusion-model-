"""
dataset.py — Lightweight dataset wrapper.

Provides ``get_dataloader()`` which returns a ready-to-use PyTorch
DataLoader for MNIST or CIFAR-10, with images normalised to [-1, 1].

For text-conditioned training, CIFAR-10 class labels are mapped to
natural language captions (e.g. ``"a photo of a cat"``).
"""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

from diffusion.config import DataConfig


# ── CIFAR-10 label → caption mapping ────────────────────────────────────

CIFAR10_CAPTIONS = {
    0: "a photo of an airplane",
    1: "a photo of an automobile",
    2: "a photo of a bird",
    3: "a photo of a cat",
    4: "a photo of a deer",
    5: "a photo of a dog",
    6: "a photo of a frog",
    7: "a photo of a horse",
    8: "a photo of a ship",
    9: "a photo of a truck",
}

MNIST_CAPTIONS = {
    i: f"a handwritten digit {i}" for i in range(10)
}


class CaptionedDataset(Dataset):
    """
    Wraps a torchvision dataset to return ``(image, caption_string)``
    instead of ``(image, label_int)``.
    """

    def __init__(self, base_dataset: Dataset, captions: dict[int, str]) -> None:
        self.base_dataset = base_dataset
        self.captions = captions

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, idx: int):
        image, label = self.base_dataset[idx]
        caption = self.captions.get(label, "")
        return image, caption


def get_dataloader(config: DataConfig) -> DataLoader:
    """
    Build a training DataLoader for the dataset specified in config.

    Parameters
    ----------
    config : DataConfig

    Returns
    -------
    DataLoader
        Shuffled dataloader yielding ``(images, captions)`` where images
        are in ``[-1, 1]`` and captions are list of strings.
    """
    # Determine number of channels for proper normalisation.
    n_channels = 3 if config.dataset.lower() in ("cifar10",) else 1

    transform = transforms.Compose([
        transforms.Resize(config.image_size),
        transforms.ToTensor(),                              # [0, 1]
        transforms.Normalize([0.5] * n_channels,
                             [0.5] * n_channels),           # [-1, 1]
    ])

    dataset_cls = _get_dataset_class(config.dataset)
    base_dataset = dataset_cls(
        root="./data",
        train=True,
        download=True,
        transform=transform,
    )

    # Wrap with captions for text conditioning.
    caption_map = _get_caption_map(config.dataset)
    dataset = CaptionedDataset(base_dataset, caption_map)

    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )


def _get_dataset_class(name: str):
    """Map a dataset name string to a torchvision dataset class."""
    registry = {
        "mnist": datasets.MNIST,
        "cifar10": datasets.CIFAR10,
    }
    name_lower = name.lower()
    if name_lower not in registry:
        raise ValueError(
            f"Unknown dataset {name!r}. Choose from: {list(registry.keys())}"
        )
    return registry[name_lower]


def _get_caption_map(name: str) -> dict[int, str]:
    """Return the label → caption mapping for a given dataset."""
    maps = {
        "mnist": MNIST_CAPTIONS,
        "cifar10": CIFAR10_CAPTIONS,
    }
    return maps.get(name.lower(), {})
