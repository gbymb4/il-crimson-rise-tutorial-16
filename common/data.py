from typing import Tuple

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from common.config import SessionConfig


# STL-10 per-channel statistics (computed over the full training split)
STL10_MEAN = (0.4467, 0.4398, 0.4066)
STL10_STD  = (0.2603, 0.2566, 0.2713)

# Human-readable class names (index matches dataset label)
STL10_CLASSES = [
    "airplane", "bird", "car", "deer", "dog",
    "horse", "monkey", "ship", "truck", "frog",
]


def create_dataloaders(config: SessionConfig) -> Tuple[DataLoader, DataLoader]:
    """Create STL-10 train and validation DataLoaders.

    Training split applies random horizontal flip for light augmentation.
    Validation split uses only deterministic transforms.

    Both splits are subsetted to config.train_size / config.val_size to keep
    wall-clock training time reasonable for a 1-hour session.
    """
    if config.dataset_name.upper() != "STL10":
        raise ValueError(f"Unsupported dataset_name: {config.dataset_name!r}")

    train_transform = transforms.Compose([
        transforms.Resize((config.image_size, config.image_size), antialias=True),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(STL10_MEAN, STL10_STD),
    ])
    val_transform = transforms.Compose([
        transforms.Resize((config.image_size, config.image_size), antialias=True),
        transforms.ToTensor(),
        transforms.Normalize(STL10_MEAN, STL10_STD),
    ])

    train_base = datasets.STL10(
        root=str(config.data_root),
        split="train",
        transform=train_transform,
        download=True,
    )
    val_base = datasets.STL10(
        root=str(config.data_root),
        split="test",
        transform=val_transform,
        download=True,
    )

    train_count = min(config.train_size, len(train_base))
    val_count   = min(config.val_size,   len(val_base))

    train_subset = Subset(train_base, list(range(train_count)))
    val_subset   = Subset(val_base,   list(range(val_count)))

    generator = torch.Generator().manual_seed(config.seed)
    train_loader = DataLoader(
        train_subset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        generator=generator,
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
    )
    return train_loader, val_loader
