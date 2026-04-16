from dataclasses import dataclass
from pathlib import Path

import torch


@dataclass
class SessionConfig:
    # Dataset
    image_size: int = 96        # STL-10 native resolution
    num_classes: int = 10
    train_size: int = 1500      # subset of the 5000 labelled training images
    val_size: int = 400         # subset of the 8000 test images

    # Training
    batch_size: int = 32
    epochs: int = 5
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4

    # Infrastructure
    num_workers: int = 0
    seed: int = 42
    dataset_name: str = "STL10"
    data_root: Path = Path("data")
    output_dir: Path = Path("runs/session16")
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
