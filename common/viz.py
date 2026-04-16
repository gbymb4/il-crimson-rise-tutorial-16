from pathlib import Path
from typing import Callable, Dict, List

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

from common.data import STL10_CLASSES, STL10_MEAN, STL10_STD

# Denormalisation constants as tensors (shape [3,1,1] for broadcasting)
_MEAN = torch.tensor(STL10_MEAN).view(3, 1, 1)
_STD  = torch.tensor(STL10_STD).view(3, 1, 1)


def _denormalize(tensor: torch.Tensor) -> torch.Tensor:
    """Reverse STL-10 normalisation and clamp to [0, 1]."""
    return (tensor.detach().cpu() * _STD + _MEAN).clamp(0.0, 1.0)


def save_prediction_grid(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: str,
    save_path: Path,
    postprocess_fn: Callable[[torch.Tensor], torch.Tensor],
    num_images: int = 8,
) -> None:
    """Save a grid of images with true and predicted class labels.

    Correct predictions are titled in green; incorrect in red.
    """
    model.eval()
    images, labels = next(iter(dataloader))
    images = images[:num_images].to(device)
    labels = labels[:num_images]

    with torch.no_grad():
        logits = model(images)
        probs  = postprocess_fn(logits).cpu()

    preds       = probs.argmax(dim=1)
    confidences = probs.max(dim=1).values

    ncols = 4
    nrows = (num_images + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 3, nrows * 3.5))
    axes = axes.flatten()

    for i in range(num_images):
        img      = _denormalize(images[i].cpu()).permute(1, 2, 0).numpy()
        true_cls = STL10_CLASSES[labels[i].item()]
        pred_cls = STL10_CLASSES[preds[i].item()]
        conf     = confidences[i].item()
        correct  = labels[i].item() == preds[i].item()

        axes[i].imshow(img)
        axes[i].set_title(
            f"True:  {true_cls}\nPred:  {pred_cls} ({conf:.0%})",
            color="green" if correct else "red",
            fontsize=8,
        )
        axes[i].axis("off")

    # Hide any unused subplot cells
    for j in range(num_images, len(axes)):
        axes[j].axis("off")

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def save_history_plot(history: Dict[str, List[float]], save_path: Path) -> None:
    """Save a two-panel training curve plot (loss left, accuracy right)."""
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].plot(epochs, history["train_loss"], label="train")
    axes[0].plot(epochs, history["val_loss"],   label="val")
    axes[0].set_title("Cross-Entropy Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    axes[1].plot(epochs, history["train_accuracy"], label="train")
    axes[1].plot(epochs, history["val_accuracy"],   label="val")
    axes[1].set_title("Top-1 Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].legend()

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
