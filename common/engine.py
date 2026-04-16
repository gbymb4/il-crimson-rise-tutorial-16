from typing import Dict, List

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from common.metrics import batch_accuracy
from common.problem_api import LossFn, PostprocessFn


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    loss_fn: LossFn,
    postprocess_fn: PostprocessFn,
    optimizer: optim.Optimizer,
    device: str,
) -> Dict[str, float]:
    model.train()
    running_loss = 0.0
    running_acc  = 0.0
    count = 0

    for images, labels in dataloader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss   = loss_fn(logits, labels)
        loss.backward()
        optimizer.step()

        bs = images.size(0)
        running_loss += loss.item() * bs
        probs         = postprocess_fn(logits.detach())
        running_acc  += batch_accuracy(probs, labels) * bs
        count        += bs

    return {"loss": running_loss / count, "accuracy": running_acc / count}


@torch.no_grad()
def validate_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    loss_fn: LossFn,
    postprocess_fn: PostprocessFn,
    device: str,
) -> Dict[str, float]:
    model.eval()
    running_loss = 0.0
    running_acc  = 0.0
    count = 0

    for images, labels in dataloader:
        images = images.to(device)
        labels = labels.to(device)

        logits = model(images)
        loss   = loss_fn(logits, labels)

        bs = images.size(0)
        running_loss += loss.item() * bs
        probs         = postprocess_fn(logits)
        running_acc  += batch_accuracy(probs, labels) * bs
        count        += bs

    return {"loss": running_loss / count, "accuracy": running_acc / count}


def fit_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    loss_fn: LossFn,
    postprocess_fn: PostprocessFn,
    device: str,
) -> Dict[str, List[float]]:
    optimizer = optim.Adam(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    history: Dict[str, List[float]] = {
        "train_loss":     [],
        "val_loss":       [],
        "train_accuracy": [],
        "val_accuracy":   [],
    }
    best_val_acc = -1.0
    best_state   = None

    for epoch in range(1, epochs + 1):
        train_metrics = train_one_epoch(
            model, train_loader,
            loss_fn=loss_fn,
            postprocess_fn=postprocess_fn,
            optimizer=optimizer,
            device=device,
        )
        val_metrics = validate_one_epoch(
            model, val_loader,
            loss_fn=loss_fn,
            postprocess_fn=postprocess_fn,
            device=device,
        )

        history["train_loss"].append(train_metrics["loss"])
        history["val_loss"].append(val_metrics["loss"])
        history["train_accuracy"].append(train_metrics["accuracy"])
        history["val_accuracy"].append(val_metrics["accuracy"])

        if val_metrics["accuracy"] > best_val_acc:
            best_val_acc = val_metrics["accuracy"]
            best_state   = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }

        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"train_loss={train_metrics['loss']:.4f}  "
            f"val_loss={val_metrics['loss']:.4f} | "
            f"train_acc={train_metrics['accuracy']:.3f}  "
            f"val_acc={val_metrics['accuracy']:.3f}"
        )

    if best_state is not None:
        model.load_state_dict(best_state)

    return history
