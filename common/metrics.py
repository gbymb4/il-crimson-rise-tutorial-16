import torch


def batch_accuracy(probs: torch.Tensor, labels: torch.Tensor) -> float:
    """Top-1 accuracy for a single batch.

    Args:
        probs:  Class probability tensor of shape [B, num_classes].
                Must already be passed through softmax (values in [0, 1]).
        labels: Ground-truth integer class indices of shape [B].

    Returns:
        Fraction of correct predictions in [0.0, 1.0].
    """
    preds = probs.argmax(dim=1)
    return (preds == labels).float().mean().item()
