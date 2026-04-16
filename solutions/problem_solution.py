import torch
import torch.nn as nn
import torch.nn.functional as F

from common.problem_api import ProblemDefinition


def build_problem_definition() -> ProblemDefinition:
    """Reference classification objective.

    Loss:        CrossEntropyLoss with label smoothing 0.1.
    Postprocess: Softmax along the class axis.

    Label smoothing (introduced in Session 8) slightly softens the one-hot
    targets, preventing the model from becoming overconfident and improving
    generalisation on small datasets like our STL-10 subset.
    """
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    def loss_fn(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return criterion(logits, labels)

    def postprocess_fn(logits: torch.Tensor) -> torch.Tensor:
        return F.softmax(logits, dim=1)

    return ProblemDefinition(
        name="CrossEntropyLoss (label_smoothing=0.1) + Softmax",
        loss_fn=loss_fn,
        postprocess_fn=postprocess_fn,
    )
