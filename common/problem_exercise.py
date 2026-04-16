import torch

from common.problem_api import ProblemDefinition


def build_problem_definition() -> ProblemDefinition:
    """
    STUDENT EXERCISE: define the classification objective.

    Why this matters:
    - The model architecture decides *how* features are extracted.
    - The problem definition decides *what counts as a good prediction*.
    - Choosing the right loss and output postprocessing is part of
      formulating the machine-learning problem, not just the model.

    -------------------------------------------------------------------------
    Background: inputs and outputs
    -------------------------------------------------------------------------
    Your model outputs raw *logits*: one number per class, shape [B, 10].
    Logits are unconstrained — they can be any real number.

    Two functions you need to implement:

    1.  loss_fn(logits, labels) -> scalar tensor
        - `logits`: model output, shape [B, 10]
        - `labels`: integer class indices, shape [B], values in {0, ..., 9}
        - Must return a *scalar* tensor (shape []) so that .backward() works.

    2.  postprocess_fn(logits) -> probabilities
        - Converts logits to a probability distribution over the 10 classes.
        - Output shape must remain [B, 10].
        - Each row must sum to 1 and all values must be in [0, 1].
        - This is used for accuracy calculation and the visualisation grid.

    -------------------------------------------------------------------------
    TODO 1: Implement loss_fn
    -------------------------------------------------------------------------
    The standard choice for multi-class classification is Cross-Entropy loss.

    PyTorch's `nn.CrossEntropyLoss()` accepts raw logits directly — you do
    NOT need to apply softmax yourself before passing to the loss.

    Example pattern:
        import torch.nn as nn
        criterion = nn.CrossEntropyLoss()
        loss = criterion(logits, labels)

    Optional extension (ties back to Session 8):
        Add label smoothing to reduce overconfidence:
        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    -------------------------------------------------------------------------
    TODO 2: Implement postprocess_fn
    -------------------------------------------------------------------------
    Convert logits to class probabilities using softmax along the class axis.

    Example pattern:
        import torch.nn.functional as F
        probs = F.softmax(logits, dim=1)

    Note: postprocess_fn is NOT called inside loss_fn. They serve different
    purposes — the loss uses logits directly, postprocessing is for
    evaluation and visualisation only.

    -------------------------------------------------------------------------
    TODO 3: Return a ProblemDefinition
    -------------------------------------------------------------------------
    Return ProblemDefinition(name=..., loss_fn=..., postprocess_fn=...).
    Give it a descriptive name so the summary log is easy to read.

    Sanity checks before running full training:
    - loss_fn(torch.randn(4, 10), torch.randint(0, 10, (4,))) should return
      a scalar tensor with a finite positive value.
    - postprocess_fn(torch.randn(4, 10)).sum(dim=1) should be all ~1.0.
    """
    raise NotImplementedError(
        "Implement build_problem_definition() in common/problem_exercise.py "
        "and remove this exception."
    )
