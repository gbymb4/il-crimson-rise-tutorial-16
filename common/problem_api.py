from dataclasses import dataclass
from typing import Callable

import torch


LossFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
PostprocessFn = Callable[[torch.Tensor], torch.Tensor]


@dataclass
class ProblemDefinition:
    name: str
    loss_fn: LossFn
    postprocess_fn: PostprocessFn
