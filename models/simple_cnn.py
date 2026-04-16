import torch
import torch.nn as nn


def _conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    """One convolutional stage: Conv -> BatchNorm -> ReLU -> MaxPool."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(kernel_size=2, stride=2),
    )


class SimpleCNN(nn.Module):
    """Baseline classifier: plain 4-stage CNN.

    This model is provided and should NOT be modified.
    It serves as the performance baseline that the SE and FPN models should beat.

    Architecture
    ------------
    Input:   [B, 3, 96, 96]
    Stage 1: 3  -> 32  channels  |  96 -> 48  spatial
    Stage 2: 32 -> 64  channels  |  48 -> 24  spatial
    Stage 3: 64 -> 128 channels  |  24 -> 12  spatial
    Stage 4: 128-> 256 channels  |  12 ->  6  spatial
    Head:    AdaptiveAvgPool(1) + Linear(256 -> num_classes)
    Output:  [B, num_classes]  (raw logits, no softmax)

    Each stage uses the same Conv->BN->ReLU->MaxPool pattern.
    No attention, no multi-scale feature reuse.
    """

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.stage1 = _conv_block(3,   32)
        self.stage2 = _conv_block(32,  64)
        self.stage3 = _conv_block(64,  128)
        self.stage4 = _conv_block(128, 256)
        self.pool       = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stage1(x)   # [B, 32,  48, 48]
        x = self.stage2(x)   # [B, 64,  24, 24]
        x = self.stage3(x)   # [B, 128, 12, 12]
        x = self.stage4(x)   # [B, 256,  6,  6]
        x = self.pool(x).flatten(1)  # [B, 256]
        return self.classifier(x)    # [B, num_classes]
