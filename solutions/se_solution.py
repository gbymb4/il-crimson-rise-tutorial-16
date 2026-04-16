import torch
import torch.nn as nn


class SEBlock(nn.Module):
    """Squeeze-and-Excitation block (Hu et al., 2018).

    Recalibrates channel-wise feature responses by explicitly modelling
    inter-channel dependencies via a global squeeze followed by a learned
    excitation gating.
    """

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.squeeze    = nn.AdaptiveAvgPool2d(1)
        mid             = max(channels // reduction, 4)
        self.excitation = nn.Sequential(
            nn.Linear(channels, mid),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, _, _ = x.shape
        s = self.squeeze(x).view(B, C)       # [B, C]
        e = self.excitation(s).view(B, C, 1, 1)  # [B, C, 1, 1]
        return x * e


def _se_stage(in_channels: int, out_channels: int, reduction: int = 16) -> nn.Sequential:
    """One SE-augmented stage: Conv -> BN -> ReLU -> MaxPool -> SEBlock."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(kernel_size=2, stride=2),
        SEBlock(out_channels, reduction=reduction),
    )


class SENet(nn.Module):
    """Baseline CNN augmented with Squeeze-and-Excitation blocks.

    Architecture
    ------------
    Input:   [B, 3, 96, 96]
    Stage 1: Conv(3->32)   + BN + ReLU + MaxPool + SE(32)   -> [B, 32,  48, 48]
    Stage 2: Conv(32->64)  + BN + ReLU + MaxPool + SE(64)   -> [B, 64,  24, 24]
    Stage 3: Conv(64->128) + BN + ReLU + MaxPool + SE(128)  -> [B, 128, 12, 12]
    Stage 4: Conv(128->256)+ BN + ReLU + MaxPool + SE(256)  -> [B, 256,  6,  6]
    Head:    AdaptiveAvgPool(1) + Linear(256 -> num_classes)
    Output:  [B, num_classes]  (raw logits)
    """

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.stage1 = _se_stage(3,   32)
        self.stage2 = _se_stage(32,  64)
        self.stage3 = _se_stage(64,  128)
        self.stage4 = _se_stage(128, 256)
        self.pool       = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stage1(x)            # [B, 32,  48, 48]
        x = self.stage2(x)            # [B, 64,  24, 24]
        x = self.stage3(x)            # [B, 128, 12, 12]
        x = self.stage4(x)            # [B, 256,  6,  6]
        x = self.pool(x).flatten(1)   # [B, 256]
        return self.classifier(x)     # [B, num_classes]
