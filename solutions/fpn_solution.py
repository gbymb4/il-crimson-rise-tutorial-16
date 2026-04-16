import torch
import torch.nn as nn
import torch.nn.functional as F

BIFPN_CHANNELS = 128


def _conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    """Conv -> BatchNorm -> ReLU -> MaxPool."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(kernel_size=2, stride=2),
    )


class BiFPNFusion(nn.Module):
    """Weighted feature fusion node (Tan et al., 2020).

    Fuses two same-shape feature maps with learned non-negative weights
    normalised to sum to 1.
    """

    def __init__(self, eps: float = 1e-4):
        super().__init__()
        self.w   = nn.Parameter(torch.ones(2))
        self.eps = eps

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        w = F.relu(self.w)
        w = w / (w.sum() + self.eps)
        return w[0] * a + w[1] * b


class BiFPNClassifier(nn.Module):
    """Multi-scale classifier using a Bidirectional Feature Pyramid Network.

    Backbone stage outputs (96x96 input)
    -------------------------------------
        c2: [B, 32,  48, 48]
        c3: [B, 64,  24, 24]
        c4: [B, 128, 12, 12]
        c5: [B, 256,  6,  6]

    BiFPN two-pass pathway (all levels at BIFPN_CHANNELS=128)
    ----------------------------------------------------------
    Top-down:
        td5 = lat5(c5)
        td4 = fuse(lat4(c4), upsample(td5))
        td3 = fuse(lat3(c3), upsample(td4))
        td2 = fuse(lat2(c2), upsample(td3))

    Bottom-up:
        p2  = td2
        p3  = fuse(td3, downsample(p2))
        p4  = fuse(td4, downsample(p3))
        p5  = fuse(td5, downsample(p4))

    Classification head
    -------------------
        Pool each Pᵢ -> [B, 128], concatenate -> [B, 512] -> Linear -> logits
    """

    def __init__(self, num_classes: int = 10):
        super().__init__()

        # Backbone
        self.stage1 = _conv_block(3,   32)
        self.stage2 = _conv_block(32,  64)
        self.stage3 = _conv_block(64,  128)
        self.stage4 = _conv_block(128, 256)

        # Lateral 1x1 projections
        self.lat2 = nn.Conv2d(32,  BIFPN_CHANNELS, kernel_size=1)
        self.lat3 = nn.Conv2d(64,  BIFPN_CHANNELS, kernel_size=1)
        self.lat4 = nn.Conv2d(128, BIFPN_CHANNELS, kernel_size=1)
        self.lat5 = nn.Conv2d(256, BIFPN_CHANNELS, kernel_size=1)

        # Top-down fusion nodes
        self.td_fuse4 = BiFPNFusion()
        self.td_fuse3 = BiFPNFusion()
        self.td_fuse2 = BiFPNFusion()

        # Bottom-up fusion nodes + downsampler
        self.bu_fuse3   = BiFPNFusion()
        self.bu_fuse4   = BiFPNFusion()
        self.bu_fuse5   = BiFPNFusion()
        self.downsample = nn.MaxPool2d(kernel_size=2, stride=2)

        # Output 3x3 smoothing convs
        self.out2 = nn.Conv2d(BIFPN_CHANNELS, BIFPN_CHANNELS, kernel_size=3, padding=1)
        self.out3 = nn.Conv2d(BIFPN_CHANNELS, BIFPN_CHANNELS, kernel_size=3, padding=1)
        self.out4 = nn.Conv2d(BIFPN_CHANNELS, BIFPN_CHANNELS, kernel_size=3, padding=1)
        self.out5 = nn.Conv2d(BIFPN_CHANNELS, BIFPN_CHANNELS, kernel_size=3, padding=1)

        # Classification head
        self.pool       = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(4 * BIFPN_CHANNELS, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Backbone
        c2 = self.stage1(x)    # [B, 32,  48, 48]
        c3 = self.stage2(c2)   # [B, 64,  24, 24]
        c4 = self.stage3(c3)   # [B, 128, 12, 12]
        c5 = self.stage4(c4)   # [B, 256,  6,  6]

        # Lateral projections
        lat2 = self.lat2(c2)
        lat3 = self.lat3(c3)
        lat4 = self.lat4(c4)
        lat5 = self.lat5(c5)

        # Top-down pass
        td5 = lat5
        td4 = self.td_fuse4(lat4, F.interpolate(td5, size=lat4.shape[-2:], mode="nearest"))
        td3 = self.td_fuse3(lat3, F.interpolate(td4, size=lat3.shape[-2:], mode="nearest"))
        td2 = self.td_fuse2(lat2, F.interpolate(td3, size=lat2.shape[-2:], mode="nearest"))

        # Bottom-up pass
        p2 = td2
        p3 = self.bu_fuse3(td3, self.downsample(p2))
        p4 = self.bu_fuse4(td4, self.downsample(p3))
        p5 = self.bu_fuse5(td5, self.downsample(p4))

        # Output smoothing
        p2 = self.out2(p2)
        p3 = self.out3(p3)
        p4 = self.out4(p4)
        p5 = self.out5(p5)

        # Multi-scale aggregation
        feat = torch.cat([
            self.pool(p2).flatten(1),   # [B, 128]
            self.pool(p3).flatten(1),   # [B, 128]
            self.pool(p4).flatten(1),   # [B, 128]
            self.pool(p5).flatten(1),   # [B, 128]
        ], dim=1)                        # [B, 512]

        return self.classifier(feat)     # [B, num_classes]
