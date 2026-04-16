import torch
import torch.nn as nn
import torch.nn.functional as F

BIFPN_CHANNELS = 128


class SEBlock(nn.Module):
    """Squeeze-and-Excitation block (Hu et al., 2018)."""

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
        s = self.squeeze(x).view(B, C)
        e = self.excitation(s).view(B, C, 1, 1)
        return x * e


class BiFPNFusion(nn.Module):
    """Weighted feature fusion node (Tan et al., 2020)."""

    def __init__(self, eps: float = 1e-4):
        super().__init__()
        self.w   = nn.Parameter(torch.ones(2))
        self.eps = eps

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        w = F.relu(self.w)
        w = w / (w.sum() + self.eps)
        return w[0] * a + w[1] * b


def _se_conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    """Conv -> BatchNorm -> ReLU -> MaxPool -> SEBlock."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(kernel_size=2, stride=2),
        SEBlock(out_channels),
    )


class SEBiFPNClassifier(nn.Module):
    """SE-augmented backbone with a BiFPN multi-scale classification neck.

    Combines channel attention (SE blocks after every backbone stage) with
    bidirectional feature pyramid fusion (BiFPN neck) so the model is both
    channel-selective and scale-aware.

    Architecture
    ------------
    Backbone (SE stages)
        stage1–4: Conv + BN + ReLU + MaxPool + SE  ->  c2, c3, c4, c5

    BiFPN neck
        Lateral projections: lat2–lat5  (project to BIFPN_CHANNELS=128)
        Top-down:  td5=lat5; td4=fuse(lat4,↑td5); td3=fuse(lat3,↑td4); td2=fuse(lat2,↑td3)
        Bottom-up: p2=td2;  p3=fuse(td3,↓p2);  p4=fuse(td4,↓p3);  p5=fuse(td5,↓p4)
        3x3 output smoothing convs on P2–P5.

    Head
        Pool each Pᵢ -> [B, 128], concatenate -> [B, 512] -> Linear(512, num_classes)
    """

    def __init__(self, num_classes: int = 10):
        super().__init__()

        # SE-augmented backbone
        self.stage1 = _se_conv_block(3,   32)
        self.stage2 = _se_conv_block(32,  64)
        self.stage3 = _se_conv_block(64,  128)
        self.stage4 = _se_conv_block(128, 256)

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
        # SE-augmented backbone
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
