import torch
import torch.nn as nn
import torch.nn.functional as F

BIFPN_CHANNELS = 128


# ---------------------------------------------------------------------------
# PART F — Re-implement the building blocks (no step-by-step hints)
# ---------------------------------------------------------------------------

class SEBlock(nn.Module):
    """
    STUDENT TODO (Part F-a): Re-implement SEBlock without looking at your
    previous version in se_exercise.py.

    Recap:
        Squeeze   : AdaptiveAvgPool2d(1) -> [B, C, 1, 1] -> flatten -> [B, C]
        Excitation: Linear(C, mid) -> ReLU -> Linear(mid, C) -> Sigmoid -> [B, C]
        Scale     : reshape to [B, C, 1, 1] and multiply the input.

    Args:
        channels  : number of input (and output) channels.
        reduction : bottleneck factor; mid = max(channels // reduction, 4).
    """

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        raise NotImplementedError(
            "Implement SEBlock in models/se_fpn_exercise.py "
            "and remove this exception."
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError(
            "Implement SEBlock.forward() in models/se_fpn_exercise.py "
            "and remove this exception."
        )


class BiFPNFusion(nn.Module):
    """
    STUDENT TODO (Part F-b): Re-implement BiFPNFusion without looking at
    your previous version in fpn_exercise.py.

    Recap:
        w   = ReLU(raw_weights)            # keep weights non-negative
        out = (w[0]*a + w[1]*b) / (sum(w) + eps)

    Args:
        eps : numerical stability constant.
    """

    def __init__(self, eps: float = 1e-4):
        super().__init__()
        raise NotImplementedError(
            "Implement BiFPNFusion in models/se_fpn_exercise.py "
            "and remove this exception."
        )

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError(
            "Implement BiFPNFusion.forward() in models/se_fpn_exercise.py "
            "and remove this exception."
        )


# ---------------------------------------------------------------------------
# Helper — SE-augmented conv block
# ---------------------------------------------------------------------------

def _se_conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    """Conv -> BatchNorm -> ReLU -> MaxPool -> SEBlock."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(kernel_size=2, stride=2),
        SEBlock(out_channels),
    )


# ---------------------------------------------------------------------------
# PART G — Combined SE + BiFPN Classifier
# ---------------------------------------------------------------------------

class SEBiFPNClassifier(nn.Module):
    """
    STUDENT TODO (Part G): combine SE channel attention with a BiFPN neck.

    This model stacks the two techniques you implemented separately:
    - SENet: adds SE blocks after each backbone stage to recalibrate channels.
    - BiFPNClassifier: runs a top-down pass then a bottom-up pass with
      learned weighted fusion at every merge node.

    Putting them together means the features entering the BiFPN neck are
    already channel-refined by SE attention, so the bidirectional pyramid
    aggregates features that are both spatially multi-scale *and*
    channel-selective.

    Architecture overview
    ---------------------
    Backbone (SE-augmented)
        stage1: Conv(3->32)   + BN + ReLU + MaxPool + SE(32)   -> c2 [B, 32,  48, 48]
        stage2: Conv(32->64)  + BN + ReLU + MaxPool + SE(64)   -> c3 [B, 64,  24, 24]
        stage3: Conv(64->128) + BN + ReLU + MaxPool + SE(128)  -> c4 [B, 128, 12, 12]
        stage4: Conv(128->256)+ BN + ReLU + MaxPool + SE(256)  -> c5 [B, 256,  6,  6]

    BiFPN neck (same two-pass structure as BiFPNClassifier)
        Lateral projections: lat2–lat5 (project to BIFPN_CHANNELS=128)
        Top-down:  td5=lat5; td4=fuse(lat4,↑td5); td3=fuse(lat3,↑td4); td2=fuse(lat2,↑td3)
        Bottom-up: p2=td2;  p3=fuse(td3,↓p2);  p4=fuse(td4,↓p3);  p5=fuse(td5,↓p4)
        Output 3x3 smoothing convs on P2–P5.

    Classification head
        Pool each Pᵢ -> [B, 128], concatenate -> [B, 512] -> Linear(512, 10)
    """

    def __init__(self, num_classes: int = 10):
        super().__init__()

        # -------------------------------------------------------------------
        # TODO G1: SE-augmented backbone using _se_conv_block.
        #   self.stage1 = _se_conv_block(3,   32)
        #   self.stage2 = _se_conv_block(32,  64)
        #   self.stage3 = _se_conv_block(64,  128)
        #   self.stage4 = _se_conv_block(128, 256)

        # -------------------------------------------------------------------
        # TODO G2: Lateral 1x1 projections (same as BiFPNClassifier).
        #   self.lat2 = nn.Conv2d(32,  BIFPN_CHANNELS, kernel_size=1)
        #   self.lat3 = nn.Conv2d(64,  BIFPN_CHANNELS, kernel_size=1)
        #   self.lat4 = nn.Conv2d(128, BIFPN_CHANNELS, kernel_size=1)
        #   self.lat5 = nn.Conv2d(256, BIFPN_CHANNELS, kernel_size=1)

        # -------------------------------------------------------------------
        # TODO G3: BiFPN fusion nodes and downsampling layer.
        #   self.td_fuse4 = BiFPNFusion()
        #   self.td_fuse3 = BiFPNFusion()
        #   self.td_fuse2 = BiFPNFusion()
        #   self.bu_fuse3 = BiFPNFusion()
        #   self.bu_fuse4 = BiFPNFusion()
        #   self.bu_fuse5 = BiFPNFusion()
        #   self.downsample = nn.MaxPool2d(kernel_size=2, stride=2)

        # -------------------------------------------------------------------
        # TODO G4: Output 3x3 smoothing convs and classification head.
        #   self.out2 = nn.Conv2d(BIFPN_CHANNELS, BIFPN_CHANNELS, kernel_size=3, padding=1)
        #   self.out3 = ...
        #   self.out4 = ...
        #   self.out5 = ...
        #   self.pool       = nn.AdaptiveAvgPool2d(1)
        #   self.classifier = nn.Linear(4 * BIFPN_CHANNELS, num_classes)

        raise NotImplementedError(
            "Implement SEBiFPNClassifier.__init__() in models/se_fpn_exercise.py "
            "and remove this exception."
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # -------------------------------------------------------------------
        # TODO G5: Run the SE-augmented backbone; project through lateral convs.
        #
        #   c2 = self.stage1(x)
        #   c3 = self.stage2(c2)
        #   c4 = self.stage3(c3)
        #   c5 = self.stage4(c4)
        #
        #   lat2, lat3, lat4, lat5 = self.lat2(c2), self.lat3(c3), self.lat4(c4), self.lat5(c5)

        # -------------------------------------------------------------------
        # TODO G6: BiFPN top-down pass.
        #
        #   td5 = lat5
        #   td4 = self.td_fuse4(lat4, F.interpolate(td5, size=lat4.shape[-2:], mode="nearest"))
        #   td3 = self.td_fuse3(lat3, F.interpolate(td4, size=lat3.shape[-2:], mode="nearest"))
        #   td2 = self.td_fuse2(lat2, F.interpolate(td3, size=lat2.shape[-2:], mode="nearest"))

        # -------------------------------------------------------------------
        # TODO G7: BiFPN bottom-up pass.
        #
        #   p2 = td2
        #   p3 = self.bu_fuse3(td3, self.downsample(p2))
        #   p4 = self.bu_fuse4(td4, self.downsample(p3))
        #   p5 = self.bu_fuse5(td5, self.downsample(p4))

        # -------------------------------------------------------------------
        # TODO G8: Output smoothing, pool, concatenate, classify.
        #
        #   p2, p3, p4, p5 = self.out2(p2), self.out3(p3), self.out4(p4), self.out5(p5)
        #   feat = torch.cat([
        #       self.pool(p2).flatten(1), self.pool(p3).flatten(1),
        #       self.pool(p4).flatten(1), self.pool(p5).flatten(1),
        #   ], dim=1)
        #   return self.classifier(feat)

        raise NotImplementedError(
            "Implement SEBiFPNClassifier.forward() in models/se_fpn_exercise.py "
            "and remove this exception."
        )
