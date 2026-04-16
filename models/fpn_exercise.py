import torch
import torch.nn as nn
import torch.nn.functional as F

# Number of channels used at every level of the feature pyramid.
BIFPN_CHANNELS = 128


# ---------------------------------------------------------------------------
# Helper — reuse the same single-stage conv block as the baseline
# ---------------------------------------------------------------------------

def _conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    """Conv -> BatchNorm -> ReLU -> MaxPool (halves spatial size)."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(kernel_size=2, stride=2),
    )


# ---------------------------------------------------------------------------
# PART C — Weighted Fusion Node
# ---------------------------------------------------------------------------

class BiFPNFusion(nn.Module):
    """
    STUDENT TODO (Part C): implement a BiFPN weighted fusion node.

    Why not plain addition?
    -----------------------
    FPN merges feature maps from two levels with a simple sum:
        output = a + b
    This treats both inputs as equally important for every image and every
    spatial location.

    BiFPN (Tan et al., 2020) replaces the fixed sum with a *learned*
    weighted sum, where each input gets its own scalar gate:

        w    = ReLU(raw_weights)              # keep weights non-negative
        norm = w / (w.sum() + eps)            # normalise so weights ≈ 1
        output = norm[0] * a + norm[1] * b

    The ReLU keeps weights ≥ 0 (preventing destructive interference).
    Dividing by the sum ensures the fused magnitude stays in the same
    range as the inputs, which stabilises training.

    Starting the raw weights at 1.0 means the network begins with an
    equal 50/50 mix and diverges from there only when the gradient signal
    warrants it.

    Args:
        eps : small constant added to the denominator (avoids division by
              zero if both weights collapse to 0 after ReLU).
    """

    def __init__(self, eps: float = 1e-4):
        super().__init__()
        # TODO C1: define self.w and self.eps.
        #   self.w   = nn.Parameter(torch.ones(2))   # two inputs -> two weights
        #   self.eps = eps
        raise NotImplementedError(
            "Implement BiFPNFusion.__init__() in models/fpn_exercise.py "
            "and remove this exception."
        )

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        # TODO C2: compute the normalised weighted sum.
        #
        #   w = F.relu(self.w)            # non-negative
        #   w = w / (w.sum() + self.eps)  # sum-to-1
        #   return w[0] * a + w[1] * b
        raise NotImplementedError(
            "Implement BiFPNFusion.forward() in models/fpn_exercise.py "
            "and remove this exception."
        )


# ---------------------------------------------------------------------------
# PART D + E — Bidirectional FPN Classifier
# ---------------------------------------------------------------------------

class BiFPNClassifier(nn.Module):
    """
    STUDENT TODO (Parts D, E): build a multi-scale classifier using BiFPN.

    How BiFPN extends FPN
    ---------------------
    FPN uses a *single* top-down pathway:
        deep (coarse) features flow upward to enrich shallower (fine) levels.

    BiFPN adds a second *bottom-up* pathway after the top-down pass:
        the top-down-enriched features flow back downward to enrich coarser
        levels with information that originally came from finer scales.

    Both directions use BiFPNFusion (learned weighted add) instead of the
    plain addition used in FPN, giving each merge node its own learned
    weighting of its two inputs.

    Two-pass BiFPN pathway (all levels share BIFPN_CHANNELS = 128 channels)
    -----------------------------------------------------------------------

    Step 1 — lateral projections (project backbone levels to common width):
        lat2, lat3, lat4, lat5  =  lat2(c2), lat3(c3), lat4(c4), lat5(c5)

    Step 2 — top-down pass (coarse->fine direction):
        td5 = lat5
        td4 = fuse(lat4, upsample(td5))
        td3 = fuse(lat3, upsample(td4))
        td2 = fuse(lat2, upsample(td3))   <- finest level, no further top-down

    Step 3 — bottom-up pass (fine->coarse direction):
        p2  = td2                         <- finest level, unchanged
        p3  = fuse(td3, downsample(p2))
        p4  = fuse(td4, downsample(p3))
        p5  = fuse(td5, downsample(p4))   <- coarsest level

    Step 4 — apply a 3x3 smoothing conv to each output level.

    Classification head
    -------------------
        Pool each Pᵢ -> [B, 128], concatenate -> [B, 512]
        Linear(512, num_classes) -> [B, num_classes]

    Backbone stage outputs (for 96x96 input)
    ----------------------------------------
        c2 = stage1:  [B, 32,  48, 48]
        c3 = stage2:  [B, 64,  24, 24]
        c4 = stage3:  [B, 128, 12, 12]
        c5 = stage4:  [B, 256,  6,  6]
    """

    def __init__(self, num_classes: int = 10):
        super().__init__()

        # -------------------------------------------------------------------
        # TODO D1: Backbone stages (same as SimpleCNN).
        #   self.stage1 = _conv_block(3,   32)
        #   self.stage2 = _conv_block(32,  64)
        #   self.stage3 = _conv_block(64,  128)
        #   self.stage4 = _conv_block(128, 256)

        # -------------------------------------------------------------------
        # TODO D2: Lateral 1x1 convolutions.
        # Project each backbone level to BIFPN_CHANNELS before the BiFPN passes.
        #   self.lat2 = nn.Conv2d(32,  BIFPN_CHANNELS, kernel_size=1)
        #   self.lat3 = nn.Conv2d(64,  BIFPN_CHANNELS, kernel_size=1)
        #   self.lat4 = nn.Conv2d(128, BIFPN_CHANNELS, kernel_size=1)
        #   self.lat5 = nn.Conv2d(256, BIFPN_CHANNELS, kernel_size=1)

        # -------------------------------------------------------------------
        # TODO D3: Top-down BiFPN fusion nodes (levels 5->4, 4->3, 3->2).
        # P5 is at the top of the top-down pass and has no upstream node.
        #   self.td_fuse4 = BiFPNFusion()   # merges lat4 + upsample(td5)
        #   self.td_fuse3 = BiFPNFusion()   # merges lat3 + upsample(td4)
        #   self.td_fuse2 = BiFPNFusion()   # merges lat2 + upsample(td3)

        # -------------------------------------------------------------------
        # TODO D4: Bottom-up BiFPN fusion nodes (levels 2->3, 3->4, 4->5)
        # and a downsampling layer.
        # P2 is the start of the bottom-up pass and has no upstream node.
        #   self.bu_fuse3   = BiFPNFusion()   # merges td3 + downsample(p2)
        #   self.bu_fuse4   = BiFPNFusion()   # merges td4 + downsample(p3)
        #   self.bu_fuse5   = BiFPNFusion()   # merges td5 + downsample(p4)
        #   self.downsample = nn.MaxPool2d(kernel_size=2, stride=2)

        # -------------------------------------------------------------------
        # TODO D5: Output 3x3 smoothing convolutions (one per pyramid level).
        #   self.out2 = nn.Conv2d(BIFPN_CHANNELS, BIFPN_CHANNELS, kernel_size=3, padding=1)
        #   self.out3 = nn.Conv2d(BIFPN_CHANNELS, BIFPN_CHANNELS, kernel_size=3, padding=1)
        #   self.out4 = nn.Conv2d(BIFPN_CHANNELS, BIFPN_CHANNELS, kernel_size=3, padding=1)
        #   self.out5 = nn.Conv2d(BIFPN_CHANNELS, BIFPN_CHANNELS, kernel_size=3, padding=1)

        # -------------------------------------------------------------------
        # TODO D6: Global pooling and linear classifier.
        #   self.pool       = nn.AdaptiveAvgPool2d(1)
        #   self.classifier = nn.Linear(4 * BIFPN_CHANNELS, num_classes)
        #   (4 levels × 128 channels = 512)

        raise NotImplementedError(
            "Implement BiFPNClassifier.__init__() in models/fpn_exercise.py "
            "and remove this exception."
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # -------------------------------------------------------------------
        # TODO E1: Run the backbone; project all levels through lateral convs.
        #
        #   c2 = self.stage1(x)    # [B, 32,  48, 48]
        #   c3 = self.stage2(c2)   # [B, 64,  24, 24]
        #   c4 = self.stage3(c3)   # [B, 128, 12, 12]
        #   c5 = self.stage4(c4)   # [B, 256,  6,  6]
        #
        #   lat2 = self.lat2(c2)     # [B, 128, 48, 48]
        #   lat3 = self.lat3(c3)     # [B, 128, 24, 24]
        #   lat4 = self.lat4(c4)     # [B, 128, 12, 12]
        #   lat5 = self.lat5(c5)     # [B, 128,  6,  6]

        # -------------------------------------------------------------------
        # TODO E2: Top-down pass.
        # Start from the deepest (smallest) level and upsample upward.
        #
        #   td5 = lat5
        #   td4 = self.td_fuse4(lat4, F.interpolate(td5, size=lat4.shape[-2:], mode="nearest"))
        #   td3 = self.td_fuse3(lat3, F.interpolate(td4, size=lat3.shape[-2:], mode="nearest"))
        #   td2 = self.td_fuse2(lat2, F.interpolate(td3, size=lat2.shape[-2:], mode="nearest"))

        # -------------------------------------------------------------------
        # TODO E3: Bottom-up pass.
        # Start from td2 (finest scale) and downsample downward.
        # Note: td3, td4, td5 are the top-down outputs — reuse them here as
        # the "same-level" input to each bottom-up fusion node.
        #
        #   p2 = td2
        #   p3 = self.bu_fuse3(td3, self.downsample(p2))
        #   p4 = self.bu_fuse4(td4, self.downsample(p3))
        #   p5 = self.bu_fuse5(td5, self.downsample(p4))

        # -------------------------------------------------------------------
        # TODO E4: Apply output smoothing, pool, concatenate, classify.
        #
        #   p2 = self.out2(p2)
        #   p3 = self.out3(p3)
        #   p4 = self.out4(p4)
        #   p5 = self.out5(p5)
        #
        #   feat = torch.cat([
        #       self.pool(p2).flatten(1),   # [B, 128]
        #       self.pool(p3).flatten(1),   # [B, 128]
        #       self.pool(p4).flatten(1),   # [B, 128]
        #       self.pool(p5).flatten(1),   # [B, 128]
        #   ], dim=1)                       # [B, 512]
        #   return self.classifier(feat)

        raise NotImplementedError(
            "Implement BiFPNClassifier.forward() in models/fpn_exercise.py "
            "and remove this exception."
        )
