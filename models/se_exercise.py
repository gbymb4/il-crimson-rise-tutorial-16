import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# PART A — Squeeze-and-Excitation Block
# ---------------------------------------------------------------------------

class SEBlock(nn.Module):
    """
    STUDENT TODO (Part A): Implement Squeeze-and-Excitation channel attention.

    What this block does
    --------------------
    An SE block looks at an entire feature map [B, C, H, W] and produces a
    per-channel weight in (0, 1) that rescales each channel.  Channels that
    are globally informative get a weight close to 1; uninformative channels
    get suppressed toward 0.

    The two stages:

    1) SQUEEZE — collapse spatial dimensions into a single descriptor.
       Each channel is reduced to one number by global average pooling:
           gap = AdaptiveAvgPool2d(1)  ->  shape [B, C, 1, 1]
       Flatten to [B, C] before the next stage.

    2) EXCITATION — learn which channels matter via a small bottleneck MLP:
           Linear(C -> C // reduction)  ->  ReLU
           Linear(C // reduction -> C)  ->  Sigmoid
       Output shape: [B, C].  Reshape to [B, C, 1, 1] for broadcasting.

    3) SCALE — multiply the original feature map by the learned weights:
           output = input * excitation_weights   (broadcast over H, W)

    Args:
        channels  : number of input (and output) channels.
        reduction : bottleneck reduction ratio.  C // reduction gives the
                    hidden size of the excitation MLP.  Default 16 (from paper).
    """

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()

        # TODO A1: Define the squeeze operation.
        #   Use nn.AdaptiveAvgPool2d(1) to collapse H and W to size 1.
        #   Store it as self.squeeze.
        raise NotImplementedError(
            "Implement SEBlock.__init__() in models/se_exercise.py "
            "and remove this exception."
        )

        # TODO A2: Calculate the hidden dimension for the excitation MLP.
        #   mid = max(channels // reduction, 4)
        #   The max(..., 4) prevents the hidden size collapsing to 0 for
        #   very small channel counts.

        # TODO A3: Define the excitation MLP as self.excitation.
        #   It must be an nn.Sequential containing, in order:
        #     nn.Linear(channels, mid)
        #     nn.ReLU(inplace=True)
        #     nn.Linear(mid, channels)
        #     nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO A4: implement the forward pass.
        #
        # Step-by-step:
        #   1. B, C, _, _ = x.shape
        #   2. s = self.squeeze(x)           # [B, C, 1, 1]
        #   3. s = s.view(B, C)              # [B, C]
        #   4. e = self.excitation(s)        # [B, C]
        #   5. e = e.view(B, C, 1, 1)        # [B, C, 1, 1]  (for broadcasting)
        #   6. return x * e                  # rescale each channel
        raise NotImplementedError(
            "Implement SEBlock.forward() in models/se_exercise.py "
            "and remove this exception."
        )


# ---------------------------------------------------------------------------
# PART B — SE-augmented CNN
# ---------------------------------------------------------------------------

class SENet(nn.Module):
    """
    STUDENT TODO (Part B): augment the baseline CNN with SE channel attention.

    Architecture goal
    -----------------
    Take the same 4-stage backbone as SimpleCNN and add an SEBlock at the
    end of each stage (after MaxPool).  The classifier head is unchanged.

    Stage structure with SE:
        Conv(in->out, 3x3) -> BatchNorm -> ReLU -> MaxPool -> SEBlock(out)

    Why does this help?
    -------------------
    After each pooling step, the SE block recalibrates which feature channels
    are most useful for the current image.  With no parameter budget increase
    in the conv layers, the network becomes selective about what it passes
    forward — especially valuable when objects appear at different scales
    and not all feature channels are equally relevant.

    Expected accuracy improvement over SimpleCNN: ~2–5 percentage points.

    Architecture
    ------------
    Input:   [B, 3, 96, 96]
    Stage 1: Conv(3->32)   + BN + ReLU + MaxPool + SE(32)   -> [B, 32, 48, 48]
    Stage 2: Conv(32->64)  + BN + ReLU + MaxPool + SE(64)   -> [B, 64, 24, 24]
    Stage 3: Conv(64->128) + BN + ReLU + MaxPool + SE(128)  -> [B, 128, 12, 12]
    Stage 4: Conv(128->256)+ BN + ReLU + MaxPool + SE(256)  -> [B, 256,  6,  6]
    Head:    AdaptiveAvgPool(1) + Linear(256 -> num_classes)
    Output:  [B, num_classes]  (raw logits)
    """

    def __init__(self, num_classes: int = 10):
        super().__init__()

        # TODO B1: Define self.stage1.
        #   It must be an nn.Sequential containing:
        #     Conv2d(3, 32, kernel_size=3, padding=1, bias=False)
        #     BatchNorm2d(32)
        #     ReLU(inplace=True)
        #     MaxPool2d(kernel_size=2, stride=2)
        #     SEBlock(32)
        #
        # Repeat the same pattern for stages 2, 3, 4 with the channel
        # sizes shown in the docstring above.
        #
        # TODO B2: Define self.stage2 (32 -> 64 channels).
        # TODO B3: Define self.stage3 (64 -> 128 channels).
        # TODO B4: Define self.stage4 (128 -> 256 channels).

        # TODO B5: Define global average pooling and the linear classifier.
        #   self.pool       = nn.AdaptiveAvgPool2d(1)
        #   self.classifier = nn.Linear(256, num_classes)

        raise NotImplementedError(
            "Implement SENet.__init__() in models/se_exercise.py "
            "by replacing TODOs and removing this exception."
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO B6: pass x through all 4 stages, then pool, flatten, classify.
        #
        # Shape trace (for debugging):
        #   x after stage1: [B, 32,  48, 48]
        #   x after stage2: [B, 64,  24, 24]
        #   x after stage3: [B, 128, 12, 12]
        #   x after stage4: [B, 256,  6,  6]
        #   x after pool:   [B, 256,  1,  1]  ->  flatten  ->  [B, 256]
        #   output:         [B, num_classes]
        raise NotImplementedError(
            "Implement SENet.forward() in models/se_exercise.py "
            "by replacing TODOs and removing this exception."
        )
