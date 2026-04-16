# Machine Learning Session 16: Multi-Scale Classification
## Channel Attention (SE Blocks) & Bidirectional Feature Pyramids (BiFPN)

### Session Overview
**Duration**: 1 hour
**Prerequisites**: Completed Session 15 (super-resolution, PyTorch training loops)
**Goal**: Understand why single-scale classification fails on varied object sizes, then fix it with channel attention and multi-scale feature fusion
**Dataset**: STL-10 (96×96 natural images, 10 classes, 1,500 train / 400 val)

---

### Session Timeline

| Time        | Activity                                                        |
|-------------|-----------------------------------------------------------------|
| 0:00 - 0:10 | 1. Motivation: what does a plain CNN miss?                     |
| 0:10 - 0:25 | 2. Guided demo: SE blocks and BiFPN walkthrough                |
| 0:25 - 0:55 | 3. Solo exercise: implement SE, BiFPN, and SE+BiFPN            |
| 0:55 - 1:00 | 4. Compare all four models and discuss results                 |

---

## 1. Session Objective

By the end of this session, you will be able to:
- Explain why channel attention improves classification
- Implement a Squeeze-and-Excitation (SE) block from scratch
- Explain what a Bidirectional Feature Pyramid Network (BiFPN) is and why bidirectional fusion outperforms a single top-down pass
- Implement a BiFPN weighted fusion node and wire up the two-pass pyramid
- Combine SE blocks and BiFPN into a single model and reason about how the two techniques interact
- Measure accuracy improvements from each technique and their combination

---

## 2. The Problem with Plain CNNs

The `SimpleCNN` baseline classifies only from the **deepest** feature map
(stage 4 output, 6×6 spatial size).  Two weaknesses:

**Weakness 1 — all channels treated equally**
Each convolutional layer produces many channels (feature detectors).  Not all of
them are useful for every image.  A channel that detects "horizontal edges" may
be very informative for an airplane but useless for identifying a monkey.  The
plain CNN passes all channels forward with equal weight.

**Weakness 2 — only the deepest features are used**
Deep features are semantically rich but spatially coarse.  Shallow features are
spatially detailed but semantically simple.  When objects appear at different
scales — small objects in large images, or objects that fill the frame — a
network that discards all shallow features misses important information.

---

## 3. Solution 1: Squeeze-and-Excitation Blocks

An SE block (Hu et al., 2018) adds a lightweight module after each convolutional
stage that learns *which channels matter* for the current image.

```
Input feature map [B, C, H, W]
        |
        |--- Squeeze: AdaptiveAvgPool2d(1) ---> [B, C]
        |
        |--- Excitation: Linear -> ReLU -> Linear -> Sigmoid ---> [B, C]
        |
        x * excitation_weights (broadcast over H, W) ---> [B, C, H, W]
```

- **Squeeze**: collapses spatial dimensions to a single global descriptor per channel.
- **Excitation**: a small bottleneck MLP learns per-channel gates in (0, 1).
- **Scale**: the original feature map is multiplied channel-wise by these gates.

The key insight: the SE block adds almost no parameters but allows the network to
*focus* on informative channels and *suppress* noisy ones dynamically for each image.

---

## 4. Solution 2: Bidirectional Feature Pyramid Network (BiFPN)

A BiFPN (Tan et al., 2020) extends the classic FPN by adding a **bottom-up
pathway** after the top-down pass, so information flows in *both* directions
through the pyramid.  Each merge node uses **learned weighted fusion** instead
of plain addition, letting the network control how much each input scale
contributes at every node.

```
Backbone          Top-down pass (↑)                 Bottom-up pass (↓)
--------          -----------------                 ------------------
C2 [48×48]  -lat→ td2 = fuse(l2, upsample(td3))   P2 = td2
C3 [24×24]  -lat→ td3 = fuse(l3, upsample(td4))   P3 = fuse(td3, pool(P2))
C4 [12×12]  -lat→ td4 = fuse(l4, upsample(td5))   P4 = fuse(td4, pool(P3))
C5 [ 6×6 ]  -lat→ td5 = l5                        P5 = fuse(td5, pool(P4))
```

**BiFPN fusion node**: `fuse(a, b) = (w₁·a + w₂·b) / (w₁ + w₂ + ε)`
where w₁, w₂ are learned non-negative scalar weights (initialised to 1).

For classification, each Pᵢ is pooled to a vector and the four vectors are
concatenated before the linear classifier.  The model votes across all scales
with the benefit of bidirectional context at every level.

---

## 5. Dataset: STL-10

| Property       | Value                                          |
|----------------|------------------------------------------------|
| Source         | `torchvision.datasets.STL10` (auto-download)  |
| Image size     | 96 × 96 pixels, RGB                           |
| Classes        | airplane, bird, car, deer, dog, horse, monkey, ship, truck, frog |
| Train split    | 5,000 labelled images (we use 1,500)           |
| Test split     | 8,000 images (we use 400 for validation)       |

STL-10 was chosen over CIFAR-10 because its larger 96×96 images make
multi-scale reasoning more meaningful — there are three useful pyramid levels
between the input size and the 6×6 deep feature map.

---

## 6. Repository Structure

```
il-crimson-rise-tutorial-16/
  README.md
  STUDENT_WORK_ON_FILES.md      # start here
  requirements.txt
  common/
    config.py                   # SessionConfig dataclass
    data.py                     # STL-10 dataloaders
    engine.py                   # train / validation loops
    metrics.py                  # top-1 accuracy helper
    viz.py                      # prediction grid + training curves
    seed.py                     # reproducibility helpers
    pipeline.py                 # shared run_suite runner
    problem_api.py              # ProblemDefinition interface
    problem_exercise.py         # STUDENT TODO: loss + postprocess
  models/
    simple_cnn.py               # Model 1: plain CNN baseline (provided)
    se_exercise.py              # Model 2: STUDENT TODO — SE blocks
    fpn_exercise.py             # Model 3: STUDENT TODO — BiFPN classifier
    se_fpn_exercise.py          # Model 4: STUDENT TODO — SE + BiFPN classifier
  solutions/
    problem_solution.py         # reference problem definition
    se_solution.py              # reference SE implementation
    fpn_solution.py             # reference BiFPN implementation
    se_fpn_solution.py          # reference SE + BiFPN implementation
  run_student_models.py         # runs baseline + student exercises
  run_solution_models.py        # runs baseline + reference solutions
```

---

## 7. Model Architectures

### Model 1 — `SimpleCNN` (provided, do not modify)
```
Input [B, 3, 96, 96]
  Stage 1: Conv(3->32)   + BN + ReLU + MaxPool  -> [B, 32,  48, 48]
  Stage 2: Conv(32->64)  + BN + ReLU + MaxPool  -> [B, 64,  24, 24]
  Stage 3: Conv(64->128) + BN + ReLU + MaxPool  -> [B, 128, 12, 12]
  Stage 4: Conv(128->256)+ BN + ReLU + MaxPool  -> [B, 256,  6,  6]
  AdaptiveAvgPool(1) -> Linear(256, 10) -> [B, 10]
```

### Model 2 — `SENet` (student exercise)
Identical to SimpleCNN but each stage ends with an SEBlock:
```
  Stage 1: Conv + BN + ReLU + MaxPool + SE(32)
  Stage 2: Conv + BN + ReLU + MaxPool + SE(64)
  Stage 3: Conv + BN + ReLU + MaxPool + SE(128)
  Stage 4: Conv + BN + ReLU + MaxPool + SE(256)
  AdaptiveAvgPool(1) -> Linear(256, 10) -> [B, 10]
```

### Model 3 — `BiFPNClassifier` (student exercise)
Same backbone but retains all intermediate feature maps, runs BiFPN, and fuses them:
```
  Backbone:   stages 1-4 (same as SimpleCNN)
  BiFPN neck: lateral 1×1 projections
              → top-down pass   (weighted fuse + nearest upsample)
              → bottom-up pass  (weighted fuse + MaxPool)
              → 3×3 output smoothing convs
  Head:       pool each pyramid level, concatenate [B, 512], Linear(512, 10)
```

### Model 4 — `SEBiFPNClassifier` (student exercise)
SE-augmented backbone feeding into BiFPN neck:
```
  Backbone:   stages 1-4, each with SEBlock appended after MaxPool
  BiFPN neck: identical to Model 3
  Head:       pool each pyramid level, concatenate [B, 512], Linear(512, 10)
```

---

## 8. Problem Definition Exercise

Students implement `build_problem_definition()` in `common/problem_exercise.py`.

This reinforces that formulating the ML problem is separate from building the model:

| Component        | Classification choice                             |
|------------------|---------------------------------------------------|
| `loss_fn`        | `nn.CrossEntropyLoss()` (optionally with `label_smoothing=0.1`) |
| `postprocess_fn` | `F.softmax(logits, dim=1)` → class probabilities  |

---

## 9. Execution Workflow

Install dependencies:
```bash
pip install -r requirements.txt
```

Run student pipeline:
```bash
python run_student_models.py
```

Run reference pipeline (instructor):
```bash
python run_solution_models.py
```

Override defaults:
```bash
python run_student_models.py --epochs 3 --batch-size 64
```

Outputs for each model are saved to `runs/session16/<suite>/<model_name>/`:
- `best_model.pth` — saved weights
- `training_curves.png` — loss and accuracy over epochs
- `predictions.png` — grid of val images with true/predicted labels
- `summary.txt` — final metrics for all models

---

## 10. Success Criteria

- Student pipeline completes without `NotImplementedError`.
- `SENet` achieves higher validation accuracy than `SimpleCNN`.
- `BiFPNClassifier` achieves higher validation accuracy than `SimpleCNN`.
- `SEBiFPNClassifier` achieves the highest validation accuracy of the four.
- All four models train in under 15 minutes on CPU.

---

## 11. Optional Homework

- Add a reduction hyperparameter sweep for SE blocks (try reduction = 4, 8, 16, 32).
- Implement a second BiFPN pass (stack two bidirectional rounds) and compare with one pass.
- Replace nearest-neighbour upsampling in the BiFPN with bilinear and compare.
- Add a fifth pyramid level by inserting a strided conv on top of C5 (P6).
- Try `nn.CrossEntropyLoss(label_smoothing=0.2)` and report the accuracy change.
- Inspect the learned BiFPN fusion weights after training — which direction (top-down vs bottom-up) does the model trust more at each level?
