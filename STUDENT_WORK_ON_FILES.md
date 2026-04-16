# Student Work Plan (Session 16)

This file tells you exactly which files to edit, in what order.

## Files You Should Edit

1. `common/problem_exercise.py`
2. `models/se_exercise.py`
3. `models/fpn_exercise.py`
4. `models/se_fpn_exercise.py`

## Files You Should NOT Edit

- `models/simple_cnn.py` — provided baseline, do not modify
- `run_student_models.py` — runner script
- Anything in `solutions/` — reference answers, look after you've tried

---

## Recommended Order

### Step 1 — Problem definition (`common/problem_exercise.py`)

Implement `build_problem_definition()`:
- `loss_fn(logits, labels)` — use `nn.CrossEntropyLoss()`.
- `postprocess_fn(logits)` — use `F.softmax(logits, dim=1)`.
- Return a `ProblemDefinition`.

This step is mostly review from Sessions 3 and 8.  It should take ~10 minutes.

Quick sanity check before moving on:
```python
import torch, torch.nn as nn
criterion = nn.CrossEntropyLoss()
loss = criterion(torch.randn(4, 10), torch.randint(0, 10, (4,)))
print(loss)        # should be a finite positive scalar
```

---

### Step 2 — SE blocks (`models/se_exercise.py`)

**Part A: implement `SEBlock`**
- `A1` — define `self.squeeze = nn.AdaptiveAvgPool2d(1)`.
- `A2` — calculate `mid = max(channels // reduction, 4)`.
- `A3` — define `self.excitation` as Linear → ReLU → Linear → Sigmoid.
- `A4` — implement `forward`: squeeze → flatten → excite → reshape → multiply.

**Part B: implement `SENet`**
- `B1–B4` — define four stages identical to `SimpleCNN` but with `SEBlock`
  appended after each `MaxPool`.
- `B5` — define `self.pool` and `self.classifier`.
- `B6` — implement the forward pass (identical flow to `SimpleCNN`).

Quick shape check after finishing Part A:
```python
import torch
from models.se_exercise import SEBlock
block = SEBlock(64)
out = block(torch.randn(2, 64, 24, 24))
print(out.shape)   # should be torch.Size([2, 64, 24, 24])
```

---

### Step 3 — BiFPN classifier (`models/fpn_exercise.py`)

**Part C: implement `BiFPNFusion`**
- `C1` — define `self.w = nn.Parameter(torch.ones(2))` and store `self.eps`.
- `C2` — implement `forward`: `w = relu(self.w)` → normalise → weighted sum.

**Part D: `BiFPNClassifier.__init__` (D1–D6)**
- `D1` — four backbone stages using `_conv_block`.
- `D2` — four lateral 1×1 convolutions (`lat2`–`lat5`).
- `D3` — three top-down fusion nodes (`td_fuse4`, `td_fuse3`, `td_fuse2`).
- `D4` — three bottom-up fusion nodes (`bu_fuse3`, `bu_fuse4`, `bu_fuse5`) + `self.downsample`.
- `D5` — four output 3×3 smoothing convs (`out2`–`out5`).
- `D6` — `self.pool` and `self.classifier = Linear(4 * BIFPN_CHANNELS, num_classes)`.

**Part E: `BiFPNClassifier.forward` (E1–E4)**
- `E1` — run backbone; apply lateral projections to get `l2`, `l3`, `l4`, `l5`.
- `E2` — top-down pass: start from `td5 = l5`, upsample and fuse downward.
- `E3` — bottom-up pass: start from `p2 = td2`, downsample and fuse upward.
- `E4` — apply output smoothing convs; pool each level, concatenate, classify.

Quick shape check after finishing `__init__` and `forward`:
```python
import torch
from models.fpn_exercise import BiFPNClassifier
model = BiFPNClassifier()
out = model(torch.randn(2, 3, 96, 96))
print(out.shape)   # should be torch.Size([2, 10])
```

---

### Step 4 — Combined SE + BiFPN classifier (`models/se_fpn_exercise.py`)

This file is *less scaffolded* than Steps 2 and 3 — you have already written
both building blocks.  The challenge here is combining them cleanly.

**Part F: re-implement `SEBlock` and `BiFPNFusion`**
- `F-a` — write `SEBlock` from memory (no step-by-step hints).
- `F-b` — write `BiFPNFusion` from memory.

**Part G: implement `SEBiFPNClassifier`**
- `G1` — four SE-augmented backbone stages using `_se_conv_block`.
- `G2` — four lateral 1×1 projections.
- `G3` — six BiFPN fusion nodes (`td_fuse4/3/2`, `bu_fuse3/4/5`) + `downsample`.
- `G4` — four output 3×3 smoothing convs + `pool` + `classifier`.
- `G5` — forward: backbone + lateral projections.
- `G6` — forward: top-down BiFPN pass.
- `G7` — forward: bottom-up BiFPN pass.
- `G8` — forward: smooth, pool, concatenate, classify.

Quick shape check:
```python
import torch
from models.se_fpn_exercise import SEBiFPNClassifier
model = SEBiFPNClassifier()
out = model(torch.randn(2, 3, 96, 96))
print(out.shape)   # should be torch.Size([2, 10])
```

---

## Run Commands

Install dependencies:
```bash
pip install -r requirements.txt
```

Run student pipeline:
```bash
python run_student_models.py
```

Run reference pipeline (instructor comparison):
```bash
python run_solution_models.py
```

Override epochs or batch size:
```bash
python run_student_models.py --epochs 3 --batch-size 64
```

---

## Shape Reference

| Point in network         | Shape                   |
|--------------------------|-------------------------|
| Input image              | `[B, 3, 96, 96]`        |
| After stage 1 (c2)       | `[B, 32, 48, 48]`       |
| After stage 2 (c3)       | `[B, 64, 24, 24]`       |
| After stage 3 (c4)       | `[B, 128, 12, 12]`      |
| After stage 4 (c5)       | `[B, 256, 6, 6]`        |
| SEBlock input/output     | same as stage output    |
| After lateral projection | `[B, 128, ?, ?]`        |
| BiFPN P5 / td5           | `[B, 128, 6, 6]`        |
| BiFPN P4                 | `[B, 128, 12, 12]`      |
| BiFPN P3                 | `[B, 128, 24, 24]`      |
| BiFPN P2                 | `[B, 128, 48, 48]`      |
| BiFPN aggregated         | `[B, 512]`              |
| Model output (logits)    | `[B, 10]`               |

---

## Minimum Success Criteria

- Student pipeline runs without `NotImplementedError`.
- `SENet` achieves higher validation accuracy than `SimpleCNN`.
- `BiFPNClassifier` achieves higher validation accuracy than `SimpleCNN`.
- `SEBiFPNClassifier` achieves the highest validation accuracy of the four.

## If You Get Stuck

- Print tensor shapes at each step in `forward()`.
- Start with the shape check snippets above before running full training.
- Keep changes small and rerun often.
- Reference solutions are in `solutions/` — check them only after you've tried.
