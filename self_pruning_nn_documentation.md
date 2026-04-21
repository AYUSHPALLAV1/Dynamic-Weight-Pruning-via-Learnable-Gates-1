# Self-Pruning Neural Network — Complete Technical Documentation

> **Project:** Tredence Analytics — Dynamic Weight Pruning via Learnable Gates  
> **Target Dataset:** CIFAR-10  
> **Paradigm:** Structured Sparsity Learning During Training

---

## Table of Contents

1. [Tech Stack & Dependencies](#1-tech-stack--dependencies)
2. [Architecture Overview](#2-architecture-overview)
3. [Core Algorithm Design](#3-core-algorithm-design)
4. [Data Ingestion & Preprocessing Pipeline](#4-data-ingestion--preprocessing-pipeline)
5. [PrunableLinear Layer — Deep Dive](#5-prunablelinear-layer--deep-dive)
6. [Sparsity Loss Formulation — Mathematical Grounding](#6-sparsity-loss-formulation--mathematical-grounding)
7. [Training Pipeline Design](#7-training-pipeline-design)
8. [Evaluation & Output Methods](#8-evaluation--output-methods)
9. [Hyperparameter Strategy](#9-hyperparameter-strategy)
10. [Algorithm Efficiency & Optimization](#10-algorithm-efficiency--optimization)
11. [Testing Strategy](#11-testing-strategy)
12. [Code Structure & File Layout](#12-code-structure--file-layout)
13. [Complete Annotated Implementation](#13-complete-annotated-implementation)
14. [Report Template (Markdown)](#14-report-template-markdown)

---

## 1. Tech Stack & Dependencies

### Core Framework

| Library | Version | Purpose |
|---|---|---|
| `Python` | 3.10+ | Language runtime |
| `PyTorch` | 2.2.x | Neural network framework, autograd, CUDA |
| `torchvision` | 0.17.x | CIFAR-10 dataset loader, transforms |
| `numpy` | 1.26.x | Array ops, statistics |
| `matplotlib` | 3.8.x | Gate distribution plots, training curves |
| `tqdm` | 4.66.x | Progress bars in training loop |
| `pandas` | 2.2.x | Results table for lambda comparison |
| `tabulate` | 0.9.x | Pretty-print results table in terminal |

### Optional but Recommended

| Library | Version | Purpose |
|---|---|---|
| `torch.cuda` | (bundled) | GPU acceleration |
| `torchinfo` | 1.8.x | Model summary with parameter counts |
| `wandb` | 0.16.x | Experiment tracking (optional) |

### Installation Command

```bash
pip install torch torchvision numpy matplotlib tqdm pandas tabulate torchinfo
```

### Hardware Requirements

| Setup | Minimum | Recommended |
|---|---|---|
| RAM | 8 GB | 16 GB |
| GPU | None (CPU works) | NVIDIA GPU with 4 GB VRAM |
| Disk | 500 MB (CIFAR-10 ~170 MB) | 2 GB |

---

## 2. Architecture Overview

```
CIFAR-10 Input (3 x 32 x 32)
        |
        v
+---------------------+
|  Flatten Layer      |  -> 3072 features
+----------+----------+
           |
           v
+---------------------+
|  PrunableLinear     |  3072 -> 1024
|  + BatchNorm + ReLU |
|  + Dropout(0.3)     |
+----------+----------+
           |
           v
+---------------------+
|  PrunableLinear     |  1024 -> 512
|  + BatchNorm + ReLU |
|  + Dropout(0.3)     |
+----------+----------+
           |
           v
+---------------------+
|  PrunableLinear     |  512 -> 256
|  + BatchNorm + ReLU |
+----------+----------+
           |
           v
+---------------------+
|  PrunableLinear     |  256 -> 10 (logits)
|  (Output Layer)     |
+----------+----------+
           |
           v
     CrossEntropyLoss
           +
     lambda x L1(all gates)
           =
       Total Loss
```

**Why a flat MLP over CIFAR-10?**  
The task explicitly tests the PrunableLinear mechanism, not the best accuracy on CIFAR-10. A deep MLP gives enough parameters (millions of gates) to demonstrate sparsity meaningfully while staying architecturally simple and interpretable.

---

## 3. Core Algorithm Design

### The Gating Mechanism

Every weight `w_ij` in every linear layer is paired with a learnable scalar `s_ij` (a gate score). The effective weight used during forward computation is:

```
gate_ij    = sigmoid(s_ij)         in (0, 1)
w_ij_eff   = w_ij x gate_ij
```

The output neuron j for input x is then:

```
y_j = SUM_i (w_ij x gate_ij x x_i) + b_j
```

### Why Sigmoid for the Gate?

- Naturally maps any real-valued score to `(0, 1)`.
- Differentiable everywhere — gradients flow back to `s_ij`.
- When `s_ij -> -inf`, `gate_ij -> 0` (weight effectively removed).
- When `s_ij -> +inf`, `gate_ij -> 1` (weight fully active).

### Why L1 on Gate Values (Not Scores)?

The L1 penalty is applied to `sigmoid(s_ij)` — the actual gate values — not the raw scores. This is critical:

- L1 norm of the gates directly penalizes **activation**, not the score magnitude.
- L1 is known to produce exact zeros (unlike L2 which only shrinks values).
- Gradient of `|g|` w.r.t. `s` = `sign(g) x sigmoid'(s)`, which consistently pushes scores toward -inf, collapsing gates to 0.
- A gate at exactly 0 means that weight contributes **zero** to computation and memory in a truly pruned system.

### Total Loss

```
L_total = L_CE(y_hat, y) + lambda x SUM_{all layers} SUM_{i,j} sigmoid(s_ij)
```

Where:
- `L_CE` = cross-entropy classification loss
- `lambda` = sparsity regularization strength (the key hyperparameter)
- The summation is over every gate in every `PrunableLinear` layer

---

## 4. Data Ingestion & Preprocessing Pipeline

### CIFAR-10 Facts

| Property | Value |
|---|---|
| Classes | 10 (airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck) |
| Train samples | 50,000 |
| Test samples | 10,000 |
| Image size | 32 x 32 x 3 |
| Pixel range (raw) | [0, 255] |

### Preprocessing Transforms

**Training Set (with augmentation):**

```python
transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),          # Geometric augmentation
    transforms.RandomCrop(32, padding=4),             # Padding then crop
    transforms.ColorJitter(brightness=0.2,            # Color augmentation
                           contrast=0.2,
                           saturation=0.2),
    transforms.ToTensor(),                            # PIL -> [0,1] float tensor
    transforms.Normalize(
        mean=(0.4914, 0.4822, 0.4465),               # CIFAR-10 channel means
        std=(0.2470, 0.2435, 0.2616)                 # CIFAR-10 channel stds
    )
])
```

**Test Set (no augmentation, deterministic):**

```python
transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.4914, 0.4822, 0.4465),
        std=(0.2470, 0.2435, 0.2616)
    )
])
```

### Why These Normalization Values?

These are the per-channel mean and std computed over the entire CIFAR-10 training set. Normalizing ensures:
- Input values are zero-centered (aids gradient flow).
- All channels have unit variance (prevents one channel dominating).

### DataLoader Configuration

```python
DataLoader(
    dataset,
    batch_size=256,         # Large batch -> stable gradient estimates
    shuffle=True,           # Shuffle only for training
    num_workers=4,          # Parallel data loading (set to 0 on Windows)
    pin_memory=True,        # Faster CPU->GPU transfer
    drop_last=True          # Avoid partial batches distorting loss scale
)
```

**Batch size guidance:**
- 128-256 is optimal for CIFAR-10 MLP training.
- Larger batches -> more stable sparsity loss signal.
- Smaller batches -> noisier but sometimes better generalization.

---

## 5. PrunableLinear Layer — Deep Dive

### Implementation Blueprint

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class PrunableLinear(nn.Module):
    """
    A drop-in replacement for nn.Linear that learns gate parameters
    alongside its weights. Each weight w_ij has a paired scalar gate score
    s_ij. The effective weight is: w_ij * sigmoid(s_ij).

    The gate_scores tensor is a fully learnable parameter registered with
    the optimizer, so it receives gradients during backprop.
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # --- Primary weight parameter ---
        # Shape: (out_features, in_features) - same as nn.Linear convention
        self.weight = nn.Parameter(
            torch.empty(out_features, in_features)
        )

        # --- Gate score parameter ---
        # Same shape as weight. Initialized to a positive value so that
        # sigmoid(gate_scores) ~= 0.73 at start -> gates start mostly open.
        # This lets the network learn normally at first before pruning kicks in.
        self.gate_scores = nn.Parameter(
            torch.ones(out_features, in_features)
        )

        # --- Optional bias ---
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter('bias', None)

        # Initialize weights with Kaiming uniform (matches nn.Linear default)
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass:
          1. Compute gates = sigmoid(gate_scores)         -> values in (0, 1)
          2. Compute pruned_weights = weight * gates      -> element-wise
          3. Apply linear transform: x @ pruned_weights.T + bias
        
        Gradients flow through both `weight` and `gate_scores` automatically
        because all operations (sigmoid, multiply, F.linear) are differentiable
        and tracked by PyTorch autograd.
        """
        gates = torch.sigmoid(self.gate_scores)
        pruned_weights = self.weight * gates
        return F.linear(x, pruned_weights, self.bias)

    def get_gates(self) -> torch.Tensor:
        """Returns detached gate values for analysis and reporting."""
        return torch.sigmoid(self.gate_scores).detach()

    def sparsity_loss(self) -> torch.Tensor:
        """
        L1 norm of this layer's gate values.
        Returns a scalar tensor contributing to the total sparsity loss.
        """
        return torch.sigmoid(self.gate_scores).sum()

    def get_sparsity_ratio(self, threshold: float = 1e-2) -> float:
        """Returns fraction of gates below threshold (effectively pruned)."""
        gates = self.get_gates()
        return (gates < threshold).float().mean().item()

    def extra_repr(self) -> str:
        return (f'in_features={self.in_features}, '
                f'out_features={self.out_features}, '
                f'bias={self.bias is not None}')
```

### Gradient Flow Verification

The gradient chain for `gate_scores`:

```
dL/ds_ij = dL/dy_j x dy_j/d(pruned_w_ij) x d(pruned_w_ij)/d(gate_ij) x d(gate_ij)/d(s_ij)
         = dL/dy_j x x_i x w_ij x sigmoid'(s_ij)
```

Where `sigmoid'(s) = sigmoid(s) x (1 - sigmoid(s))`.

The gradient chain for `weight`:

```
dL/dw_ij = dL/dy_j x dy_j/d(pruned_w_ij) x d(pruned_w_ij)/d(w_ij)
          = dL/dy_j x x_i x gate_ij
```

Both paths are valid and non-zero (for non-pruned weights), confirming correct gradient flow.

---

## 6. Sparsity Loss Formulation — Mathematical Grounding

### Why L1 Encourages Exact Zeros

Consider minimizing `f(g) = L_CE + lambda*|g|` with respect to gate value `g`.

The gradient is: `df/dg = dL_CE/dg + lambda * sign(g)`

If `|dL_CE/dg| < lambda`, the optimizer's only recourse is to drive `g = 0` — the subgradient at 0 allows this as a valid minimum. This is the "soft thresholding" effect of L1.

With L2 penalty (`lambda*g^2`), gradient = `2*lambda*g`, which -> 0 as g -> 0. This means L2 only shrinks values but rarely reaches exactly 0.

**Key insight:** L1 creates a flat "dead zone" gradient at zero, which is exactly why it promotes exact sparsity.

### Computing Sparsity Loss Efficiently

```python
def compute_sparsity_loss(model: nn.Module) -> torch.Tensor:
    """
    Collect L1 gate penalties from all PrunableLinear layers.
    Uses torch.stack for a single GPU reduction operation.
    """
    losses = torch.stack([
        layer.sparsity_loss()
        for layer in model.modules()
        if isinstance(layer, PrunableLinear)
    ])
    return losses.sum()
```

### Lambda Selection Guide

| Lambda Value | Expected Effect |
|---|---|
| 0.0 | No pruning. Gates stay near 0.73 (sigmoid(1)). Baseline accuracy. |
| 1e-5 | Mild sparsity (~10-20%). Minimal accuracy drop. |
| 1e-4 | Moderate sparsity (~40-60%). Slight accuracy drop. |
| 1e-3 | Heavy sparsity (~70-85%). Noticeable accuracy drop. |
| 1e-2 | Extreme sparsity (>90%). Significant accuracy degradation. |

Use **three values** as specified: one from each of low (1e-5), medium (1e-4), high (1e-3).

---

## 7. Training Pipeline Design

### Full Training Loop Structure

```python
def train_one_epoch(model, loader, optimizer, criterion, lambda_sparse, device):
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for batch_idx, (images, labels) in enumerate(tqdm(loader, desc="Training")):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)   # Faster than zero_grad()

        # --- Forward Pass ---
        logits = model(images)

        # --- Loss Computation ---
        classification_loss = criterion(logits, labels)
        sparsity_loss = compute_sparsity_loss(model)
        total_batch_loss = classification_loss + lambda_sparse * sparsity_loss

        # --- Backward Pass ---
        total_batch_loss.backward()

        # --- Gradient Clipping (stabilizes gate score training) ---
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        # --- Optimizer Step ---
        optimizer.step()

        # --- Tracking ---
        preds = logits.argmax(dim=1)
        total_correct += (preds == labels).sum().item()
        total_samples += labels.size(0)
        total_loss += total_batch_loss.item()

    return total_loss / len(loader), total_correct / total_samples
```

### Recommended Training Configuration

| Parameter | Value | Rationale |
|---|---|---|
| Optimizer | Adam | Adaptive LR, works well with gate scores |
| Learning Rate | 3e-4 | Standard Adam LR for vision MLPs |
| Weight Decay | 1e-4 | L2 regularization on weights (not gates) |
| Epochs | 50 | Enough for gates to converge |
| LR Scheduler | CosineAnnealingLR | Smooth LR decay, avoids abrupt drops |
| Batch Size | 256 | Stable gradient estimates |
| Gradient Clip | 1.0 | Prevents gate score explosion |

### Weight Decay — Critical Note

Apply `weight_decay` only to weights, NOT to gate scores. L1 sparsity loss already regularizes gates; applying L2 decay on top creates conflicting signals.

```python
# Separate parameter groups
weight_params = [p for n, p in model.named_parameters() if 'gate_scores' not in n]
gate_params   = [p for n, p in model.named_parameters() if 'gate_scores' in n]

optimizer = torch.optim.Adam([
    {'params': weight_params, 'weight_decay': 1e-4},
    {'params': gate_params,   'weight_decay': 0.0}   # No L2 on gates
], lr=3e-4)
```

---

## 8. Evaluation & Output Methods

### 8.1 Sparsity Level Calculation

```python
def compute_model_sparsity(model: nn.Module, threshold: float = 1e-2) -> dict:
    """Returns per-layer and overall sparsity statistics."""
    results = {}
    total_pruned = 0
    total_weights = 0

    for name, module in model.named_modules():
        if isinstance(module, PrunableLinear):
            gates = module.get_gates()
            pruned = (gates < threshold).sum().item()
            total = gates.numel()
            results[name] = {
                'pruned': pruned,
                'total': total,
                'sparsity_pct': 100.0 * pruned / total,
                'mean_gate': gates.mean().item()
            }
            total_pruned += pruned
            total_weights += total

    results['overall'] = {
        'pruned': total_pruned,
        'total': total_weights,
        'sparsity_pct': 100.0 * total_pruned / total_weights
    }
    return results
```

### 8.2 Gate Distribution Plot

```python
def plot_gate_distribution(model: nn.Module, lambda_val: float, save_path: str):
    """
    Plots the distribution of all gate values across the model.
    A successful pruning shows bimodal distribution:
      - Large spike at 0 (pruned weights)
      - Cluster near 0.5-1.0 (active weights)
    """
    all_gates = []
    for module in model.modules():
        if isinstance(module, PrunableLinear):
            gates = module.get_gates().cpu().numpy().flatten()
            all_gates.append(gates)

    all_gates = np.concatenate(all_gates)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].hist(all_gates, bins=100, color='steelblue', edgecolor='none', alpha=0.8)
    axes[0].set_title(f'Gate Distribution (lambda={lambda_val})', fontsize=14)
    axes[0].set_xlabel('Gate Value (sigmoid output)')
    axes[0].set_ylabel('Count')
    axes[0].axvline(x=0.01, color='red', linestyle='--', label='Pruning threshold (0.01)')
    axes[0].legend()

    near_zero = all_gates[all_gates < 0.1]
    axes[1].hist(near_zero, bins=50, color='salmon', edgecolor='none', alpha=0.8)
    axes[1].set_title(f'Zoomed: Gates < 0.1 (lambda={lambda_val})', fontsize=14)
    axes[1].set_xlabel('Gate Value')
    axes[1].set_ylabel('Count')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
```

### 8.3 Results Table Output

```python
import pandas as pd
from tabulate import tabulate

def print_results_table(results: list):
    df = pd.DataFrame(results)
    df.columns = ['Lambda', 'Test Accuracy (%)', 'Sparsity Level (%)']
    print("\n" + "="*55)
    print("         LAMBDA vs ACCURACY vs SPARSITY RESULTS")
    print("="*55)
    print(tabulate(df, headers='keys', tablefmt='grid', floatfmt='.2f', showindex=False))
```

---

## 9. Hyperparameter Strategy

### Lambda Sweep Protocol

Run three independent experiments (one per lambda). For each:
1. Reset model weights and gate scores to initialization.
2. Train for the same number of epochs.
3. Record final test accuracy and sparsity level.
4. Save gate distribution plot.

```python
LAMBDAS = [1e-5, 1e-4, 1e-3]   # Low, Medium, High

all_results = []
for lam in LAMBDAS:
    model = SelfPruningMLP().to(device)
    optimizer = build_optimizer(model)
    scheduler = build_scheduler(optimizer)

    history = run_training(model, train_loader, val_loader,
                           optimizer, scheduler, criterion,
                           lam, num_epochs=50)

    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    sparsity = compute_model_sparsity(model)['overall']['sparsity_pct']

    all_results.append({
        'lambda': lam,
        'test_accuracy': test_acc * 100,
        'sparsity_pct': sparsity
    })
```

---

## 10. Algorithm Efficiency & Optimization

### Memory Efficiency

| Technique | Implementation | Benefit |
|---|---|---|
| `set_to_none=True` in `zero_grad` | Optimizer step | Avoids zero-filled grad tensors |
| `non_blocking=True` in `.to(device)` | DataLoader->GPU | Overlaps CPU->GPU transfer |
| `pin_memory=True` in DataLoader | DataLoader | Faster pageable->pinned memory |
| `@torch.no_grad()` in eval | Evaluation function | 50% less memory, faster |
| `torch.inference_mode()` | Pure inference | Even faster than no_grad |

### Compute Efficiency

```python
# PyTorch 2.x compile for 20-40% speedup (Linux/macOS)
model = torch.compile(model)
```

### Efficient Sparsity Collection

```python
# SLOW: individual .item() calls inside loop
losses = [layer.sparsity_loss() for layer in model.modules() if isinstance(layer, PrunableLinear)]
total = sum(losses)

# FAST: single GPU reduction via torch.stack
losses = torch.stack([
    layer.sparsity_loss()
    for layer in model.modules()
    if isinstance(layer, PrunableLinear)
])
total = losses.sum()
```

### Avoiding Double Sigmoid Computation

```python
def forward(self, x):
    self._cached_gates = torch.sigmoid(self.gate_scores)  # Cache
    pruned_weights = self.weight * self._cached_gates
    return F.linear(x, pruned_weights, self.bias)

def sparsity_loss(self):
    # Reuse cache if available (forward was just called this step)
    if hasattr(self, '_cached_gates') and self._cached_gates is not None:
        return self._cached_gates.sum()
    return torch.sigmoid(self.gate_scores).sum()
```

---

## 11. Testing Strategy

### Unit Tests for PrunableLinear

```python
import torch
import unittest

class TestPrunableLinear(unittest.TestCase):

    def setUp(self):
        self.layer = PrunableLinear(10, 5)
        self.x = torch.randn(4, 10)

    def test_output_shape(self):
        """Output shape must match (batch, out_features)."""
        out = self.layer(self.x)
        self.assertEqual(out.shape, (4, 5))

    def test_gate_range(self):
        """Gates must be strictly in (0, 1) - sigmoid property."""
        gates = self.layer.get_gates()
        self.assertTrue((gates > 0).all())
        self.assertTrue((gates < 1).all())

    def test_gradient_flows_to_weight(self):
        """Gradient must reach self.weight after backward."""
        out = self.layer(self.x)
        out.sum().backward()
        self.assertIsNotNone(self.layer.weight.grad)
        self.assertFalse(self.layer.weight.grad.abs().sum() == 0)

    def test_gradient_flows_to_gate_scores(self):
        """Gradient must reach self.gate_scores after backward."""
        out = self.layer(self.x)
        out.sum().backward()
        self.assertIsNotNone(self.layer.gate_scores.grad)
        self.assertFalse(self.layer.gate_scores.grad.abs().sum() == 0)

    def test_zero_gate_zeroes_contribution(self):
        """If gate_scores -> -inf, pruned_weights -> 0."""
        with torch.no_grad():
            self.layer.gate_scores.fill_(-1e9)
            self.layer.bias.fill_(0.0)
        out = self.layer(self.x)
        self.assertTrue(out.abs().max().item() < 1e-5)

    def test_sparsity_loss_positive(self):
        """Sparsity loss must be positive (gates are always > 0)."""
        loss = self.layer.sparsity_loss()
        self.assertGreater(loss.item(), 0)

    def test_parameters_registered(self):
        """Both weight and gate_scores must appear in named_parameters."""
        param_names = [n for n, _ in self.layer.named_parameters()]
        self.assertIn('weight', param_names)
        self.assertIn('gate_scores', param_names)

    def test_gate_count_matches_weight_shape(self):
        """gate_scores shape must equal weight shape."""
        self.assertEqual(self.layer.gate_scores.shape, self.layer.weight.shape)

if __name__ == '__main__':
    unittest.main()
```

### Integration Tests

```python
def test_full_forward_backward_pass():
    """End-to-end: model computes loss, backward runs without errors."""
    model = SelfPruningMLP()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    x = torch.randn(8, 3, 32, 32)
    y = torch.randint(0, 10, (8,))

    logits = model(x)
    ce_loss = criterion(logits, y)
    sp_loss = compute_sparsity_loss(model)
    total = ce_loss + 1e-4 * sp_loss

    total.backward()
    optimizer.step()
    # No exception = pass

def test_sparsity_increases_with_higher_lambda():
    """Smoke test: 5 epochs, higher lambda -> more sparsity."""
    # Train two models for 5 epochs with lambda=1e-5 vs lambda=1e-3
    # Assert sparsity(high_lambda) > sparsity(low_lambda)
    pass
```

### Running Tests

```bash
python -m pytest tests/ -v --tb=short
```

---

## 12. Code Structure & File Layout

```
self_pruning_nn/
|
+-- solution.py                    <- MAIN SUBMISSION (all-in-one script)
+-- requirements.txt               <- pip dependencies
+-- README.md                      <- Quick-start guide
+-- report.md                      <- Final analysis report
|
+-- src/                           <- Modular version (optional)
|   +-- layers.py                  <- PrunableLinear class
|   +-- model.py                   <- SelfPruningMLP class
|   +-- losses.py                  <- compute_sparsity_loss()
|   +-- train.py                   <- Training and evaluation loops
|   +-- data.py                    <- CIFAR-10 DataLoaders
|   +-- evaluate.py                <- Sparsity metrics and reporting
|   +-- visualize.py               <- All matplotlib plotting functions
|
+-- tests/
|   +-- test_prunable_linear.py    <- Unit tests for PrunableLinear
|   +-- test_integration.py        <- Full integration tests
|
+-- outputs/
    +-- gates_lambda_1e-5.png
    +-- gates_lambda_1e-4.png
    +-- gates_lambda_1e-3.png
    +-- history_lambda_1e-5.png
    +-- history_lambda_1e-4.png
    +-- history_lambda_1e-3.png
    +-- model_lambda_1e-5.pth
    +-- model_lambda_1e-4.pth
    +-- model_lambda_1e-3.pth
    +-- results_summary.csv
```

---

## 13. Complete Annotated Implementation

```python
"""
solution.py  |  Self-Pruning Neural Network for CIFAR-10
=========================================================
Implements learnable gate parameters on every weight connection.
Gates are driven to zero by an L1 sparsity regularization term.

Run:  python solution.py
Deps: pip install torch torchvision numpy matplotlib tqdm pandas tabulate
"""

import math
import os
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from tabulate import tabulate
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
import torchvision
import torchvision.transforms as transforms

# ── DEVICE ──────────────────────────────────────────────
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"[Device] Using: {device}")
os.makedirs('outputs', exist_ok=True)


# ── PART 1: PRUNABLE LINEAR LAYER ───────────────────────
class PrunableLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        # Gate scores init to 1.0 so sigmoid(1) ~= 0.73 (mostly open at start)
        self.gate_scores = nn.Parameter(torch.ones(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter('bias', None)
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gates = torch.sigmoid(self.gate_scores)       # (out, in)
        pruned_weights = self.weight * gates           # element-wise
        return F.linear(x, pruned_weights, self.bias) # x @ W.T + b

    def get_gates(self) -> torch.Tensor:
        return torch.sigmoid(self.gate_scores).detach()

    def sparsity_loss(self) -> torch.Tensor:
        return torch.sigmoid(self.gate_scores).sum()

    def get_sparsity_ratio(self, threshold: float = 1e-2) -> float:
        return (self.get_gates() < threshold).float().mean().item()

    def extra_repr(self) -> str:
        return f'in_features={self.in_features}, out_features={self.out_features}'


# ── NETWORK DEFINITION ──────────────────────────────────
class SelfPruningMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            PrunableLinear(3072, 1024), nn.BatchNorm1d(1024), nn.ReLU(inplace=True), nn.Dropout(0.3),
            PrunableLinear(1024, 512),  nn.BatchNorm1d(512),  nn.ReLU(inplace=True), nn.Dropout(0.3),
            PrunableLinear(512, 256),   nn.BatchNorm1d(256),  nn.ReLU(inplace=True),
            PrunableLinear(256, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


# ── PART 2: SPARSITY LOSS ───────────────────────────────
def compute_sparsity_loss(model: nn.Module) -> torch.Tensor:
    losses = torch.stack([
        m.sparsity_loss() for m in model.modules()
        if isinstance(m, PrunableLinear)
    ])
    return losses.sum()


# ── DATA PIPELINE ───────────────────────────────────────
def get_dataloaders(batch_size: int = 256, val_split: float = 0.1):
    MEAN, STD = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)
    train_tf = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ColorJitter(0.2, 0.2, 0.2),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    test_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

    full = torchvision.datasets.CIFAR10('./data', train=True, download=True, transform=train_tf)
    test = torchvision.datasets.CIFAR10('./data', train=False, download=True, transform=test_tf)

    val_n = int(len(full) * val_split)
    train_set, val_set = random_split(full, [len(full)-val_n, val_n],
                                       generator=torch.Generator().manual_seed(42))

    kw = dict(batch_size=batch_size, num_workers=2, pin_memory=True, drop_last=True)
    return (DataLoader(train_set, shuffle=True, **kw),
            DataLoader(val_set, shuffle=False, **kw),
            DataLoader(test, shuffle=False, **kw))


# ── TRAIN / EVAL LOOPS ──────────────────────────────────
def train_one_epoch(model, loader, optimizer, criterion, lam):
    model.train()
    total_loss, correct, n = 0.0, 0, 0
    for imgs, lbls in tqdm(loader, leave=False, desc="  Train"):
        imgs, lbls = imgs.to(device, non_blocking=True), lbls.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(imgs)
        loss = criterion(logits, lbls) + lam * compute_sparsity_loss(model)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        correct += (logits.argmax(1) == lbls).sum().item()
        n += lbls.size(0); total_loss += loss.item()
    return total_loss / len(loader), correct / n


@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    total_loss, correct, n = 0.0, 0, 0
    for imgs, lbls in loader:
        imgs, lbls = imgs.to(device, non_blocking=True), lbls.to(device, non_blocking=True)
        logits = model(imgs)
        total_loss += criterion(logits, lbls).item()
        correct += (logits.argmax(1) == lbls).sum().item()
        n += lbls.size(0)
    return total_loss / len(loader), correct / n


def compute_model_sparsity(model: nn.Module, threshold: float = 1e-2) -> float:
    total_p, total_w = 0, 0
    for m in model.modules():
        if isinstance(m, PrunableLinear):
            g = m.get_gates()
            total_p += (g < threshold).sum().item()
            total_w += g.numel()
    return 100.0 * total_p / total_w if total_w > 0 else 0.0


# ── VISUALIZATION ───────────────────────────────────────
def plot_gate_distribution(model, lam):
    all_g = np.concatenate([
        m.get_gates().cpu().numpy().flatten()
        for m in model.modules() if isinstance(m, PrunableLinear)
    ])
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].hist(all_g, bins=100, color='steelblue', alpha=0.85, edgecolor='none')
    axes[0].axvline(0.01, color='red', ls='--', label='Threshold (0.01)')
    axes[0].set_title(f'Full Gate Distribution  lambda={lam}', fontsize=13)
    axes[0].set_xlabel('Gate Value'); axes[0].set_ylabel('Count'); axes[0].legend()
    near = all_g[all_g < 0.1]
    axes[1].hist(near, bins=60, color='salmon', alpha=0.85, edgecolor='none')
    axes[1].set_title(f'Zoom: Gates < 0.1  lambda={lam}', fontsize=13)
    axes[1].set_xlabel('Gate Value'); axes[1].set_ylabel('Count')
    plt.tight_layout()
    path = f'outputs/gates_lambda_{lam}.png'
    plt.savefig(path, dpi=150, bbox_inches='tight'); plt.close()
    print(f"  [Saved] {path}")


# ── EXPERIMENT RUNNER ───────────────────────────────────
def run_experiment(lam, train_loader, val_loader, test_loader, num_epochs=50):
    model = SelfPruningMLP().to(device)
    criterion = nn.CrossEntropyLoss()

    weight_params = [p for n, p in model.named_parameters() if 'gate_scores' not in n]
    gate_params   = [p for n, p in model.named_parameters() if 'gate_scores' in n]
    optimizer = torch.optim.Adam([
        {'params': weight_params, 'weight_decay': 1e-4},
        {'params': gate_params,   'weight_decay': 0.0},
    ], lr=3e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-6)

    best_val, best_path = 0.0, f'outputs/best_model_{lam}.pth'
    for epoch in range(1, num_epochs+1):
        t0 = time.time()
        tl, ta = train_one_epoch(model, train_loader, optimizer, criterion, lam)
        vl, va = evaluate(model, val_loader, criterion)
        scheduler.step()
        if va > best_val:
            best_val = va; torch.save(model.state_dict(), best_path)
        sparsity = compute_model_sparsity(model)
        print(f"  Epoch {epoch:3d} | Train Acc: {ta*100:.2f}% | "
              f"Val Acc: {va*100:.2f}% | Sparsity: {sparsity:.1f}% | {time.time()-t0:.1f}s")

    model.load_state_dict(torch.load(best_path))
    _, test_acc = evaluate(model, test_loader, criterion)
    return model, test_acc * 100, compute_model_sparsity(model)


# ── MAIN ────────────────────────────────────────────────
if __name__ == '__main__':
    LAMBDAS = [1e-5, 1e-4, 1e-3]
    train_loader, val_loader, test_loader = get_dataloaders(256)
    rows = []

    for lam in LAMBDAS:
        print(f"\n{'='*60}\n  EXPERIMENT: lambda = {lam}\n{'='*60}")
        model, test_acc, sparsity = run_experiment(lam, train_loader, val_loader, test_loader)
        plot_gate_distribution(model, lam)
        rows.append({'Lambda': lam, 'Test Accuracy (%)': round(test_acc, 2),
                     'Sparsity Level (%)': round(sparsity, 2)})

    print("\n\n" + "="*55 + "\n           FINAL RESULTS\n" + "="*55)
    df = pd.DataFrame(rows)
    print(tabulate(df, headers='keys', tablefmt='grid', floatfmt='.4f', showindex=False))
    df.to_csv('outputs/results_summary.csv', index=False)
    print("\n[Done] All outputs in ./outputs/")
```

---

## 14. Report Template (Markdown)

```markdown
# Self-Pruning Neural Network — Results Report

## 1. Why L1 on Sigmoid Gates Encourages Sparsity

The sparsity regularization applies an L1 penalty (sum of absolute values) to the
gate values g_ij = sigmoid(s_ij). L1 penalties encourage exact zeros because at
g=0, the subgradient of |g| includes 0 as a valid solution — meaning the optimizer
can "rest" at zero once the classification gradient is smaller than lambda. In
contrast, L2 (g^2) has gradient 2g which only asymptotically approaches zero and
never quite reaches it.

When |dL_CE/dg_ij| < lambda, the net force on the gate score drives s_ij toward
-infinity, collapsing sigmoid(s_ij) -> 0 and effectively removing that weight.

## 2. Results Table

| Lambda  | Test Accuracy (%) | Sparsity Level (%) |
|---------|-------------------|--------------------|
| 1e-5    |      XX.XX        |       XX.XX        |
| 1e-4    |      XX.XX        |       XX.XX        |
| 1e-3    |      XX.XX        |       XX.XX        |

## 3. Analysis

- **Low lambda (1e-5):** Minimal regularization, network retains most weights,
  accuracy closest to an unregularized baseline.
- **Medium lambda (1e-4):** Clear sparsity emerges (~40-60%), with minimal
  accuracy cost. This is typically the "sweet spot."
- **High lambda (1e-3):** Aggressive pruning (>70%), notable accuracy drop as
  some important connections are also removed.

## 4. Gate Distribution Plot

(Insert gates_lambda_1e-4.png here — the best model)

The bimodal distribution — large spike at gate ~= 0 and a separate cluster near
0.5-1.0 — confirms that the network has successfully learned to prune itself.
```

---

*Documentation v1.0 | Self-Pruning Neural Network | Tredence Analytics*
