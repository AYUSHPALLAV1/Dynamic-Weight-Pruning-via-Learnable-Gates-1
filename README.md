# Self-Pruning Neural Network for CIFAR-10

> **Dynamic Weight Pruning via Learnable Gates** — Tredence Analytics

## Overview

This project implements a neural network that **learns to prune itself during training**. Each weight in the network is paired with a learnable "gate" parameter (a scalar between 0 and 1). Through an L1 sparsity regularization term, the network learns to drive unimportant gates to zero — effectively pruning weak connections and creating a sparse, efficient model.

## Key Features

- **PrunableLinear Layer**: Custom `nn.Module` that replaces `nn.Linear` with a gated weight mechanism
- **L1 Sparsity Loss**: Regularization term that encourages gate values to collapse to exactly zero
- **Lambda Sweep**: Experiments across multiple λ values to demonstrate the accuracy-sparsity trade-off
- **Visualization**: Automatic generation of gate distributions, training curves, and comparison plots
- **Comprehensive Tests**: 45 unit + integration tests covering correctness, gradient flow, and pruning behavior

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run Unit Tests (Recommended First)

```bash
python -m pytest tests/ -v --tb=short
```

### 3. Run Full Experiment

```bash
python solution.py
```

This will:
- Download CIFAR-10 (~170 MB, first run only)
- Train 3 models with different λ values
- Generate plots and save results to `./outputs/`

> **Note:** Full training takes ~45-90 minutes on CPU. For faster results, use a GPU-enabled environment or reduce `NUM_EPOCHS` in `solution.py`.

## Project Structure

```
self_pruning_nn/
├── solution.py                 ← Main submission (all-in-one script)
├── report.md                   ← Analysis report with results
├── requirements.txt            ← pip dependencies
├── README.md                   ← This file
├── .gitignore                  ← Excludes data/models from Git
├── self_pruning_nn_documentation.md  ← Full technical documentation
│
├── tests/
│   ├── test_prunable_linear.py ← 27 unit tests for PrunableLinear
│   └── test_integration.py     ← 18 integration tests
│
└── outputs/                    ← Generated after running (plots only tracked)
    ├── gates_lambda_*.png      ← Gate distribution histograms
    ├── history_lambda_*.png    ← Training curves (loss, acc, sparsity)
    └── accuracy_vs_sparsity.png← Lambda comparison chart
```

## How It Works

### 1. PrunableLinear Layer
Each weight `w_ij` is paired with a learnable gate score `s_ij`:
```
effective_weight = w_ij × sigmoid(s_ij)
```
When `sigmoid(s_ij) → 0`, the weight is effectively removed from the network.

### 2. Sparsity Loss (L1 Penalty)
The total loss combines classification and sparsity:
```
L_total = CrossEntropy(y_hat, y) + λ × Σ sigmoid(s_ij)
```
The L1 penalty encourages exact zeros (unlike L2 which only shrinks values) because its constant gradient magnitude creates a "dead zone" where the optimizer rests at zero.

### 3. Architecture
```
CIFAR-10 (3×32×32) → Flatten(3072)
  → PrunableLinear(3072→1024) + BN + ReLU + Dropout
  → PrunableLinear(1024→512)  + BN + ReLU + Dropout
  → PrunableLinear(512→256)   + BN + ReLU
  → PrunableLinear(256→10)    → 10 class logits
```

## Test Results

```
tests/test_prunable_linear.py  ── 27 passed ✓
tests/test_integration.py     ── 18 passed ✓
─────────────────────────────────────────────
TOTAL                          ── 45 passed ✓
```

Tests verify: output shapes, gradient flow to weights and gates, pruning behavior, sparsity loss correctness, parameter registration, numerical accuracy, and that higher λ drives gates lower.

## Hardware Requirements

| Setup | Minimum | Recommended |
|-------|---------|-------------|
| RAM   | 8 GB    | 16 GB       |
| GPU   | None    | NVIDIA 4GB+ |
| Disk  | 500 MB  | 2 GB        |

## License

This project was created for the Tredence Analytics Self-Pruning Neural Network challenge.

## Offline layer checks

From the repository root, use a fresh Python environment with PyTorch, NumPy, matplotlib, tqdm, pandas, tabulate and pytest. Run `python -m pytest -q tests`. The layer and synthetic integration tests do not load CIFAR-10. Install a torchvision build compatible with your PyTorch installation before running `python solution.py` to train. The dataset download requires internet access.

The threshold measures small sigmoid gates. To establish actual pruning benefits, materialize zeros, re-evaluate on the same test set and measure serialized bytes and warmed latency on identical hardware.

## CPU hard-mask experiment

Install scikit-learn alongside the project dependencies and run `python hard_mask.py`. This trains one PrunableLinear on sklearn digits (80/20 stratified split, seed 42). It folds the learned sigmoid gates into the weights, checks logit equivalence, then zeros weights below the median gate. Compare held-out accuracy, exact zeros, serialized state bytes and median single-thread batch time across 31 calls. Both exported layers use dense storage. Removing gate computation can help independently of sparsity. This small experiment does not reproduce the CIFAR-10 sweep.
