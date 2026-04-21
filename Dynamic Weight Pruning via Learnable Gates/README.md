# Self-Pruning Neural Network for CIFAR-10

> **Dynamic Weight Pruning via Learnable Gates** — Tredence Analytics

## Overview

This project implements a neural network that **learns to prune itself during training**. Each weight in the network is paired with a learnable "gate" parameter that can shut off unimportant connections, creating a sparse, efficient model.

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run Unit Tests

```bash
python -m pytest tests/ -v --tb=short
```

### 3. Run Full Experiment

```bash
python solution.py
```

This will:
- Download CIFAR-10 (first run only, ~170 MB)
- Train 3 models with λ = {1e-5, 1e-4, 1e-3}
- Save results and plots to `./outputs/`

## Project Structure

```
self_pruning_nn/
├── solution.py                 ← Main submission (all-in-one script)
├── requirements.txt            ← Dependencies
├── README.md                   ← This file
├── report.md                   ← Analysis report
├── tests/
│   ├── test_prunable_linear.py ← Unit tests for PrunableLinear
│   └── test_integration.py     ← Full integration tests
└── outputs/                    ← Generated after running
    ├── gates_lambda_*.png      ← Gate distribution plots
    ├── history_lambda_*.png    ← Training curves
    ├── accuracy_vs_sparsity.png← Comparative chart
    ├── best_model_*.pth        ← Saved model weights
    └── results_summary.csv     ← Results table
```

## Key Concepts

### PrunableLinear Layer
Each weight `w_ij` is paired with a learnable gate score `s_ij`:
```
effective_weight = w_ij × sigmoid(s_ij)
```
When `sigmoid(s_ij) → 0`, the weight is effectively pruned.

### Sparsity Loss
The total loss combines classification and sparsity:
```
L_total = CrossEntropy + λ × Σ sigmoid(s_ij)
```
The L1 penalty on gates encourages exact zeros, unlike L2 which only shrinks values.

## Hardware Requirements

| Setup | Minimum | Recommended |
|-------|---------|-------------|
| RAM   | 8 GB    | 16 GB       |
| GPU   | None    | NVIDIA 4GB+ |
| Disk  | 500 MB  | 2 GB        |
