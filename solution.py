"""
solution.py  |  Self-Pruning Neural Network for CIFAR-10
=========================================================
Implements learnable gate parameters on every weight connection.
Gates are driven to zero by an L1 sparsity regularization term,
enabling the network to prune itself during training.

Run:  python solution.py
Deps: pip install torch torchvision numpy matplotlib tqdm pandas tabulate

Author: Tredence Analytics - Dynamic Weight Pruning via Learnable Gates
"""

import math
import os
import time
import numpy as np

import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for saving plots
import matplotlib.pyplot as plt

import pandas as pd
from tabulate import tabulate
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split


# ===========================================================
# DEVICE CONFIGURATION
# ===========================================================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"[Device] Using: {device}")
os.makedirs('outputs', exist_ok=True)


# ===========================================================
# PART 1: PRUNABLE LINEAR LAYER
# ===========================================================
class PrunableLinear(nn.Module):
    """
    A drop-in replacement for nn.Linear that learns gate parameters
    alongside its weights. Each weight w_ij has a paired scalar gate score
    s_ij. The effective weight is: w_ij * sigmoid(s_ij).

    The gate_scores tensor is a fully learnable parameter registered with
    the optimizer, so it receives gradients during backprop.

    Key design decisions:
        - gate_scores initialized to 1.0 so sigmoid(1) ~ 0.73 -> gates start
          mostly open, allowing the network to learn normally at first.
        - Weights initialized with Kaiming uniform (matches nn.Linear default).
        - Gates are cached during forward pass to avoid recomputing sigmoid
          when computing sparsity loss in the same step.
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
        # Same shape as weight. Initialized to 1.0 so sigmoid(1) ~ 0.73
        # (mostly open at start), letting the network learn before pruning.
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

        # Cache for gate values (avoid double sigmoid computation)
        self._cached_gates = None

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
        # Cache gates for reuse in sparsity_loss() within same step
        self._cached_gates = torch.sigmoid(self.gate_scores)
        pruned_weights = self.weight * self._cached_gates
        return F.linear(x, pruned_weights, self.bias)

    def get_gates(self) -> torch.Tensor:
        """Returns detached gate values for analysis and reporting."""
        return torch.sigmoid(self.gate_scores).detach()

    def sparsity_loss(self) -> torch.Tensor:
        """
        L1 norm of this layer's gate values.
        Returns a scalar tensor contributing to the total sparsity loss.

        Reuses cached gates from forward pass if available to avoid
        recomputing sigmoid.
        """
        if self._cached_gates is not None:
            return self._cached_gates.sum()
        return torch.sigmoid(self.gate_scores).sum()

    def get_sparsity_ratio(self, threshold: float = 1e-2) -> float:
        """Returns fraction of gates below threshold (effectively pruned)."""
        gates = self.get_gates()
        return (gates < threshold).float().mean().item()

    def extra_repr(self) -> str:
        return (f'in_features={self.in_features}, '
                f'out_features={self.out_features}, '
                f'bias={self.bias is not None}')


# ===========================================================
# NETWORK DEFINITION
# ===========================================================
class SelfPruningMLP(nn.Module):
    """
    Feed-forward MLP for CIFAR-10 using PrunableLinear layers.

    Architecture:
        Flatten(3x32x32 -> 3072)
        -> PrunableLinear(3072 -> 1024) + BN + ReLU + Dropout(0.3)
        -> PrunableLinear(1024 -> 512)  + BN + ReLU + Dropout(0.3)
        -> PrunableLinear(512  -> 256)  + BN + ReLU
        -> PrunableLinear(256  -> 10)   (output logits)

    Why a flat MLP over CIFAR-10?
        The task tests the PrunableLinear mechanism, not best CIFAR accuracy.
        A deep MLP gives millions of gates to demonstrate sparsity meaningfully
        while staying architecturally simple and interpretable.
    """

    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            # Layer 1: 3072 -> 1024
            PrunableLinear(3072, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            # Layer 2: 1024 -> 512
            PrunableLinear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            # Layer 3: 512 -> 256
            PrunableLinear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            # Layer 4 (output): 256 -> 10
            PrunableLinear(256, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


# ===========================================================
# PART 2: SPARSITY LOSS
# ===========================================================
def compute_sparsity_loss(model: nn.Module) -> torch.Tensor:
    """
    Collect L1 gate penalties from all PrunableLinear layers.
    Uses torch.stack for a single GPU reduction operation (efficient).

    The L1 norm (sum of gate values) is applied because:
    - L1 creates a constant gradient magnitude that drives values to exact zero
    - Unlike L2 which only shrinks values asymptotically
    - Since gates = sigmoid(scores) are always positive, |g| = g
    """
    losses = torch.stack([
        m.sparsity_loss()
        for m in model.modules()
        if isinstance(m, PrunableLinear)
    ])
    return losses.sum()


# ===========================================================
# DATA PIPELINE
# ===========================================================
def get_dataloaders(batch_size: int = 256, val_split: float = 0.1):
    """
    Loads CIFAR-10 with proper preprocessing.

    Training transforms include data augmentation (random flip, crop, color jitter)
    to improve generalization.

    Test transforms are deterministic (no augmentation) for reproducible evaluation.

    Normalization values are per-channel mean and std computed over the
    entire CIFAR-10 training set.
    """
    MEAN = (0.4914, 0.4822, 0.4465)
    STD = (0.2470, 0.2435, 0.2616)

    import torchvision
    import torchvision.transforms as transforms
    train_tf = transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomCrop(32, padding=4),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    # Download CIFAR-10 into ./data directory
    full_train = torchvision.datasets.CIFAR10(
        './data', train=True, download=True, transform=train_tf
    )
    test_set = torchvision.datasets.CIFAR10(
        './data', train=False, download=True, transform=test_tf
    )

    # Split training into train + validation
    val_n = int(len(full_train) * val_split)
    train_set, val_set = random_split(
        full_train,
        [len(full_train) - val_n, val_n],
        generator=torch.Generator().manual_seed(42)
    )

    # num_workers=0 on Windows to avoid multiprocessing issues
    kw = dict(
        batch_size=batch_size,
        num_workers=0,       # Set to 0 for Windows compatibility
        pin_memory=True,
        drop_last=True
    )

    train_loader = DataLoader(train_set, shuffle=True, **kw)
    val_loader = DataLoader(val_set, shuffle=False, **kw)
    test_loader = DataLoader(test_set, shuffle=False, **kw)

    print(f"[Data] Train: {len(train_set)}, Val: {len(val_set)}, Test: {len(test_set)}")
    return train_loader, val_loader, test_loader


# ===========================================================
# TRAINING AND EVALUATION LOOPS
# ===========================================================
def train_one_epoch(model, loader, optimizer, criterion, lam):
    """
    Trains the model for one epoch.

    The total loss is:
        L_total = CrossEntropyLoss + lambda * SparsityLoss

    Where SparsityLoss = sum of all gate values (L1 norm) across all
    PrunableLinear layers, encouraging gates to collapse to zero.
    """
    model.train()
    total_loss, correct, n = 0.0, 0, 0

    for imgs, lbls in tqdm(loader, leave=False, desc="  Train"):
        imgs = imgs.to(device, non_blocking=True)
        lbls = lbls.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)  # Faster than zero_grad()

        # Forward pass
        logits = model(imgs)

        # Combined loss: classification + sparsity regularization
        classification_loss = criterion(logits, lbls)
        sparsity_loss = compute_sparsity_loss(model)
        loss = classification_loss + lam * sparsity_loss

        # Backward pass
        loss.backward()

        # Gradient clipping (stabilizes gate score training)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)

        # Optimizer step
        optimizer.step()

        # Tracking metrics
        correct += (logits.argmax(dim=1) == lbls).sum().item()
        n += lbls.size(0)
        total_loss += loss.item()

    return total_loss / len(loader), correct / n


@torch.no_grad()
def evaluate(model, loader, criterion):
    """
    Evaluates the model on a dataset (validation or test).
    Uses @torch.no_grad() for memory efficiency and speed.
    """
    model.eval()
    total_loss, correct, n = 0.0, 0, 0

    for imgs, lbls in loader:
        imgs = imgs.to(device, non_blocking=True)
        lbls = lbls.to(device, non_blocking=True)
        logits = model(imgs)
        total_loss += criterion(logits, lbls).item()
        correct += (logits.argmax(dim=1) == lbls).sum().item()
        n += lbls.size(0)

    return total_loss / len(loader), correct / n


# ===========================================================
# SPARSITY METRICS
# ===========================================================
def compute_model_sparsity(model: nn.Module, threshold: float = 1e-2) -> dict:
    """
    Returns per-layer and overall sparsity statistics.

    A gate below the threshold is considered "pruned" -- its contribution
    to the output is negligible.
    """
    results = {}
    total_pruned = 0
    total_weights = 0

    for name, module in model.named_modules():
        if isinstance(module, PrunableLinear):
            gates = module.get_gates()
            pruned = (gates < threshold).sum().item()
            total = gates.numel()
            results[name] = {
                'pruned': int(pruned),
                'total': total,
                'sparsity_pct': 100.0 * pruned / total,
                'mean_gate': gates.mean().item(),
                'min_gate': gates.min().item(),
                'max_gate': gates.max().item(),
            }
            total_pruned += pruned
            total_weights += total

    overall_sparsity = 100.0 * total_pruned / total_weights if total_weights > 0 else 0.0
    results['overall'] = {
        'pruned': int(total_pruned),
        'total': total_weights,
        'sparsity_pct': overall_sparsity
    }
    return results


def get_overall_sparsity(model: nn.Module, threshold: float = 1e-2) -> float:
    """Convenience function: returns overall sparsity percentage."""
    return compute_model_sparsity(model, threshold)['overall']['sparsity_pct']


# ===========================================================
# VISUALIZATION
# ===========================================================
def plot_gate_distribution(model, lam, save_dir='outputs'):
    """
    Plots the distribution of all gate values across the model.
    A successful pruning shows bimodal distribution:
        - Large spike at 0 (pruned weights)
        - Cluster near 0.5-1.0 (active weights)
    """
    all_gates = np.concatenate([
        m.get_gates().cpu().numpy().flatten()
        for m in model.modules()
        if isinstance(m, PrunableLinear)
    ])

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Full distribution
    axes[0].hist(all_gates, bins=100, color='steelblue', alpha=0.85, edgecolor='none')
    axes[0].axvline(x=0.01, color='red', linestyle='--', linewidth=1.5,
                    label='Pruning threshold (0.01)')
    axes[0].set_title(f'Full Gate Distribution (lambda = {lam})', fontsize=14)
    axes[0].set_xlabel('Gate Value (sigmoid output)', fontsize=11)
    axes[0].set_ylabel('Count', fontsize=11)
    axes[0].legend(fontsize=10)

    # Zoomed view: gates < 0.1
    near_zero = all_gates[all_gates < 0.1]
    if len(near_zero) > 0:
        axes[1].hist(near_zero, bins=60, color='salmon', alpha=0.85, edgecolor='none')
    axes[1].set_title(f'Zoomed: Gates < 0.1 (lambda = {lam})', fontsize=14)
    axes[1].set_xlabel('Gate Value', fontsize=11)
    axes[1].set_ylabel('Count', fontsize=11)

    plt.tight_layout()
    path = os.path.join(save_dir, f'gates_lambda_{lam}.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [Saved] {path}")


def plot_training_history(history, lam, save_dir='outputs'):
    """
    Plots training curves: loss, accuracy, and sparsity over epochs.
    """
    epochs = range(1, len(history['train_loss']) + 1)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Loss curves
    axes[0].plot(epochs, history['train_loss'], label='Train Loss', color='steelblue')
    axes[0].plot(epochs, history['val_loss'], label='Val Loss', color='coral')
    axes[0].set_title(f'Loss Curves (lambda = {lam})', fontsize=14)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # Accuracy curves
    axes[1].plot(epochs, [a * 100 for a in history['train_acc']], label='Train Acc', color='steelblue')
    axes[1].plot(epochs, [a * 100 for a in history['val_acc']], label='Val Acc', color='coral')
    axes[1].set_title(f'Accuracy Curves (lambda = {lam})', fontsize=14)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy (%)')
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    # Sparsity curve
    axes[2].plot(epochs, history['sparsity'], label='Sparsity', color='seagreen')
    axes[2].set_title(f'Sparsity Over Training (lambda = {lam})', fontsize=14)
    axes[2].set_xlabel('Epoch')
    axes[2].set_ylabel('Sparsity (%)')
    axes[2].legend()
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    path = os.path.join(save_dir, f'history_lambda_{lam}.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [Saved] {path}")


# ===========================================================
# EXPERIMENT RUNNER
# ===========================================================
def run_experiment(lam, train_loader, val_loader, test_loader, num_epochs=50):
    """
    Runs a complete training experiment for a given lambda value.

    Steps:
        1. Initialize fresh model, optimizer, scheduler
        2. Train for num_epochs with combined loss
        3. Track best validation accuracy and save model
        4. Load best model and evaluate on test set
        5. Return model, test accuracy, sparsity, and training history
    """
    print(f"\n  Initializing model for lambda = {lam}...")
    model = SelfPruningMLP().to(device)
    criterion = nn.CrossEntropyLoss()

    # Separate parameter groups: apply weight decay only to weights, not gates
    # L1 sparsity loss already regularizes gates; L2 decay on top creates conflicts
    weight_params = [p for n, p in model.named_parameters() if 'gate_scores' not in n]
    gate_params = [p for n, p in model.named_parameters() if 'gate_scores' in n]

    optimizer = torch.optim.Adam([
        {'params': weight_params, 'weight_decay': 1e-4},
        {'params': gate_params, 'weight_decay': 0.0},  # No L2 on gates
    ], lr=3e-4)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=num_epochs, eta_min=1e-6
    )

    # Count total parameters
    total_params = sum(p.numel() for p in model.parameters())
    gate_params_count = sum(
        m.gate_scores.numel() for m in model.modules() if isinstance(m, PrunableLinear)
    )
    print(f"  Total parameters: {total_params:,}")
    print(f"  Gate parameters:  {gate_params_count:,}")
    print(f"  Weight parameters: {total_params - gate_params_count:,}")

    # Training history
    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': [],
        'sparsity': []
    }

    best_val_acc = 0.0
    best_model_path = os.path.join('outputs', f'best_model_{lam}.pth')

    for epoch in range(1, num_epochs + 1):
        t0 = time.time()

        # Train
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, lam
        )

        # Validate
        val_loss, val_acc = evaluate(model, val_loader, criterion)

        # Step LR scheduler
        scheduler.step()

        # Compute sparsity
        sparsity = get_overall_sparsity(model)

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), best_model_path)

        # Record history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['sparsity'].append(sparsity)

        elapsed = time.time() - t0
        print(f"  Epoch {epoch:3d}/{num_epochs} | "
              f"Train: {train_acc * 100:.2f}% | "
              f"Val: {val_acc * 100:.2f}% | "
              f"Sparsity: {sparsity:.1f}% | "
              f"LR: {scheduler.get_last_lr()[0]:.2e} | "
              f"{elapsed:.1f}s")

    # Evaluate final model on test set
    # Note: We use the FINAL model (not best-val checkpoint) for sparsity
    # because pruning intensifies in later epochs as gates collapse
    print(f"\n  Evaluating final model (best val acc was: {best_val_acc * 100:.2f}%)...")
    test_loss, test_acc = evaluate(model, test_loader, criterion)
    final_sparsity = get_overall_sparsity(model)

    # Print per-layer sparsity breakdown
    sparsity_info = compute_model_sparsity(model)
    print(f"\n  +-- Per-Layer Sparsity Breakdown (lambda = {lam}) --------")
    for name, info in sparsity_info.items():
        if name == 'overall':
            continue
        print(f"  |  {name:40s} | "
              f"Pruned: {info['pruned']:>7d}/{info['total']:<7d} | "
              f"Sparsity: {info['sparsity_pct']:6.2f}% | "
              f"Mean gate: {info['mean_gate']:.4f}")
    print(f"  +-- OVERALL: {sparsity_info['overall']['pruned']}/{sparsity_info['overall']['total']} "
          f"= {final_sparsity:.2f}% sparsity")

    print(f"\n  * Test Accuracy: {test_acc * 100:.2f}%")
    print(f"  * Final Sparsity: {final_sparsity:.2f}%")

    return model, test_acc * 100, final_sparsity, history


# ===========================================================
# MAIN ENTRY POINT
# ===========================================================
if __name__ == '__main__':
    print("\n" + "=" * 65)
    print("  SELF-PRUNING NEURAL NETWORK - CIFAR-10")
    print("  Dynamic Weight Pruning via Learnable Gates")
    print("=" * 65)

    # Lambda values: Low, Medium, High
    LAMBDAS = [1e-3, 1e-2, 5e-2]
    NUM_EPOCHS = 30

    # Load data
    train_loader, val_loader, test_loader = get_dataloaders(batch_size=256)

    # Run experiments for each lambda
    results_rows = []
    all_models = {}

    for lam in LAMBDAS:
        print(f"\n{'=' * 65}")
        print(f"  EXPERIMENT: lambda = {lam}")
        print(f"{'=' * 65}")

        model, test_acc, sparsity, history = run_experiment(
            lam, train_loader, val_loader, test_loader, num_epochs=NUM_EPOCHS
        )

        # Generate plots
        plot_gate_distribution(model, lam)
        plot_training_history(history, lam)

        # Store results
        results_rows.append({
            'Lambda': lam,
            'Test Accuracy (%)': round(test_acc, 2),
            'Sparsity Level (%)': round(sparsity, 2)
        })
        all_models[lam] = model

    # --- Final Results Summary ---
    print("\n\n" + "=" * 60)
    print("           FINAL RESULTS SUMMARY")
    print("=" * 60)
    df = pd.DataFrame(results_rows)
    print(tabulate(df, headers='keys', tablefmt='grid', floatfmt='.4f', showindex=False))

    # Save results to CSV
    df.to_csv('outputs/results_summary.csv', index=False)
    print("\n[Saved] outputs/results_summary.csv")

    # --- Generate comparative plot ---
    fig, ax1 = plt.subplots(figsize=(8, 5))
    lambdas_str = [str(l) for l in LAMBDAS]
    accuracies = [r['Test Accuracy (%)'] for r in results_rows]
    sparsities = [r['Sparsity Level (%)'] for r in results_rows]

    x = np.arange(len(lambdas_str))
    width = 0.35

    bars1 = ax1.bar(x - width / 2, accuracies, width, label='Test Accuracy (%)',
                    color='steelblue', alpha=0.85)
    ax2 = ax1.twinx()
    bars2 = ax2.bar(x + width / 2, sparsities, width, label='Sparsity Level (%)',
                    color='coral', alpha=0.85)

    ax1.set_xlabel('Lambda', fontsize=12)
    ax1.set_ylabel('Test Accuracy (%)', color='steelblue', fontsize=12)
    ax2.set_ylabel('Sparsity Level (%)', color='coral', fontsize=12)
    ax1.set_title('Accuracy vs Sparsity Trade-off', fontsize=14)
    ax1.set_xticks(x)
    ax1.set_xticklabels(lambdas_str)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper center')

    plt.tight_layout()
    plt.savefig('outputs/accuracy_vs_sparsity.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("[Saved] outputs/accuracy_vs_sparsity.png")

    print("\n" + "=" * 60)
    print("  ALL EXPERIMENTS COMPLETE")
    print("  All outputs saved to ./outputs/")
    print("=" * 60)
