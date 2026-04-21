"""
test_integration.py  |  Integration Tests for Self-Pruning Network
===================================================================
End-to-end tests verifying:
  - Full forward-backward pass
  - Sparsity loss computation across model
  - Training loop with combined loss
  - Model sparsity measurement
  - Lambda effect on sparsity
  - Data pipeline
"""

import sys
import os
import unittest
import torch
import torch.nn as nn

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from solution import (
    PrunableLinear, SelfPruningMLP, compute_sparsity_loss,
    compute_model_sparsity, get_overall_sparsity, train_one_epoch,
    evaluate, device
)


class TestSelfPruningMLP(unittest.TestCase):
    """Integration tests for the full model."""

    def setUp(self):
        torch.manual_seed(42)
        self.model = SelfPruningMLP().to(device)
        self.criterion = nn.CrossEntropyLoss()

    def test_forward_pass_shape(self):
        """Model forward pass produces correct output shape."""
        x = torch.randn(8, 3, 32, 32).to(device)
        logits = self.model(x)
        self.assertEqual(logits.shape, (8, 10),
                         "Output should be (batch_size, 10) for CIFAR-10")

    def test_forward_pass_no_nan(self):
        """Forward pass should not produce NaN."""
        x = torch.randn(8, 3, 32, 32).to(device)
        logits = self.model(x)
        self.assertFalse(torch.isnan(logits).any().item(),
                         "Forward pass should not produce NaN")

    def test_full_forward_backward_pass(self):
        """End-to-end: model computes loss, backward runs without errors."""
        x = torch.randn(8, 3, 32, 32).to(device)
        y = torch.randint(0, 10, (8,)).to(device)

        optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-3)
        optimizer.zero_grad()

        logits = self.model(x)
        ce_loss = self.criterion(logits, y)
        sp_loss = compute_sparsity_loss(self.model)
        total = ce_loss + 1e-4 * sp_loss

        total.backward()
        optimizer.step()
        # No exception = pass

    def test_loss_decreases_with_training(self):
        """Loss should decrease after a few optimization steps."""
        x = torch.randn(16, 3, 32, 32).to(device)
        y = torch.randint(0, 10, (16,)).to(device)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-3)

        initial_loss = None
        for step in range(20):
            optimizer.zero_grad()
            logits = self.model(x)
            loss = self.criterion(logits, y)
            if step == 0:
                initial_loss = loss.item()
            loss.backward()
            optimizer.step()

        final_loss = loss.item()
        self.assertLess(final_loss, initial_loss,
                        "Loss should decrease after 20 steps")

    def test_model_has_prunable_layers(self):
        """Model should contain exactly 4 PrunableLinear layers."""
        prunable_count = sum(
            1 for m in self.model.modules() if isinstance(m, PrunableLinear)
        )
        self.assertEqual(prunable_count, 4,
                         "Model should have exactly 4 PrunableLinear layers")

    def test_model_parameter_count(self):
        """Model should have the expected number of parameters."""
        total_params = sum(p.numel() for p in self.model.parameters())
        # Approximate: 3072*1024*2 + 1024*512*2 + 512*256*2 + 256*10*2 + biases + BN
        self.assertGreater(total_params, 7_000_000,
                           "Model should have > 7M parameters")
        self.assertLess(total_params, 15_000_000,
                        "Model should have < 15M parameters")


class TestSparsityLoss(unittest.TestCase):
    """Tests for the sparsity loss computation."""

    def setUp(self):
        torch.manual_seed(42)
        self.model = SelfPruningMLP().to(device)

    def test_sparsity_loss_positive(self):
        """Total sparsity loss should be positive."""
        loss = compute_sparsity_loss(self.model)
        self.assertGreater(loss.item(), 0, "Sparsity loss should be > 0")

    def test_sparsity_loss_differentiable(self):
        """Sparsity loss should be differentiable for all gate_scores."""
        loss = compute_sparsity_loss(self.model)
        loss.backward()

        for name, param in self.model.named_parameters():
            if 'gate_scores' in name:
                self.assertIsNotNone(param.grad,
                                     f"Gradient should flow to {name}")

    def test_sparsity_loss_decreases_with_pruning(self):
        """Sparsity loss should decrease when gates are pushed to zero."""
        loss_before = compute_sparsity_loss(self.model).item()

        # Set all gate scores to very negative values
        with torch.no_grad():
            for m in self.model.modules():
                if isinstance(m, PrunableLinear):
                    m.gate_scores.fill_(-100.0)

        loss_after = compute_sparsity_loss(self.model).item()
        self.assertLess(loss_after, loss_before,
                        "Sparsity loss should decrease with negative gate scores")

    def test_combined_loss_backprop(self):
        """Combined loss (CE + λ * sparsity) should backprop correctly."""
        x = torch.randn(4, 3, 32, 32).to(device)
        y = torch.randint(0, 10, (4,)).to(device)
        criterion = nn.CrossEntropyLoss()

        for lam in [1e-5, 1e-4, 1e-3]:
            self.model.zero_grad()
            logits = self.model(x)
            total_loss = criterion(logits, y) + lam * compute_sparsity_loss(self.model)
            total_loss.backward()

            # Check all parameters got gradients
            for name, param in self.model.named_parameters():
                if param.requires_grad:
                    self.assertIsNotNone(
                        param.grad,
                        f"Gradient should flow to {name} with λ={lam}"
                    )


class TestSparsityMeasurement(unittest.TestCase):
    """Tests for sparsity ratio measurement."""

    def setUp(self):
        torch.manual_seed(42)
        self.model = SelfPruningMLP().to(device)

    def test_initial_sparsity_is_zero(self):
        """Initial sparsity should be 0% (all gates ≈ 0.73)."""
        sparsity = get_overall_sparsity(self.model)
        self.assertEqual(sparsity, 0.0,
                         "Initial sparsity should be 0%")

    def test_full_sparsity(self):
        """With all gates closed, sparsity should be 100%."""
        with torch.no_grad():
            for m in self.model.modules():
                if isinstance(m, PrunableLinear):
                    m.gate_scores.fill_(-100.0)

        sparsity = get_overall_sparsity(self.model)
        self.assertEqual(sparsity, 100.0,
                         "Sparsity should be 100% with all gates closed")

    def test_per_layer_sparsity_info(self):
        """compute_model_sparsity should return per-layer information."""
        info = compute_model_sparsity(self.model)
        self.assertIn('overall', info,
                      "Should contain 'overall' key")

        # Count layers
        layer_count = sum(1 for k in info if k != 'overall')
        self.assertEqual(layer_count, 4,
                         "Should have info for exactly 4 PrunableLinear layers")

    def test_sparsity_threshold_parameter(self):
        """Different thresholds should give different sparsity values."""
        # Set some gates to intermediate values
        with torch.no_grad():
            for m in self.model.modules():
                if isinstance(m, PrunableLinear):
                    # Set gate_scores to produce gates around 0.05
                    m.gate_scores.fill_(torch.logit(torch.tensor(0.05)).item())

        sparsity_low = get_overall_sparsity(self.model, threshold=0.01)
        sparsity_high = get_overall_sparsity(self.model, threshold=0.1)

        self.assertLessEqual(sparsity_low, sparsity_high,
                             "Higher threshold should yield equal or higher sparsity")


class TestTrainingMechanics(unittest.TestCase):
    """Tests for training loop mechanics."""

    def test_lambda_zero_no_pruning(self):
        """With λ=0, training for a few steps should not prune gates."""
        torch.manual_seed(42)
        model = SelfPruningMLP().to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

        x = torch.randn(16, 3, 32, 32).to(device)
        y = torch.randint(0, 10, (16,)).to(device)

        for _ in range(10):
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y) + 0.0 * compute_sparsity_loss(model)
            loss.backward()
            optimizer.step()

        sparsity = get_overall_sparsity(model)
        self.assertLess(sparsity, 5.0,
                        "With λ=0, very little pruning should occur")

    def test_high_lambda_increases_sparsity(self):
        """Training with high λ should push gate values lower than with λ=0."""
        torch.manual_seed(42)
        x = torch.randn(32, 3, 32, 32).to(device)
        y = torch.randint(0, 10, (32,)).to(device)
        criterion = nn.CrossEntropyLoss()

        mean_gates = {}
        # Compare mean gate values — they reliably decrease with higher lambda
        # even after few steps, unlike the hard 0.01 threshold
        for lam in [0.0, 0.1]:
            torch.manual_seed(42)
            model = SelfPruningMLP().to(device)
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

            for _ in range(50):
                optimizer.zero_grad()
                logits = model(x)
                loss = criterion(logits, y) + lam * compute_sparsity_loss(model)
                loss.backward()
                optimizer.step()

            # Compute mean gate value across all layers
            all_gates = []
            for m in model.modules():
                if isinstance(m, PrunableLinear):
                    all_gates.append(m.get_gates().cpu().flatten())
            mean_gate = torch.cat(all_gates).mean().item()
            mean_gates[lam] = mean_gate

        self.assertLess(
            mean_gates[0.1], mean_gates[0.0],
            f"High λ mean gate ({mean_gates[0.1]:.4f}) should be lower than "
            f"λ=0 mean gate ({mean_gates[0.0]:.4f})"
        )

    def test_optimizer_separate_weight_decay(self):
        """Verify that parameter groups work correctly."""
        model = SelfPruningMLP().to(device)

        weight_params = [p for n, p in model.named_parameters() if 'gate_scores' not in n]
        gate_params = [p for n, p in model.named_parameters() if 'gate_scores' in n]

        optimizer = torch.optim.Adam([
            {'params': weight_params, 'weight_decay': 1e-4},
            {'params': gate_params, 'weight_decay': 0.0},
        ], lr=3e-4)

        # All parameters should be in the optimizer
        total_opt_params = sum(len(g['params']) for g in optimizer.param_groups)
        total_model_params = len(list(model.parameters()))
        self.assertEqual(total_opt_params, total_model_params,
                         "All model parameters should be in optimizer")


class TestModelDeterminism(unittest.TestCase):
    """Tests for reproducibility."""

    def test_same_seed_same_output(self):
        """Same seed should produce same model initialization."""
        torch.manual_seed(123)
        model1 = SelfPruningMLP()
        w1 = list(model1.parameters())[0].data.clone()

        torch.manual_seed(123)
        model2 = SelfPruningMLP()
        w2 = list(model2.parameters())[0].data.clone()

        self.assertTrue(torch.equal(w1, w2),
                        "Same seed should produce same initialization")


if __name__ == '__main__':
    unittest.main(verbosity=2)
