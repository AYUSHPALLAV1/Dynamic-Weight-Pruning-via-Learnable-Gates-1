"""
test_prunable_linear.py  |  Unit Tests for PrunableLinear Layer
================================================================
Comprehensive tests verifying:
  - Output shape correctness
  - Gate value ranges
  - Gradient flow to both weight and gate_scores
  - Pruning behavior when gates are zeroed
  - Sparsity loss properties
  - Parameter registration
  - Gate-weight shape correspondence
  - Forward pass numerical correctness
"""

import sys
import os
import unittest
import torch
import torch.nn as nn

# Add parent directory to path so we can import from solution.py
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from solution import PrunableLinear


class TestPrunableLinear(unittest.TestCase):
    """Unit tests for the PrunableLinear custom layer."""

    def setUp(self):
        """Create a fresh PrunableLinear layer and test input for each test."""
        torch.manual_seed(42)
        self.layer = PrunableLinear(10, 5)
        self.x = torch.randn(4, 10)  # batch_size=4, in_features=10

    # ──────────────────────────────────────────────────────────
    # Shape Tests
    # ──────────────────────────────────────────────────────────

    def test_output_shape(self):
        """Output shape must match (batch_size, out_features)."""
        out = self.layer(self.x)
        self.assertEqual(out.shape, (4, 5))

    def test_output_shape_single_sample(self):
        """Works with a single sample."""
        x = torch.randn(1, 10)
        out = self.layer(x)
        self.assertEqual(out.shape, (1, 5))

    def test_output_shape_large_batch(self):
        """Works with large batch sizes."""
        x = torch.randn(256, 10)
        out = self.layer(x)
        self.assertEqual(out.shape, (256, 5))

    # ──────────────────────────────────────────────────────────
    # Gate Value Tests
    # ──────────────────────────────────────────────────────────

    def test_gate_range(self):
        """Gates must be strictly in (0, 1) — sigmoid property."""
        gates = self.layer.get_gates()
        self.assertTrue(torch.all(gates > 0).item(),
                        "All gate values should be > 0")
        self.assertTrue(torch.all(gates < 1).item(),
                        "All gate values should be < 1")

    def test_initial_gate_values(self):
        """Gate scores initialized to 1.0, so sigmoid(1) ≈ 0.731."""
        gates = self.layer.get_gates()
        expected = torch.sigmoid(torch.ones(1)).item()  # ~0.7311
        self.assertAlmostEqual(gates.mean().item(), expected, places=3,
                               msg="Initial gates should be ≈ sigmoid(1) ≈ 0.731")

    def test_gate_count_matches_weight_shape(self):
        """gate_scores shape must equal weight shape."""
        self.assertEqual(
            self.layer.gate_scores.shape,
            self.layer.weight.shape,
            "gate_scores must have same shape as weight"
        )

    # ──────────────────────────────────────────────────────────
    # Gradient Flow Tests
    # ──────────────────────────────────────────────────────────

    def test_gradient_flows_to_weight(self):
        """Gradient must reach self.weight after backward."""
        out = self.layer(self.x)
        out.sum().backward()
        self.assertIsNotNone(self.layer.weight.grad,
                             "weight.grad should not be None after backward")
        self.assertFalse(
            torch.all(self.layer.weight.grad == 0).item(),
            "weight.grad should have non-zero values"
        )

    def test_gradient_flows_to_gate_scores(self):
        """Gradient must reach self.gate_scores after backward."""
        out = self.layer(self.x)
        out.sum().backward()
        self.assertIsNotNone(self.layer.gate_scores.grad,
                             "gate_scores.grad should not be None after backward")
        self.assertFalse(
            torch.all(self.layer.gate_scores.grad == 0).item(),
            "gate_scores.grad should have non-zero values"
        )

    def test_gradient_flows_to_bias(self):
        """Gradient must reach self.bias after backward."""
        out = self.layer(self.x)
        out.sum().backward()
        self.assertIsNotNone(self.layer.bias.grad,
                             "bias.grad should not be None after backward")

    def test_gradient_magnitude_reasonable(self):
        """Gradients should not contain NaN or Inf values."""
        out = self.layer(self.x)
        out.sum().backward()
        self.assertFalse(torch.isnan(self.layer.weight.grad).any().item(),
                         "weight.grad should not contain NaN")
        self.assertFalse(torch.isinf(self.layer.weight.grad).any().item(),
                         "weight.grad should not contain Inf")
        self.assertFalse(torch.isnan(self.layer.gate_scores.grad).any().item(),
                         "gate_scores.grad should not contain NaN")

    # ──────────────────────────────────────────────────────────
    # Pruning Behavior Tests
    # ──────────────────────────────────────────────────────────

    def test_zero_gate_zeroes_contribution(self):
        """If gate_scores → -inf, pruned_weights → 0, output → 0 (with bias=0)."""
        with torch.no_grad():
            self.layer.gate_scores.fill_(-1e9)
            self.layer.bias.fill_(0.0)
        out = self.layer(self.x)
        self.assertTrue(
            out.abs().max().item() < 1e-5,
            f"Output should be ~0 when all gates are closed, got max={out.abs().max().item()}"
        )

    def test_full_gate_preserves_output(self):
        """If gate_scores → +inf, gates → 1.0, output ≈ standard linear."""
        with torch.no_grad():
            self.layer.gate_scores.fill_(100.0)  # sigmoid(100) ≈ 1.0
        out_gated = self.layer(self.x)

        # Compare with standard linear output
        expected = torch.nn.functional.linear(
            self.x, self.layer.weight, self.layer.bias
        )
        self.assertTrue(
            torch.allclose(out_gated, expected, atol=1e-5),
            "With fully open gates, output should match standard linear"
        )

    def test_partial_pruning(self):
        """Partially closed gates should reduce output magnitude."""
        with torch.no_grad():
            self.layer.gate_scores.fill_(100.0)
        out_full = self.layer(self.x).detach()

        with torch.no_grad():
            self.layer.gate_scores.fill_(0.0)  # sigmoid(0) = 0.5
        out_half = self.layer(self.x).detach()

        # Output with half-open gates should generally be smaller
        self.assertLess(
            out_half.abs().mean().item(),
            out_full.abs().mean().item(),
            "Half-open gates should produce smaller output magnitude"
        )

    # ──────────────────────────────────────────────────────────
    # Sparsity Loss Tests
    # ──────────────────────────────────────────────────────────

    def test_sparsity_loss_positive(self):
        """Sparsity loss must be positive (gates are always > 0)."""
        loss = self.layer.sparsity_loss()
        self.assertGreater(loss.item(), 0,
                           "Sparsity loss should be > 0")

    def test_sparsity_loss_is_differentiable(self):
        """Sparsity loss should be differentiable w.r.t. gate_scores."""
        loss = self.layer.sparsity_loss()
        loss.backward()
        self.assertIsNotNone(self.layer.gate_scores.grad,
                             "Gradient should flow through sparsity_loss")

    def test_sparsity_loss_decreases_with_negative_scores(self):
        """Sparsity loss should decrease when gate scores become more negative."""
        loss_initial = self.layer.sparsity_loss().item()

        with torch.no_grad():
            self.layer.gate_scores.fill_(-5.0)
        loss_negative = self.layer.sparsity_loss().item()

        self.assertLess(loss_negative, loss_initial,
                        "Sparsity loss should decrease with negative gate scores")

    def test_sparsity_loss_matches_manual_computation(self):
        """Sparsity loss should equal sum of sigmoid(gate_scores)."""
        expected = torch.sigmoid(self.layer.gate_scores).sum().item()
        actual = self.layer.sparsity_loss().item()
        self.assertAlmostEqual(actual, expected, places=5,
                               msg="Sparsity loss should equal sum of gates")

    # ──────────────────────────────────────────────────────────
    # Parameter Registration Tests
    # ──────────────────────────────────────────────────────────

    def test_parameters_registered(self):
        """Both weight and gate_scores must appear in named_parameters."""
        param_names = [n for n, _ in self.layer.named_parameters()]
        self.assertIn('weight', param_names,
                      "'weight' must be a registered parameter")
        self.assertIn('gate_scores', param_names,
                      "'gate_scores' must be a registered parameter")
        self.assertIn('bias', param_names,
                      "'bias' must be a registered parameter")

    def test_total_parameter_count(self):
        """Layer should have 3 parameter tensors (weight, gate_scores, bias)."""
        params = list(self.layer.parameters())
        self.assertEqual(len(params), 3,
                         "PrunableLinear should have 3 parameters")

    def test_no_bias_mode(self):
        """Layer with bias=False should not have bias parameter."""
        layer = PrunableLinear(10, 5, bias=False)
        self.assertIsNone(layer.bias, "bias should be None when bias=False")
        params = list(layer.parameters())
        self.assertEqual(len(params), 2,
                         "Without bias, should have 2 parameters")

    # ──────────────────────────────────────────────────────────
    # Sparsity Ratio Tests
    # ──────────────────────────────────────────────────────────

    def test_sparsity_ratio_initial(self):
        """Initially, no gates are below threshold (they start at ≈ 0.73)."""
        ratio = self.layer.get_sparsity_ratio(threshold=0.01)
        self.assertEqual(ratio, 0.0,
                         "No gates should be pruned at initialization")

    def test_sparsity_ratio_fully_pruned(self):
        """All gates below threshold when scores are very negative."""
        with torch.no_grad():
            self.layer.gate_scores.fill_(-100.0)
        ratio = self.layer.get_sparsity_ratio(threshold=0.01)
        self.assertEqual(ratio, 1.0,
                         "All gates should be pruned with very negative scores")

    # ──────────────────────────────────────────────────────────
    # Numerical Correctness Tests
    # ──────────────────────────────────────────────────────────

    def test_forward_numerical_correctness(self):
        """Forward pass should produce x @ (W * gates).T + b."""
        # Run forward
        out = self.layer(self.x)

        # Manual computation
        gates = torch.sigmoid(self.layer.gate_scores)
        pruned_w = self.layer.weight * gates
        expected = self.x @ pruned_w.t() + self.layer.bias

        self.assertTrue(
            torch.allclose(out, expected, atol=1e-6),
            "Forward pass numerical result should match manual computation"
        )

    def test_deterministic_output(self):
        """Same input should produce same output (deterministic)."""
        out1 = self.layer(self.x)
        out2 = self.layer(self.x)
        self.assertTrue(torch.allclose(out1, out2),
                        "Same input should produce same output")


class TestPrunableLinearEdgeCases(unittest.TestCase):
    """Edge case tests for PrunableLinear."""

    def test_single_neuron(self):
        """Works with a 1-input, 1-output layer."""
        layer = PrunableLinear(1, 1)
        x = torch.randn(1, 1)
        out = layer(x)
        self.assertEqual(out.shape, (1, 1))

    def test_large_layer(self):
        """Works with large dimensions."""
        layer = PrunableLinear(3072, 1024)
        x = torch.randn(2, 3072)
        out = layer(x)
        self.assertEqual(out.shape, (2, 1024))

    def test_zero_input(self):
        """Zero input should produce bias-only output."""
        layer = PrunableLinear(10, 5)
        x = torch.zeros(1, 10)
        out = layer(x)
        expected = layer.bias.detach()
        self.assertTrue(
            torch.allclose(out.squeeze(), expected, atol=1e-6),
            "Zero input should produce bias-only output"
        )


if __name__ == '__main__':
    unittest.main(verbosity=2)
