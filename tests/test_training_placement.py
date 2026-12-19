"""Precision must be resolved before choosing a resident layer count."""

import unittest
from types import SimpleNamespace

try:
    import torch
except ImportError as exc:
    raise unittest.SkipTest(f"needs torch: {exc}")

from crowdgpt_client.hardware.placement import PlacementBudget, training_precision


class TrainingPlacement(unittest.TestCase):
    def test_cohort_precision_and_budget(self):
        native = True, torch.bfloat16
        self.assertIsNone(training_precision((False, None), "bf16"))
        self.assertEqual(training_precision(native, "any"), (True, torch.bfloat16, 2))
        self.assertEqual(training_precision(native, "fp32"), (False, None, 4))
        budget = PlacementBudget(layers=2, dim=64, hidden=128, vocab=512, block_params=65536, reserve_gb=0)
        device = SimpleNamespace(type="cuda")
        plans = []
        for target in ("bf16", "fp32"):
            _, _, width = training_precision(native, target)
            plans.append(budget.plan(device, "CUDA", 2 / 1024, 1, 32, False, 32, width, False))
        self.assertEqual(plans, [(False, 1, 32), (False, 0, 32)])
