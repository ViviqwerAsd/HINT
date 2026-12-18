import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from hint.algorithm import affinity, apply_aapo, rescue_indices
from hint.data import guided_prompt, records
from hint.reward import compute_score, last_boxed


class DataTests(unittest.TestCase):
    def test_zero_answer_and_no_leakage(self):
        row = list(records("examples/train.jsonl"))[3]
        self.assertEqual(row["reward_model"]["ground_truth"], "0")
        prompt = row["prompt"]
        strategy = row["extra_info"]["abstract_hint"]
        guided = guided_prompt(prompt, strategy)
        self.assertIn(strategy, guided[-1]["content"])
        self.assertNotIn(strategy, prompt[-1]["content"])

    def test_missing_hint(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "train.jsonl"
            path.write_text('{"question":"x","answer":"2"}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "abstract_hint"):
                list(records(path))

    def test_nested_answer(self):
        answer = r"Earlier \boxed{1}, now \boxed{\frac{1}{\sqrt{2}}}"
        self.assertEqual(last_boxed(answer), r"\frac{1}{\sqrt{2}}")
        self.assertEqual(compute_score("math", r"\boxed{0}", 0), 1.0)
        self.assertEqual(compute_score("math", r"\boxed{0", 0), 0.0)
        self.assertEqual(compute_score("math", r"\boxed{\frac{1}{2}}", "0.5"), 1.0)


class AlgorithmTests(unittest.TestCase):
    def test_rescue_only_all_wrong_even_after_reordering(self):
        self.assertEqual(
            rescue_indices(["a", "b", "a", "b"], torch.tensor([[0], [1], [0], [0]])),
            [0, 2],
        )
        self.assertEqual(rescue_indices(["a", "a"], torch.ones(2, 1)), [])

    def test_masked_weighted_consistency(self):
        z = torch.tensor([[-0.1, 0.1, 0.4, float("nan")]], requires_grad=True)
        eur, uc, alpha = affinity(
            z, torch.tensor([[1, -1, 2, 9]]), torch.tensor([[1, 1, 1, 0]])
        )
        self.assertAlmostEqual(eur.item(), 0.5)
        self.assertAlmostEqual(uc.item(), 0.1)
        self.assertAlmostEqual(alpha.item(), 0.5 * math.exp(-0.2 / math.log1p(0.2)))
        self.assertFalse(alpha.requires_grad)

    def test_no_signal(self):
        for z, mass in [(0.0, 0), (2.0, 1)]:
            x = torch.ones(1, 2)
            self.assertEqual(float(affinity(x * z, x * mass, x)[2]), 0.0)

    def test_guided_weight_and_behavior_only(self):
        data = {
            "old_log_probs": torch.zeros(4, 2),
            "rollout_log_probs": torch.tensor([[0.0, -1.0]] * 4),
            "advantages": torch.tensor(
                [[1.0, 1.0], [1.0, 1.0], [-1.0, -1.0], [-1.0, -1.0]]
            ),
            "response_mask": torch.ones(4, 2),
        }
        metrics = apply_aapo(data, ["a", "b", "a", "b"], np.array([0, 1, 0, 1]), 0.2, 2)
        self.assertEqual(metrics["hint/rescue_fraction"], 0.5)
        self.assertEqual(data["advantages"][:, 0].tolist(), [1.0, 0.25, -1.0, -0.25])
        self.assertEqual(data["old_log_probs"][:, 1].tolist(), [0.0, -1.0, 0.0, -1.0])


if __name__ == "__main__":
    unittest.main()
