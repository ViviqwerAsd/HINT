import tempfile
import unittest
from pathlib import Path

from evaluation.eval import load_dataset, task_config
from hint.data import records
from hint.meta_hint import teacher_prompt


class EvaluationTests(unittest.TestCase):
    def test_validation_drops_hints(self):
        items = list(records("examples/train.jsonl", validation=True))
        self.assertTrue(all(not row["extra_info"]["abstract_hint"] for row in items))
        self.assertIn("### Answer:\n0", teacher_prompt("x", "0")[-1]["content"])

    def test_eval_numeric_zero(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.jsonl"
            path.write_text(
                '{"question":"x","answer":0}\n{"problem":"y","target":"C"}',
                encoding="utf-8",
            )
            self.assertEqual(load_dataset(path), [("x", "0"), ("y", "C")])
            self.assertEqual(
                next(records(path, validation=True))["reward_model"]["ground_truth"],
                "0",
            )

    def test_metric_and_sampling(self):
        cfg = {"overrides": {"aime24": {"sampling": {"temperature": 0.3}}}}
        params, repeat = task_config("aime24", cfg)
        self.assertEqual(repeat, 32)
        self.assertEqual(params, {"temperature": 0.3, "max_tokens": 32000})
        self.assertEqual(task_config("math500", cfg)[1], 1)
