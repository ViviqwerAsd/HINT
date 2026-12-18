"""Run the two-pass adapter against real verl batches, without a GPU."""

import importlib.util
import unittest

import numpy as np
import torch

from hint.algorithm import apply_aapo
from hint.rollout import HintRollouts


@unittest.skipUnless(
    importlib.util.find_spec("verl"), "requires the verl training environment"
)
class VerlIntegrationTests(unittest.TestCase):
    def test_retry_rebuilds_policy_inputs_and_backpropagates(self):
        from verl import DataProto
        from verl.trainer.ppo.ray_trainer import compute_advantage

        chats = np.empty(4, dtype=object)
        chats[:] = [[{"role": "user", "content": "question"}]] * 4
        uids = np.array(["a", "b", "a", "b"], dtype=object)
        prompts = DataProto.from_dict(
            tensors={"dummy_tensor": torch.zeros(4, 1)},
            non_tensors={
                "uid": uids,
                "raw_prompt": chats,
                "extra_info": np.array(
                    [{"abstract_hint": "strategy"}] * 4, dtype=object
                ),
            },
        )
        calls = []

        class Generator:
            def generate_sequences(self, requests):
                calls.append(requests)
                n = len(requests)
                retry = n == 2
                prompt = torch.tensor([[99, 7] if retry else [0, 7]] * n)
                response = torch.tensor([[3, 4] if retry else [2, 0]] * n)
                scores = (
                    [[0.0, 1.0], [0.0, 0.0]]
                    if retry
                    else [[0.0, 0.0], [1.0, 0.0], [0.0, 0.0], [0.0, 0.0]]
                )
                inputs = torch.cat([prompt, response], dim=1)
                return DataProto.from_dict(
                    tensors={
                        "prompts": prompt,
                        "responses": response,
                        "input_ids": inputs,
                        "attention_mask": inputs.ne(0).long(),
                        "response_mask": response.ne(0).long(),
                        "position_ids": (inputs.ne(0).cumsum(-1) - 1).clamp_min(0),
                        "rollout_log_probs": torch.full((n, 2), -0.1 if retry else 0.0),
                        "rm_scores": torch.tensor(scores),
                    }
                )

        output = HintRollouts(Generator()).generate_sequences(prompts)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[1].non_tensor_batch["uid"].tolist(), ["a", "a"])
        self.assertIn(
            "strategy", calls[1].non_tensor_batch["raw_prompt"][0][-1]["content"]
        )
        self.assertEqual(chats[0][-1]["content"], "question")
        batch = output.batch
        self.assertEqual(batch["input_ids"][0].tolist(), [0, 7, 3, 4])
        self.assertEqual(batch["position_ids"][0].tolist(), [0, 0, 1, 2])
        self.assertEqual(batch["input_ids"][1].tolist(), [0, 7, 2, 0])
        self.assertEqual(batch["rm_scores"].sum(-1).tolist(), [1.0, 1.0, 0.0, 0.0])
        output.non_tensor_batch["uid"] = uids
        batch["token_level_rewards"] = batch["rm_scores"]
        compute_advantage(output, adv_estimator="grpo", num_repeat=2)
        batch["old_log_probs"] = torch.zeros(4, 2)
        metrics = apply_aapo(
            batch, uids, output.non_tensor_batch["hint_guided"], 0.2, 1
        )
        self.assertGreater(metrics["hint/affinity"], 0.99)
        logp = torch.zeros(4, 2, requires_grad=True)
        loss = -(torch.exp(logp - batch["old_log_probs"]) * batch["advantages"]).sum()
        loss.backward()
        self.assertTrue(torch.isfinite(logp.grad).all())
        self.assertLess(logp.grad[0, 1].item(), 0)
        self.assertEqual(logp.grad[1, 1].item(), 0)

    def test_validation_never_uses_hints(self):
        from types import SimpleNamespace

        marker = object()
        manager = SimpleNamespace(generate_sequences=lambda prompts: marker)
        self.assertIs(
            HintRollouts(manager).generate_sequences(
                SimpleNamespace(meta_info={"validate": True})
            ),
            marker,
        )
