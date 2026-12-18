"""An adapter around verl's single-turn AgentLoopManager."""

import numpy as np

from hint.algorithm import rescue_indices
from hint.data import guided_prompt


class HintRollouts:
    def __init__(self, manager):
        self.manager = manager

    def generate_sequences(self, prompts):
        first = self.manager.generate_sequences(prompts)
        if prompts.meta_info.get("validate", False):
            return first
        if "rm_scores" not in first.batch:
            raise RuntimeError("HINT requires streaming rule rewards before resampling")
        ids = rescue_indices(prompts.non_tensor_batch["uid"], first.batch["rm_scores"])
        flags = np.zeros(len(prompts), dtype=bool)
        first.non_tensor_batch["hint_guided"] = flags
        if not ids:
            return first

        retry = prompts.select_idxs(ids)
        messages = np.empty(len(ids), dtype=object)
        for i, (chat, extra) in enumerate(
            zip(
                retry.non_tensor_batch["raw_prompt"],
                retry.non_tensor_batch["extra_info"],
                strict=True,
            )
        ):
            messages[i] = guided_prompt(chat, extra["abstract_hint"])
        retry.non_tensor_batch["raw_prompt"] = messages
        second = self.manager.generate_sequences(retry)
        flags[ids] = True

        # Retain the original left-padded q. Copy only the second pass's completion,
        # sampling probabilities and scores. Recompute positions for the new length.
        dest, src = first.batch, second.batch
        for key in ("responses", "response_mask", "rollout_log_probs", "rm_scores"):
            dest[key][ids] = src[key]
        plen = dest["prompts"].shape[1]
        dest["input_ids"][ids, plen:] = src["responses"]
        dest["attention_mask"][ids, plen:] = src["attention_mask"][:, plen:]
        dest["position_ids"][ids] = (
            dest["attention_mask"][ids].cumsum(-1) - 1
        ).clamp_min(0)
        for key in first.meta_info.get("reward_extra_keys", ()):
            first.non_tensor_batch[key][ids] = second.non_tensor_batch[key]
        for key, value in second.meta_info.get("timing", {}).items():
            first.meta_info.setdefault("timing", {})["hint/" + key] = value
        return first
