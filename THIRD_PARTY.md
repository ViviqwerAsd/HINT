# Acknowledgments

- [verl](https://github.com/verl-project/verl) provides the distributed PPO trainer, GRPO advantage estimator and rollout manager. HINT extends the trainer in `hint/train.py`.
- [vLLM](https://github.com/vllm-project/vllm) handles decoding. [Math-Verify](https://github.com/huggingface/Math-Verify) checks mathematical equivalence.
- [lsdefine/lsrl](https://github.com/lsdefine/lsrl) is the original training framework. The [legacy implementation](legacy/lsrl/) includes modifications for Meta-Hint rollouts, reward handling and training. The upstream [Apache 2.0 license](legacy/lsrl/LICENSE) accompanies that code.
- Model weights and benchmark datasets are obtained separately from their respective publishers.
