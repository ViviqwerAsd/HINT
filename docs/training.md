# Training HINT with verl

[Overview](../README.md) · [Evaluation](evaluation.md) · [Main results](../results/README.md)

## Environment

Use a Linux CUDA environment with [verl](https://github.com/verl-project/verl/tree/1d20c98f9bec6fa9aad4470c4b54c19a2a70f04e), vLLM and FSDP. The adapter uses the Ray trainer and single-turn agent loop at this revision. From the HINT root:

```bash
git clone https://github.com/verl-project/verl.git ../verl
git -C ../verl switch --detach 1d20c98f9bec6fa9aad4470c4b54c19a2a70f04e
export VERL_DIR="$(cd ../verl && pwd)"
python -m pip install -e "$VERL_DIR" math-verify==0.9.0 pyarrow
```

Start with a matching [verl GPU environment](https://verl.readthedocs.io/en/latest/start/install.html). The single-GPU setup uses Python 3.12, PyTorch 2.11.0 (CUDA 13.0), vLLM 0.20.2, Transformers 5.3.0, Ray 2.55.1 and FlashAttention 2.8.3. The [legacy lsrl launcher](../legacy/lsrl/run_hint.sh) uses its own [environment](../legacy/lsrl/environment.yml); run it from `legacy/lsrl/`, not the verl environment.

### One step on a single GPU

```bash
CUDA_VISIBLE_DEVICES=0 MODEL_PATH=Qwen/Qwen2.5-1.5B-Instruct bash training/smoke.sh
```

The [smoke script](../training/smoke.sh) converts eight bundled examples and uses four questions with four responses each for one policy update. It caps responses at 256 tokens and disables checkpoint writes. Append `trainer.test_freq=1` to exercise the hint-free validation path on the examples. `MODEL_PATH` can also be a local directory.

For a CPU check in the training environment, run `CUDA_VISIBLE_DEVICES="" python -m unittest discover -s tests -v`. The integration tests use verl's DataProto and GRPO estimator. Without verl, the core tests need only PyTorch, NumPy and Math-Verify.

## Prepare the data

The paper starts from DAPO-Math-17K and generates four solutions per problem with Qwen2.5-72B-Instruct. It retains 10k problems for which all four solutions pass Math-Verify. The [example file](../examples/train.jsonl) shows the format, not the full corpus.

Use one record per line. A Meta-Hint points to an idea, not a worked solution:

```json
{"question":"If x + 1/x = 5, what is x^2 + 1/x^2?","answer":"23","abstract_hint":"Expand the square of the known expression and isolate the desired terms."}
```

If you have question-answer pairs but no hints, run the [teacher prompt](../hint/meta_hint.py) offline. Check that each hint suggests a strategy without giving away the answer. Skip this step when `abstract_hint` is already populated.

```bash
python -m hint.meta_hint data/questions.jsonl --model Qwen/Qwen2.5-72B-Instruct \
  --tp 4 --output data/train.jsonl
```

Build Parquet files. Validation requires only question-answer pairs. `--validation` strips any supplied hints. The converter also reads `Q`, `A`, `H` aliases.

```bash
python -m hint.data data/train.jsonl --preview --output data/train.parquet
python -m hint.data data/val.jsonl --validation --output data/val.parquet
```

## Train with verl

```bash
export MODEL_PATH=Qwen/Qwen2.5-7B
export TRAIN_FILE="$PWD/data/train.parquet"
export VAL_FILE="$PWD/data/val.parquet"
export OUTPUT_DIR="$PWD/outputs/hint"
GPUS=8 BATCH_SIZE=32 AFFINITY_LAMBDA=1 bash training/run_rl.sh
```

The [launcher](../training/run_rl.sh) samples eight responses per question at temperature 0.9, uses BF16, a learning rate of 1e-6, GRPO clipping at 0.2 and no KL penalty. It allows 2,048 prompt and 8,192 completion tokens. Leave space in the prompt budget for the hint. Each batch produces one actor update. `BATCH_SIZE` counts questions, not completions.

Append Hydra overrides to the command, e.g. `trainer.total_training_steps=50 trainer.save_freq=10`. Use a fresh output directory for each experiment. For an interrupted run, pass `trainer.resume_mode=auto` with the same directory. See [checkpoint export](evaluation.md#export-a-checkpoint) before evaluation.

## Affinity

1. [Sample](../hint/rollout.py) on the original question. If any response is correct, keep the entire group for GRPO.
2. Resample an all-wrong group once with the Meta-Hint. Keep the new responses, rewards and behavior log probabilities, but restore the original prompt for the actor. Validation never enters this branch.
3. [Compute Affinity](../hint/algorithm.py) across the full group before sharding. For each response token, let $z$ be the log probability under the original question minus the log probability under the guided prompt. Ignore padding. Use absolute advantage as token weight.
4. With $\delta=\log(1+\epsilon)$, EUR is the fraction of this weight inside $|z|\leq\delta$. UC is the weighted standard deviation of $z$ inside that region. The detached group weight is

$$
w_q = \left[\mathrm{EUR}_q \exp\left(-2\mathrm{UC}_q/\delta\right)\right]^\lambda.
$$

The [trainer](../hint/train.py) scales guided advantages by this nonnegative weight and passes the guided behavior probabilities to the clipped objective. A group with no advantage mass contributes zero. Ordinary GRPO groups are unchanged. The [reward](../hint/reward.py) checks the last boxed answer with Math-Verify.

| Log key | Meaning |
| :-- | :-- |
| `hint/rescue_fraction` | Fraction of questions with an all-wrong first pass |
| `hint/eur`, `hint/uc` | Effective update ratio and update consistency on rescued groups |
| `hint/affinity`, `hint/weight` | Mean affinity before and after the exponent |

The last two rows are logged only when a batch has rescued groups.
