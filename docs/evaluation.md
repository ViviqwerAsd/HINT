# Evaluation

[Overview](../README.md) · [Training](training.md) · [Results](../results/README.md)

## Export a checkpoint

The [runner](../evaluation/eval.py) accepts a Hugging Face model directory or ID. To merge a verl FSDP checkpoint, select the saved step:

```bash
python -m verl.model_merger merge --backend fsdp \
  --local_dir outputs/hint/global_step_25/actor \
  --target_dir outputs/hint/hf-step-25
```

## Prepare the benchmarks

Place JSONL files under `HINT_DATA_ROOT` (default: `./data`). Use `question` or `problem` with `answer` or `target`. For multiple-choice questions, include labeled options in the question and use the correct label as the answer. The evaluator sends only the question and the system instruction to the model, never the answer or a hint.

| Split | Benchmark | Task | Path | Metric |
| :-- | :-- | :-- | :-- | :-- |
| Math | AIME 2024 | `aime24` | `aime24/aime24.jsonl` | avg@32 |
| Math | MATH-500 | `math500` | `MATH-500/test.jsonl` | pass@1 |
| Math | OlympiadBench | `olympiad` | `olympiad/olympiad.jsonl` | pass@1 |
| Math | Minerva | `minerva` | `minerva/minerva.jsonl` | pass@1 |
| Transfer | ARC-Challenge | `arc_c` | `ARC_c/arc_c.jsonl` | pass@1 |
| Transfer | GPQA-Diamond | `gpqa_d` | `GPQA-D/gpqa.jsonl` | pass@1 |
| Transfer | MMLU-Pro | `mmlu_pro` | `mmlu_pro/mmlu_pro.jsonl` | pass@1 |

## Run

```bash
export HINT_DATA_ROOT="$PWD/data"
export MODEL=outputs/hint/hf-step-25
python -m evaluation.eval --model_path "$MODEL" --check \
  --tasks aime24 math500 olympiad minerva arc_c gpqa_d mmlu_pro

python -m evaluation.eval --model_path "$MODEL" --use_chat_template \
  --tasks aime24 math500 olympiad minerva --num_workers 1 --batch_size 64 \
  --output outputs/math.jsonl

python -m evaluation.eval --model_path "$MODEL" --use_chat_template \
  --tasks arc_c gpqa_d mmlu_pro --num_workers 1 --batch_size 64 \
  --output outputs/transfer.jsonl
```

`--check` validates the input files and prints sampling settings without a GPU. Use `--use_chat_template` when the tokenizer has a chat template; omit it for a plain completion model. Each worker loads one model replica on one GPU.

The runner scores the final `\boxed{}` answer and writes every prediction and its correctness to JSONL. AIME24 accuracy averages all 32 draws per problem, not the best of 32. The final mean gives every benchmark equal weight. Run the two splits separately for the ID and OOD averages.

To override sampling, pass `--task_config_path` with a JSON file such as:

```json
{"overrides":{"math500":{"sampling":{"max_tokens":8192,"temperature":0.6},"repeat":1}}}
```
