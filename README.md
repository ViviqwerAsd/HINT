# Don't Tell the Answer, Truly Guide the Reasoning During RL Rollouts

[![ACL 2026 Findings](https://img.shields.io/badge/ACL%202026-Findings-blue.svg)](https://aclanthology.org/2026.findings-acl.169/)
[![Paper](https://img.shields.io/badge/Paper-PDF-red.svg)](https://aclanthology.org/2026.findings-acl.169.pdf)
[![License](https://img.shields.io/badge/License-Code-green.svg)](https://github.com/ViviqwerAsd/HINT)

**HINT** is an adaptive reinforcement learning framework for improving long chain-of-thought reasoning in LLMs. Instead of revealing partial answers during RL rollouts, HINT provides abstract **Meta-Hints** that guide the model to construct solutions on its own, while **Affinity-Aware Policy Optimization (AAPO)** keeps updates compatible with the model's intrinsic policy.

> 📄 **Paper**: [ACL Anthology](https://aclanthology.org/2026.findings-acl.169/) · [PDF](https://aclanthology.org/2026.findings-acl.169.pdf)

---

## Motivation

Standard RL methods such as GRPO often collapse when task difficulty exceeds the model's capacity, yielding sparse rewards and inefficient training. Off-policy guidance can help, but answer-revealing hints frequently introduce distributional mismatch and unstable updates.

We identify this failure mode as **low training affinity**—a mismatch between external guidance and the model's current policy—and introduce **Affinity**, a quantitative metric for measuring that compatibility. HINT is designed to improve reasoning while explicitly preserving high Affinity.

## Method

HINT consists of two complementary components:

| Component | Role |
| --- | --- |
| **Meta-Hints** | Abstract cognitive scaffolding that nudges exploration without exposing intermediate solution content |
| **AAPO** | Dynamically reweights hint-guided updates using the Affinity signal for more stable policy learning |

![HINT framework](assets/framework.png)

## Main Results

HINT consistently outperforms GRPO and strong answer-guided baselines across three backbones, with gains on both in-distribution and out-of-distribution benchmarks.

| Backbone | In-distribution Avg. | OOD Avg. |
| --- | ---: | ---: |
| Qwen2.5-7B + GRPO | 39.9 | 55.1 |
| Qwen2.5-7B + HINT | **42.9** | **57.3** |
| Qwen2.5-3B + GRPO | 29.0 | 42.2 |
| Qwen2.5-3B + HINT | **33.8** | **44.9** |
| LLaMA3.1-8B + GRPO | 10.6 | 43.1 |
| LLaMA3.1-8B + HINT | **12.8** | **48.2** |

Gains are especially pronounced on harder reasoning problems:

![Difficulty breakdown](assets/difficulty_breakdown.png)

## Repository Structure

| File | Description |
| --- | --- |
| `rl_hint.py` | Main entrypoint for training, reference server, and GSM8K sanity checks |
| `lsrl_hint.py` | HINT rollout logic, Affinity logging, and AAPO weighting |
| `ref_server.py` | Reference log-probability server for PPO-style updates |
| `eval.py` | Multi-benchmark evaluation with Ray + vLLM |
| `run_hint.sh` | Convenience script for launching a training run |
| `environment.yml` | Conda environment used in the paper experiments |

## Installation

```bash
conda env create -f environment.yml
conda activate hint
```

The environment includes `torch`, `transformers`, `vllm`, `ray`, and `math-verify`.

## Data Format

Training expects a JSONL file with one example per line:

```json
{
  "question": "...",
  "answer": "...",
  "abstract_hint": "..."
}
```

By default, training looks for `./data/dapo-selected-10k.jsonl`. Datasets are not bundled in this repository.

Evaluation data is resolved under `./data` by default. Override with:

```bash
export HINT_DATA_ROOT=/path/to/eval_datasets
```

## Training

**1. Start the reference server**

```bash
CUDA_VISIBLE_DEVICES=0 python ref_server.py \
  --model-path Qwen/Qwen2.5-7B \
  --port 59888
```

**2. Launch HINT training**

```bash
CUDA_VISIBLE_DEVICES=1 python rl_hint.py train \
  --model-path Qwen/Qwen2.5-7B \
  --data-file ./data/dapo-selected-10k.jsonl \
  --ref-url http://127.0.0.1:59888 \
  --save-path ./outputs/hint-qwen2.5-7b \
  --gen-devices 1 \
  --rollout-num 8 \
  --train-batch-size 8 \
  --gen-batch-size 32 \
  --gen-update-steps 128 \
  --affinity-lambda 1.0
```

Or use the helper script:

```bash
bash run_hint.sh
```

For SwanLab logging, set `SWANLAB_API_KEY` and pass `--swanlab-project`.

## Evaluation

Multi-task evaluation with Ray + vLLM:

```bash
python eval.py \
  --model_path ./outputs/hint-qwen2.5-7b/step_2560 \
  --tasks math500 aime24 olympiad minerva gpqa_d arc_c mmlu_pro \
  --num_workers 2 \
  --batch_size 64 \
  --use_chat_template
```

Optional per-task sampling config:

```bash
python eval.py \
  --model_path ./outputs/hint-qwen2.5-7b/step_2560 \
  --tasks aime24 \
  --task_config_path ./task_config.json
```

Quick GSM8K sanity check:

```bash
python rl_hint.py gsm8k-test \
  --model-path ./outputs/hint-qwen2.5-7b/step_2560 \
  --limit 200
```

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{wang-etal-2026-dont,
  title = {Don't Tell the Answer, Truly Guide the Reasoning During {RL} Rollouts},
  author = {Wang, Xinyi and Han, Jinyi and Jiang, Zishang and li, Tingyun and Liang, Jiaqing and Jiang, Sihang and Dai, Zhaoqian and Shuguang, Ma and Yu, Fei and Xiao, Yanghua},
  booktitle = {Findings of the Association for Computational Linguistics: {ACL} 2026},
  month = jul,
  year = {2026},
  address = {San Diego, California, United States},
  publisher = {Association for Computational Linguistics},
  url = {https://aclanthology.org/2026.findings-acl.169/},
  doi = {10.18653/v1/2026.findings-acl.169},
  pages = {3437--3455}
}
```

## Acknowledgments

This work was accepted to **Findings of ACL 2026**. We thank the reviewers and area chairs for their valuable feedback.
