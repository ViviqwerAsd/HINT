<h1 align="center">Don't Tell the Answer, Truly Guide<br>the Reasoning During RL Rollouts</h1>

<p align="center">
  Xinyi Wang<sup>1</sup>, Jinyi Han<sup>2</sup>, Zishang Jiang<sup>1</sup>, Tingyun Li<sup>1</sup>, Jiaqing Liang<sup>1,*</sup><br>
  Sihang Jiang<sup>1</sup>, Zhaoqian Dai<sup>3</sup>, Shuguang Ma<sup>3</sup>, Fei Yu<sup>3</sup>, Yanghua Xiao<sup>1</sup><br>
  <sup>1</sup>Fudan University &nbsp; · &nbsp; <sup>2</sup>East China Normal University &nbsp; · &nbsp; <sup>3</sup>Ant Group<br>
  <sup>*</sup>Corresponding author
</p>

<p align="center">
  <a href="https://aclanthology.org/2026.findings-acl.169/"><img src="https://img.shields.io/badge/ACL_2026-Findings-1155A3" alt="Findings of ACL 2026"></a>
  <a href="https://arxiv.org/abs/2510.09388"><img src="https://img.shields.io/badge/arXiv-2510.09388-B31B1B" alt="arXiv 2510.09388"></a>
  <a href="https://arxiv.org/pdf/2510.09388"><img src="https://img.shields.io/badge/PDF-Paper_%2B_Appendix-374151" alt="Paper with appendix"></a>
  <a href="docs/training.md"><img src="https://img.shields.io/badge/verl-GRPO_%2B_AAPO-287859" alt="Train with verl"></a>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> &nbsp; · &nbsp;
  <a href="docs/training.md">Training</a> &nbsp; · &nbsp;
  <a href="docs/evaluation.md">Evaluation</a> &nbsp; · &nbsp;
  <a href="results/README.md">Results &amp; analysis</a> &nbsp; · &nbsp;
  <a href="#citation">Citation</a>
</p>

**What if all eight answers are wrong?** With binary rewards, GRPO has no way to rank them. HINT gives the model one more try with a **Meta-Hint**: a short strategy that leaves the answer for the model to find.

<p align="center">
  <img src="assets/framework.png" width="100%" alt="HINT keeps ordinary GRPO for groups with a correct response. All-wrong groups are resampled with a Meta-Hint and weighted by Affinity.">
</p>

**Train on the original question.** The model sees the hint only on the second attempt. Affinity-Aware Policy Optimization (AAPO) measures how well the new responses fit the policy given the original question and downweights unreliable updates. **At test time, the model answers without hints.**

## Main results

On the hardest MATH-500 problems, HINT improves accuracy from **58.2% to 66.4%** over GRPO. The gains extend to science and general knowledge benchmarks, even though training uses math questions.

<p align="center">
  <img src="assets/difficulty_breakdown.png" width="660" alt="MATH-500 accuracy by difficulty. On Level 5 HINT gains 8.2 percentage points over GRPO.">
</p>

| Backbone | Math: GRPO | HINT | Gain | Transfer: GRPO | HINT | Gain |
| :-- | --: | --: | --: | --: | --: | --: |
| Qwen2.5-7B | 39.9 | **42.9** | +3.0 | 55.1 | **57.3** | +2.2 |
| Qwen2.5-3B | 29.0 | **33.8** | +4.8 | 42.2 | **44.9** | +2.7 |
| Llama-3.1-8B | 10.6 | **12.8** | +2.2 | 43.1 | **48.2** | +5.1 |

*Mean accuracy (%) across four math benchmarks and three transfer benchmarks. Gains are in percentage points.*

[All seven benchmarks and baselines](results/README.md) · [Download the table](results/main.csv) · [Evaluation protocol](docs/evaluation.md)

### How much training data becomes useful?

<p align="center">
  <img src="assets/efficiency.png" width="780" alt="Valid rollout counts under an eight-hour budget and validity rates over one epoch.">
</p>

Resampling takes time, but it creates more groups with both correct and incorrect answers. Over a full epoch, the valid rollout rate rises from **44.8% to 63.7%**. [See the training curves](results/README.md#training-dynamics).

## Quick start

Preview both prompts with Python alone:

```bash
git clone https://github.com/ViviqwerAsd/HINT.git
cd HINT
python -m hint.data examples/train.jsonl --preview
```

> **Question:** What is the sum of the integers from 1 to 100?<br>
> **Meta-Hint:** Write the sum twice, once forwards and once backwards, and compare the columns.

With the [verl environment](docs/training.md#environment) ready, run one training step on a single GPU:

```bash
CUDA_VISIBLE_DEVICES=0 MODEL_PATH=Qwen/Qwen2.5-1.5B-Instruct bash training/smoke.sh
```

| Workflow | Code |
| :-- | :-- |
| [Prepare questions and hints](docs/training.md#prepare-the-data) | [Teacher prompt](hint/meta_hint.py) · [Data conversion](hint/data.py) · [Examples](examples/train.jsonl) |
| [Train with verl](docs/training.md#train-with-verl) | [Launcher](training/run_rl.sh) · [Trainer](hint/train.py) · [Two-stage rollouts](hint/rollout.py) |
| [Inspect the update](docs/training.md#affinity) | [Affinity and AAPO](hint/algorithm.py) · [Math reward](hint/reward.py) · [Tests](tests/) |
| [Evaluate without hints](docs/evaluation.md) | [Evaluation runner](evaluation/eval.py) · [Results](results/) |

## Citation

```bibtex
@inproceedings{wang-etal-2026-dont,
  title = {Don't Tell the Answer, Truly Guide the Reasoning During {RL} Rollouts},
  author = {Xinyi Wang and Jinyi Han and Zishang Jiang and Tingyun Li and
            Jiaqing Liang and Sihang Jiang and Zhaoqian Dai and
            Shuguang Ma and Fei Yu and Yanghua Xiao},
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

HINT uses [verl](https://github.com/verl-project/verl), [vLLM](https://github.com/vllm-project/vllm) and [Math-Verify](https://github.com/huggingface/Math-Verify). The [original lsrl implementation](legacy/lsrl/) is also available. See [acknowledgments](THIRD_PARTY.md).
