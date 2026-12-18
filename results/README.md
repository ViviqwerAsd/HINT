# Results and analysis

[Paper](https://arxiv.org/abs/2510.09388) · [CSV](main.csv) · [Evaluation protocol](../docs/evaluation.md) · [Back to HINT](../README.md)

Every model answers without hints. AIME24 uses avg@32; the remaining six benchmarks use pass@1. Scores are percentages. ID averages the four math tasks. OOD averages ARC-Challenge, GPQA-Diamond and MMLU-Pro. **Bold** marks the best score for each backbone, including ties.

## Qwen2.5-7B

| Method | AIME24 | MATH-500 | OlympiadBench | Minerva | ID avg | ARC-C | GPQA-D | MMLU-Pro | OOD avg |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| Vanilla | 9.8 | 50.2 | 34.0 | 19.5 | 28.4 | 85.3 | 25.6 | 46.0 | 52.3 |
| SFT | 11.2 | 72.8 | 36.2 | 28.8 | 37.3 | 85.1 | 25.6 | 46.2 | 52.3 |
| LUFFY | 13.4 | 77.0 | 38.6 | 34.2 | 40.8 | 86.0 | 26.8 | 48.8 | 53.9 |
| BREAD | 14.0 | 77.4 | 38.0 | 31.0 | 39.9 | 88.2 | 30.2 | 49.3 | 55.9 |
| GRPO | 13.9 | 76.8 | 38.0 | 31.0 | 39.9 | 88.0 | 29.4 | 48.0 | 55.1 |
| GRPO + Meta-Hints | 14.4 | 79.6 | 40.2 | 34.0 | 42.1 | 88.8 | 30.4 | **50.2** | 56.5 |
| HINT | **14.6** | **80.4** | **42.2** | **34.4** | **42.9** | **89.0** | **32.8** | **50.2** | **57.3** |

## Qwen2.5-3B

| Method | AIME24 | MATH-500 | OlympiadBench | Minerva | ID avg | ARC-C | GPQA-D | MMLU-Pro | OOD avg |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| Vanilla | 2.9 | 39.8 | 12.0 | 9.8 | 16.1 | 44.8 | 11.4 | 28.8 | 28.3 |
| SFT | 5.3 | 54.8 | 20.6 | 19.6 | 25.1 | 46.4 | 11.0 | 32.0 | 29.8 |
| LUFFY | 5.8 | 62.2 | 29.6 | 22.2 | 30.0 | 70.2 | 15.2 | 34.2 | 39.9 |
| BREAD | 6.3 | 62.0 | 29.0 | 24.4 | 30.4 | 72.0 | 18.2 | **36.3** | 42.2 |
| GRPO | 6.0 | 60.4 | 26.0 | 23.6 | 29.0 | 74.4 | 16.0 | 36.2 | 42.2 |
| GRPO + Meta-Hints | 6.8 | 66.4 | 30.4 | 25.2 | 32.2 | 77.6 | 18.0 | 35.0 | 43.5 |
| HINT | **7.4** | **68.8** | **32.8** | **26.0** | **33.8** | **78.8** | **20.4** | 35.5 | **44.9** |

## Llama-3.1-8B

| Method | AIME24 | MATH-500 | OlympiadBench | Minerva | ID avg | ARC-C | GPQA-D | MMLU-Pro | OOD avg |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| Vanilla | 0.0 | 9.4 | 2.1 | 3.2 | 3.7 | 0.0 | 0.0 | 0.0 | 0.0 |
| SFT | 0.2 | 14.4 | 4.4 | 8.4 | 6.9 | 52.4 | 18.3 | 26.5 | 32.4 |
| LUFFY | 0.5 | 25.2 | **7.4** | 14.4 | 11.9 | 66.8 | 25.5 | 33.3 | 41.9 |
| BREAD | 0.7 | 23.0 | 7.0 | **16.6** | 11.8 | 70.4 | 27.2 | 33.9 | 43.8 |
| GRPO | 0.5 | 23.2 | 6.3 | 12.2 | 10.6 | 70.0 | 26.4 | 33.0 | 43.1 |
| GRPO + Meta-Hints | 0.5 | 26.8 | 6.6 | 14.4 | 12.1 | 74.8 | 28.0 | 36.4 | 46.4 |
| HINT | **1.0** | **28.0** | 7.0 | 15.2 | **12.8** | **75.3** | **30.4** | **39.0** | **48.2** |

## What should a hint reveal?

<p align="center">
  <img src="../assets/intro_hint.png" width="700" alt="Answer-Hints reveal parts of a solution. Meta-Hints suggest a way to approach the problem.">
</p>

An Answer-Hint can make the current question easier without improving the model's ability to solve the next one. In the comparison below, training reward rises quickly while MATH-500 accuracy stalls.

<p align="center">
  <img src="../assets/rewards_accuracy.png" width="690" alt="Training rewards and MATH-500 test accuracy follow different trends with Answer-Hints.">
</p>

## Training dynamics

<p align="center">
  <img src="../assets/dynamics.png" width="100%" alt="Effective Update Ratio and Affinity during training across methods.">
</p>

[Affinity](../docs/training.md#affinity) combines two measurements. EUR tracks how much of the advantage lies inside the trust region. UC measures the spread of the log ratios there. HINT keeps more of the useful signal while keeping the spread close to GRPO's.

<p align="center">
  <img src="../assets/update_consistency.png" width="48%" alt="Update Consistency: lower values indicate less spread.">
  <img src="../assets/entropy.png" width="48%" alt="Entropy during training: HINT maintains exploration longer.">
</p>

<p align="center">
  <img src="../assets/accuracy.png" width="580" alt="Accuracy during training: the early leader does not have the highest final accuracy.">
</p>

## Sampling efficiency

HINT produces **1,485 more valid samples** than GRPO in eight hours. The valid fraction also increases by **18.9 percentage points** over one epoch.

<p align="center">
  <img src="../assets/efficiency.png" width="760" alt="Comparison at a fixed time budget and over a full epoch.">
</p>

## Problem difficulty

The largest gap on MATH-500 is at Level 5: 66.4% for HINT versus 58.2% for both GRPO and BREAD.

<p align="center">
  <img src="../assets/difficulty_breakdown.png" width="640" alt="MATH-500 results broken down by problem difficulty.">
</p>
