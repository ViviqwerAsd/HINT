#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="$ROOT${VERL_DIR:+:$VERL_DIR}${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
export HYDRA_FULL_ERROR=1

: "${MODEL_PATH:?Set MODEL_PATH to a local model or Hugging Face ID}"
: "${TRAIN_FILE:?Set TRAIN_FILE to the training Parquet}"
: "${VAL_FILE:?Set VAL_FILE to the validation Parquet}"
BATCH_SIZE="${BATCH_SIZE:-32}"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT/outputs/hint}"

exec "${PYTHON:-python3}" -m hint.train \
  algorithm.adv_estimator=grpo \
  algorithm.use_kl_in_reward=false \
  +hint.affinity_lambda="${AFFINITY_LAMBDA:-1.0}" \
  data.train_files="[$TRAIN_FILE]" \
  data.val_files="[$VAL_FILE]" \
  data.train_batch_size="$BATCH_SIZE" \
  data.max_prompt_length=2048 \
  data.max_response_length=8192 \
  data.return_raw_chat=true \
  data.truncation=error \
  data.dataloader_num_workers=2 \
  actor_rollout_ref.model.path="$MODEL_PATH" \
  actor_rollout_ref.model.enable_gradient_checkpointing=true \
  actor_rollout_ref.actor.optim.lr=1e-6 \
  actor_rollout_ref.actor.clip_ratio=0.2 \
  actor_rollout_ref.actor.ppo_mini_batch_size="$BATCH_SIZE" \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.actor.ppo_epochs=1 \
  actor_rollout_ref.actor.use_kl_loss=false \
  actor_rollout_ref.actor.entropy_coeff=0 \
  actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-mean \
  actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.n=8 \
  actor_rollout_ref.rollout.temperature=0.9 \
  actor_rollout_ref.rollout.calculate_log_probs=true \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.agent.num_workers=2 \
  reward.custom_reward_function.path="$ROOT/hint/reward.py" \
  reward.custom_reward_function.name=compute_score \
  reward.reward_manager.name=naive \
  trainer.project_name=hint \
  trainer.experiment_name=aapo \
  trainer.use_v1=false \
  trainer.n_gpus_per_node="${GPUS:-8}" \
  trainer.nnodes=1 \
  trainer.total_epochs=1 \
  trainer.logger='["console"]' \
  trainer.default_local_dir="$OUTPUT_DIR" \
  trainer.val_before_train=false \
  trainer.test_freq=25 \
  trainer.save_freq=25 \
  trainer.resume_mode=disable \
  "$@"
