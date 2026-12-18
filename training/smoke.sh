#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export MODEL_PATH="${MODEL_PATH:-Qwen/Qwen2.5-1.5B-Instruct}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OUTPUT_DIR="${OUTPUT_DIR:-$ROOT/outputs/smoke}"
export GPUS=1 BATCH_SIZE=4
export TRAIN_FILE="$OUTPUT_DIR/examples.parquet" VAL_FILE="$OUTPUT_DIR/examples.parquet"
"${PYTHON:-python3}" -m hint.data examples/train.jsonl --output "$TRAIN_FILE"

exec bash training/run_rl.sh \
  data.max_prompt_length=256 data.max_response_length=256 data.dataloader_num_workers=0 \
  actor_rollout_ref.rollout.n=4 actor_rollout_ref.rollout.agent.num_workers=1 \
  actor_rollout_ref.rollout.enforce_eager=true \
  actor_rollout_ref.rollout.max_num_seqs=16 actor_rollout_ref.rollout.max_num_batched_tokens=1024 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.16 \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=true \
  reward.num_workers=1 trainer.total_training_steps=1 trainer.test_freq=-1 trainer.save_freq=-1 \
  ray_kwargs.ray_init.num_cpus=8 +ray_kwargs.ray_init.address=local +ray_kwargs.ray_init.include_dashboard=false \
  +ray_kwargs.ray_init.object_store_memory=1073741824 \
  "$@"
