"""HINT on verl's FSDP actor, vLLM rollouts and group-relative advantages."""

import hydra
import ray
from omegaconf import OmegaConf
from verl.trainer.main_ppo import run_ppo
from verl.trainer.ppo.ray_trainer import RayPPOTrainer, ResourcePoolManager, Role
from verl.utils import hf_tokenizer
from verl.utils.config import validate_config
from verl.utils.device import auto_set_device

from hint.algorithm import apply_aapo
from hint.rollout import HintRollouts


class HintTrainer(RayPPOTrainer):
    def init_workers(self):
        super().init_workers()
        self.async_rollout_manager = HintRollouts(self.async_rollout_manager)

    def _update_actor(self, batch):
        metrics = apply_aapo(
            batch.batch,
            batch.non_tensor_batch["uid"],
            batch.non_tensor_batch["hint_guided"],
            self.config.actor_rollout_ref.actor.clip_ratio,
            self.config.hint.affinity_lambda,
        )
        output = super()._update_actor(batch)
        output.meta_info["metrics"].update(metrics)
        return output


@ray.remote
class HintTask:
    def run(self, config):
        from verl.workers.engine_workers import ActorRolloutRefWorker

        OmegaConf.resolve(config)
        pool = ResourcePoolManager(
            resource_pool_spec={
                "policy": [config.trainer.n_gpus_per_node] * config.trainer.nnodes
            },
            mapping={Role.ActorRollout: "policy"},
        )
        trainer = HintTrainer(
            config=config,
            tokenizer=hf_tokenizer(config.actor_rollout_ref.model.path),
            role_worker_mapping={Role.ActorRollout: ray.remote(ActorRolloutRefWorker)},
            resource_pool_manager=pool,
        )
        trainer.init_workers()
        trainer.fit()


@hydra.main(
    config_path="pkg://verl.trainer.config",
    config_name="ppo_trainer",
    version_base=None,
)
def main(config):
    auto_set_device(config)
    actor, rollout = config.actor_rollout_ref.actor, config.actor_rollout_ref.rollout
    if (
        config.algorithm.adv_estimator != "grpo"
        or actor.use_kl_loss
        or config.algorithm.use_kl_in_reward
    ):
        raise ValueError("Use GRPO without a KL penalty")
    if (
        actor.ppo_epochs != 1
        or actor.ppo_mini_batch_size != config.data.train_batch_size
    ):
        raise ValueError(
            "Use one policy update per rollout batch to keep the affinity anchor current"
        )
    if (
        not rollout.calculate_log_probs
        or config.algorithm.rollout_correction.bypass_mode
    ):
        raise ValueError(
            "HINT needs both rollout log probabilities and recomputed policy log probabilities"
        )
    if rollout.n < 2 or rollout.n % rollout.agent.num_workers:
        raise ValueError(
            "Use at least two samples and an agent worker count dividing rollout.n"
        )
    validate_config(config=config, use_reference_policy=False, use_critic=False)
    run_ppo(config, task_runner_class=HintTask)


if __name__ == "__main__":
    main()
