import asyncio
import math
import threading
import uuid
from collections import Counter, defaultdict
from functools import reduce
from pprint import pprint

import numpy as np
import torch
from omegaconf import OmegaConf
from tensordict import TensorDict
from verl import DataProto
from verl.protocol import pad_dataproto_to_divisor
from verl.single_controller.ray import RayWorkerGroup
from verl.trainer.ppo.core_algos import (
    AdvantageEstimator,
    agg_loss,
)
from verl.trainer.ppo.metric_utils import (
    compute_data_metrics,
    compute_throughout_metrics,
    compute_timing_metrics,
    reduce_metrics,
)
from verl.trainer.ppo.ray_trainer import (
    RayPPOTrainer,
    ResourcePoolManager,
    apply_kl_penalty,
    compute_advantage,
)
from verl.trainer.ppo.utils import Role, WorkerType
from verl.utils import tensordict_utils as tu
from verl.utils.debug import marked_timer
from verl.workers.utils.padding import left_right_2_no_padding, no_padding_2_padding

from rllm.engine.agent_workflow_engine import AgentWorkflowEngine
from rllm.engine.rollout.verl_engine import VerlEngine
from rllm.trainer.verl.advantage import compute_sarl_advantage
from rllm.trainer.verl.gae import compute_trajectory_gae, credits_to_token_rewards
from rllm.trainer.verl.metrics import calculate_debug_metrics_compat
from rllm.trainer.verl.scoring import resolve_pending_credits
from rllm.utils.episode_logger import EpisodeLogger
from rllm.workflows.workflow import TerminationReason


class AgentWorkflowPPOTrainer(RayPPOTrainer):
    def __init__(
        self,
        config,
        tokenizer,
        role_worker_mapping: dict[Role, WorkerType],
        resource_pool_manager: ResourcePoolManager,
        ray_worker_group_cls: type[RayWorkerGroup] = RayWorkerGroup,
        processor=None,
        reward_fn=None,
        val_reward_fn=None,
        workflow_class=None,
        workflow_args=None,
    ):
        super().__init__(
            config=config,
            tokenizer=tokenizer,
            processor=processor,
            role_worker_mapping=role_worker_mapping,
            resource_pool_manager=resource_pool_manager,
            ray_worker_group_cls=ray_worker_group_cls,
        )

        self.reward_fn = reward_fn
        self.val_reward_fn = val_reward_fn
        self.workflow_class = workflow_class
        self.workflow_args = workflow_args or {}
        self._validate_config()

        # Initialize teacher engine if distillation is enabled
        self.distill_enabled = self.config.rllm.get("distill", {}).get("enable", False)
        if self.distill_enabled:
            print("Distillation is enabled, will ignore rewards returned in episodes.")
        self.teacher_engine = None
        self.teacher_tokenizer = None
        if self.distill_enabled:
            from transformers import AutoTokenizer

            from rllm.engine.rollout.openai_engine import OpenAIEngine

            teacher_rollout_args = self.config.rllm.distill.get("teacher_rollout_args", {})
            teacher_model = teacher_rollout_args.get("model", "")
            if not teacher_model:
                raise ValueError("model must be specified in rllm.distill.teacher_rollout_args when distillation is enabled")

            self.teacher_tokenizer = AutoTokenizer.from_pretrained(teacher_model)
            self.teacher_engine = OpenAIEngine(
                **teacher_rollout_args,
                tokenizer=self.teacher_tokenizer,
            )

        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._thread.start()

    def _validate_config(self):
        assert self.workflow_class is not None, "workflow_class is required for agent workflow trainer"
        assert self.config.actor_rollout_ref.hybrid_engine is True, "Only hybrid engine is supported"
        assert self.config.actor_rollout_ref.rollout.mode == "async", "Only async rollout mode is supported"
        assert self.use_rm is False, "Reward models are not supported. Rewards should be assigned using a reward function in the workflow or environment."
        if self.config.rllm.rejection_sample.multiplier != 1:
            assert self.config.rllm.rejection_sample.enable is True, "rejection sampling is disabled, but rejection_sample.multiplier is not 1"

        # TODO: revisit whether this is now supported by Verl
        if self.config.algorithm.adv_estimator == AdvantageEstimator.REMAX:
            raise NotImplementedError("REMAX is not supported yet")

        # Keep SARL on its existing segment representation. Stepwise rows now
        # carry spans for PPO too, but would change SARL's per-row loss weighting.
        if self.config.algorithm.adv_estimator == "sarl":
            assert not self.config.rllm.stepwise_reward, "algorithm.adv_estimator=sarl requires rllm.stepwise_reward=False; the credit spans already carry the per-step locality that stepwise reward exists to provide."

        if self.config.algorithm.adv_estimator == "gae":
            if self.config.rllm.get("mask_truncated_samples", False):
                raise ValueError("Trajectory GAE cannot mask individual truncated rows after advantage computation; filter whole trajectories instead")

    def init_workers(self):
        super().init_workers()

        # verl 0.8.0: the unified engine exposes an LLMServerClient via the
        # LLMServerManager that RayPPOTrainer.init_workers() created. Reuse it
        # instead of the removed experimental AsyncLLMServerManager.
        server_client = self.llm_server_manager.get_client()
        rollout_engine = VerlEngine(
            config=self.config,
            server_manager=server_client,
            tokenizer=self.tokenizer,
            processor=self.processor,
        )
        rollout_engine.server_addresses = self.llm_server_manager.get_addresses()

        # Create episode logger if enabled in config
        episode_logger = None
        if self.config.trainer.get("log_episodes", False):
            # Get episode log directory from config, default to "logs/my_project/my_experiment"
            episode_log_dir = self.config.trainer.get("episode_log_dir", f"logs/{self.config.trainer.project_name}/{self.config.trainer.experiment_name}")
            episode_logger = EpisodeLogger(base_dir=episode_log_dir, subdirectory="episodes")

        self.agent_execution_engine = AgentWorkflowEngine(
            workflow_cls=self.workflow_class,
            workflow_args=self.workflow_args,
            rollout_engine=rollout_engine,
            config=self.config,
            n_parallel_tasks=self.config.rllm.workflow.n_parallel_tasks,
            retry_limit=self.config.rllm.workflow.retry_limit,
            episode_logger=episode_logger,
        )

        # init workflow workers
        asyncio.run_coroutine_threadsafe(self.agent_execution_engine.initialize_pool(), self._loop).result()

    def fit_agent(self):
        """
        The training loop of PPO. Adapted to train the underlying model of agent.
        """
        from rllm.utils.tracking import Tracking

        logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )

        self.global_steps = 0

        # load checkpoint before doing anything
        self._load_checkpoint()
        self.checkpoint_manager.update_weights(self.global_steps)

        # perform validation before training
        import time

        start_time = time.time()
        if self.val_reward_fn is not None and self.config.trainer.get("val_before_train", True):
            self.agent_execution_engine.set_training_step(self.global_steps, mode="val", epoch=0)
            val_metrics = self._validate_agent()
            pprint(f"Initial validation metrics: {val_metrics}")
            logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                return
        print(f"Time taken to validate agent: {time.time() - start_time}")
        # we start from step 1
        self.global_steps += 1

        batch = None
        solve_none = 0
        solve_all = 0
        solve_partial = 0
        num_tasks = 0
        termination_counts = Counter()
        workflow_metrics = defaultdict(list)
        metrics = {}
        timing_raw = {}

        for epoch in range(self.config.trainer.total_epochs):
            pprint(f"epoch {epoch}, step {self.global_steps} started")
            for batch_dict in self.train_dataloader:
                do_profile = self.global_steps in self.config.trainer.profile_steps if self.config.trainer.get("profile_steps") is not None else False
                with marked_timer("start_profile", timing_raw):
                    self._start_profiling(do_profile)

                new_batch: DataProto = DataProto.from_single_dict(batch_dict)
                num_tasks += len(new_batch.batch)

                new_batch.non_tensor_batch["task_ids"] = np.array([str(uuid.uuid4()) for _ in range(len(new_batch.batch))], dtype=object)
                new_batch = new_batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n)

                # Update training step in engine for episode logging
                self.agent_execution_engine.set_training_step(self.global_steps, mode="train", epoch=epoch)

                with marked_timer("step", timing_raw):
                    # generate trajectories
                    final_gen_batch_output = self.generate_trajectories(batch=new_batch, timing_raw=timing_raw)
                    self.checkpoint_manager.sleep_replicas()

                    # need to repeat to make shape match
                    repeat_counts = final_gen_batch_output.meta_info["repeat_counts"]
                    new_batch = new_batch.sample_level_repeat(repeat_counts)
                    final_gen_batch_output.meta_info.pop("repeat_counts", None)  # no longer needed after this
                    new_batch = new_batch.union(final_gen_batch_output)

                    # rejection sampling
                    # we do rejection sampling at the episode level instead of the traj/step level
                    uids = new_batch.non_tensor_batch["task_ids"]
                    unique_uids = np.unique(uids)
                    is_correct = new_batch.non_tensor_batch["is_correct"]
                    drop_uids = set()

                    for uid in unique_uids:
                        candidate_rows = uids == uid
                        candidate_is_correct = is_correct[candidate_rows]

                        # Check if all episodes are correct or incorrect
                        if not candidate_is_correct.any():
                            drop_uids.add(uid)
                            solve_none += 1
                        elif candidate_is_correct.all():
                            drop_uids.add(uid)
                            solve_all += 1
                        else:
                            solve_partial += 1

                    # Build a view with a single item per episode_id for metrics/logging
                    seen_episodes = set()
                    episode_unique_idxs = []
                    for i, episode_id in enumerate(new_batch.non_tensor_batch["episode_ids"]):
                        if episode_id not in seen_episodes:
                            seen_episodes.add(episode_id)
                            episode_unique_idxs.append(i)
                    episode_unique_batch = new_batch.select_idxs(episode_unique_idxs)

                    # Include termination reasons from episodes that were dropped before producing any steps.
                    # These are reported via meta_info from AgentWorkflowEngine.transform_results_for_verl.
                    dropped_episodes = final_gen_batch_output.meta_info.get("dropped_episodes", [])
                    for ep in dropped_episodes:
                        termination_counts.update([ep.get("termination_reason", "unknown")])

                    # log metrics returned by workflows
                    for metric_dict in episode_unique_batch.non_tensor_batch["metrics"]:
                        for key, value in metric_dict.items():
                            workflow_metrics[key].append(value)

                    # collect and log termination reasons
                    termination_reasons = episode_unique_batch.non_tensor_batch["termination_reasons"]
                    termination_counts.update(termination_reasons)

                    # If no valid samples remain, skip this batch and get a new one
                    # if len(drop_uids) == len(unique_uids):
                    #     print("No valid samples remain, skipping batch")
                    #     continue

                    if not self.config.rllm.rejection_sample.enable:
                        batch = new_batch
                    else:
                        rejection_mask = np.isin(uids, list(drop_uids))
                        new_batch = new_batch[~rejection_mask]
                        if batch is None:
                            batch = new_batch
                        else:
                            batch = DataProto.concat([batch, new_batch])

                        if solve_partial < self.config.data.train_batch_size:
                            continue
                        else:
                            # randomly select bsz task uids from batch, then filter batch to only contain these tasks
                            # TODO: add heuristic for selecting train_batch_size uids
                            uids = batch.non_tensor_batch["task_ids"]
                            unique_uids = np.unique(uids)
                            assert len(unique_uids) >= self.config.data.train_batch_size, "Not enough unique uids to sample from"
                            selected_uids = np.random.choice(unique_uids, size=self.config.data.train_batch_size, replace=False)
                            selected_mask = np.isin(uids, selected_uids)
                            batch = batch[selected_mask]

                    # pad the batch size to a multiple of world size
                    batch = self._pad_dataproto_to_world_size(batch=batch)

                    # Balance the number of valid tokens across DP ranks BEFORE compute operations.
                    # This must happen before compute_log_prob to prevent NCCL desync when workers
                    # process micro-batches with uneven token distributions.
                    if self.config.trainer.balance_batch:
                        self._balance_batch(batch, metrics=metrics)

                    batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()
                    # get images_seqlens
                    if "multi_modal_inputs" in batch.non_tensor_batch.keys():
                        images_seqlens_all = []
                        for multi_modal_input in batch.non_tensor_batch["multi_modal_inputs"]:
                            if "image_grid_thw" not in multi_modal_input.keys():
                                continue
                            images_seqlens_all.extend(multi_modal_input["images_seqlens"].tolist())
                        batch.meta_info["images_seqlens"] = images_seqlens_all
                    batch.meta_info["temperature"] = self.config.actor_rollout_ref.rollout.temperature

                    # recompute old_log_probs (verl's RayPPOTrainer._compute_old_log_prob): the
                    # EngineWorker takes a TensorDict in no-padding format.
                    with marked_timer("old_log_prob", timing_raw, color="blue"):
                        batch_td = batch.to_tensordict()
                        batch_td = left_right_2_no_padding(batch_td)
                        tu.assign_non_tensor(batch_td, calculate_entropy=True, compute_loss=False, temperature=self.config.actor_rollout_ref.rollout.temperature)
                        old_log_prob_output = self.actor_rollout_wg.compute_log_prob(batch_td)
                        entropy = tu.get(old_log_prob_output, "entropy")
                        log_probs = tu.get(old_log_prob_output, "log_probs")
                        entropy = no_padding_2_padding(entropy, batch_td)
                        log_probs = no_padding_2_padding(log_probs, batch_td)
                        old_log_prob = DataProto.from_tensordict(tu.get_tensordict({"old_log_probs": log_probs.float(), "entropys": entropy.float()}))
                        batch = batch.union(old_log_prob)

                    # Process credits that a workflow could not know while the rollout ran.
                    with marked_timer("scoring", timing_raw, color="purple"):
                        scored_rows = len(batch.batch)
                        batch, scoring_metrics = resolve_pending_credits(batch)
                        metrics.update(scoring_metrics)

                    # Compute entropy metrics after scoring rows are removed
                    loss_agg_mode = self.config.actor_rollout_ref.actor.loss_agg_mode
                    is_pad = np.asarray(batch.non_tensor_batch["is_pad_step"], dtype=bool)
                    rows = torch.from_numpy(np.flatnonzero(~is_pad))
                    entropys = batch.batch["entropys"][rows]
                    response_masks = batch.batch["response_mask"][rows]
                    entropy_agg = agg_loss(loss_mat=entropys, loss_mask=response_masks, loss_agg_mode=loss_agg_mode)
                    metrics["actor/entropy"] = entropy_agg.detach().item()
                    batch.batch.pop("entropys")

                    if len(batch.batch) != scored_rows:
                        # Whatever is left has to divide by the world size
                        # again before the ref and critic workers shard it.
                        batch = self._pad_dataproto_to_world_size(batch)

                    if "rollout_log_probs" in batch.batch.keys():
                        metrics.update(calculate_debug_metrics_compat(batch))

                    if self.use_reference_policy:
                        # compute reference log_prob
                        with marked_timer("ref", timing_raw, color="olive"):
                            # Rebuilt rather than reusing batch_td from old_log_prob:
                            # the scoring pass above may have removed rows, and a
                            # stale TensorDict would union back onto a batch of a
                            # different length. Otherwise verl's
                            # RayPPOTrainer._compute_ref_log_prob pattern. When
                            # ref_in_actor (LoRA), we use the actor worker's
                            # compute_log_prob with no_lora_adapter=True so the base
                            # model is used for ref.
                            ref_metadata = {
                                "calculate_entropy": False,
                                "compute_loss": False,
                                "temperature": self.config.actor_rollout_ref.rollout.temperature,
                            }
                            if self.ref_in_actor:
                                ref_metadata["no_lora_adapter"] = True
                            ref_td = left_right_2_no_padding(batch.to_tensordict())
                            tu.assign_non_tensor(ref_td, **ref_metadata)
                            if self.ref_in_actor:
                                ref_log_prob_output = self.actor_rollout_wg.compute_log_prob(ref_td)
                            else:
                                ref_log_prob_output = self.ref_policy_wg.compute_ref_log_prob(ref_td)
                            ref_lp = tu.get(ref_log_prob_output, "log_probs")
                            ref_lp = no_padding_2_padding(ref_lp, ref_td)
                            ref_log_prob = DataProto.from_tensordict(tu.get_tensordict({"ref_log_prob": ref_lp.float()}))
                            batch = batch.union(ref_log_prob)

                    # compute values
                    if self.use_critic:
                        with marked_timer("values", timing_raw, color="cyan"):
                            values = self._compute_values(batch)
                            batch = batch.union(values)

                    with marked_timer("adv", timing_raw, color="brown"):
                        # GAE reads raw credits and connects actual trajectories.
                        # For group estimators, `uid` is the group to normalize within, and
                        # it has to match whichever score column feeds it.
                        # Under stepwise_reward a row is an agent step, so
                        # `step_ids` -- `{task_id}_{name}_{group}` -- carries the
                        # semantic (task, role) group those per-step scores are
                        # comparable within.
                        # Otherwise the score is the trajectory return and the
                        # group is `trajectory_ids` = `{task_id}_{name}`, shared
                        # by the `rollout.n` rollouts of one task. Note it cannot
                        # be `step_ids` here: on the merge path that is
                        # `Trajectory.uid`, a fresh UUID per rollout, which would
                        # leave every row alone in its own group -- and verl
                        # gives a singleton group a mean of 0.0 rather than its
                        # own score, so the advantage comes out as the raw
                        # return. No baseline is subtracted at all, every rollout
                        # that scored is reinforced whether or not it beat its
                        # siblings, and nothing about the run looks wrong.
                        if self.config.algorithm.adv_estimator == "gae" and not self.distill_enabled:
                            batch.batch["token_level_scores"] = credits_to_token_rewards(batch)
                        elif self.config.rllm.stepwise_reward:
                            batch.non_tensor_batch["uid"] = batch.non_tensor_batch["step_ids"]
                            batch.batch["token_level_scores"] = batch.batch["step_rewards"]
                        else:
                            batch.non_tensor_batch["uid"] = batch.non_tensor_batch["trajectory_ids"]
                            batch.batch["token_level_scores"] = batch.batch["traj_rewards"]

                        if self.distill_enabled:
                            batch.batch["token_level_rewards"] = batch.batch["token_level_scores"]
                            batch = self._remove_padding(batch)
                            distill_advantages = asyncio.run_coroutine_threadsafe(self._compute_distill_advantages(batch), self._loop).result()
                            batch.batch["advantages"] = distill_advantages
                            batch.batch["returns"] = distill_advantages
                        else:
                            # apply_kl_penalty if available
                            if self.config.algorithm.use_kl_in_reward:
                                batch, kl_metrics = apply_kl_penalty(batch, kl_ctrl=self.kl_ctrl_in_reward, kl_penalty=self.config.algorithm.kl_penalty)
                                metrics.update(kl_metrics)
                            else:
                                batch.batch["token_level_rewards"] = batch.batch["token_level_scores"]

                            batch = self._remove_padding(batch)  # compute advantages over non-padded steps only

                            # compute advantages, executed on the driver process
                            if self.config.algorithm.adv_estimator == "sarl":
                                # Not registered with verl: its estimator
                                # interface only hands an estimator
                                # `token_level_rewards` (one scalar per row) and
                                # `response_mask`, which cannot carry K reward
                                # sources times per-step values. Takes no config
                                # either -- the credit records the workflow
                                # emitted already carry their own weights.
                                batch, credit_metrics = compute_sarl_advantage(batch)
                                metrics.update(credit_metrics)
                            elif self.config.algorithm.adv_estimator == "gae":
                                batch = compute_trajectory_gae(batch, self.config.algorithm.gamma, self.config.algorithm.lam)
                                if self.config.algorithm.get("use_pf_ppo", False):
                                    from verl.trainer.ppo.core_algos import compute_pf_ppo_reweight_data

                                    batch = compute_pf_ppo_reweight_data(
                                        batch,
                                        self.config.algorithm.pf_ppo.get("reweight_method"),
                                        self.config.algorithm.pf_ppo.get("weight_pow"),
                                    )
                            else:
                                batch = compute_advantage(
                                    batch,
                                    adv_estimator=self.config.algorithm.adv_estimator,
                                    gamma=self.config.algorithm.gamma,
                                    lam=self.config.algorithm.lam,
                                    num_repeat=self.config.actor_rollout_ref.rollout.n,
                                    norm_adv_by_std_in_grpo=self.config.algorithm.norm_adv_by_std_in_grpo,
                                    config=self.config.algorithm,
                                )

                    # remove invalid items filtered out due to compact filtering
                    is_valid = batch.non_tensor_batch["is_valid"]
                    valid_idxs = np.where(is_valid == True)[0]
                    batch = batch.select_idxs(valid_idxs)

                    # for backward compatibility
                    if self.config.rllm.mask_truncated_samples:
                        mask = batch.batch["attention_mask"][:, -1] == 1
                        batch = batch[~mask]

                    # re-pad batch size to world size for gradient update
                    batch = self._pad_dataproto_to_world_size(batch=batch)

                    # update critic
                    if self.use_critic:
                        with marked_timer("update_critic", timing_raw, color="pink"):
                            critic_output = self._update_critic(batch)
                        critic_output_metrics = reduce_metrics(critic_output.meta_info["metrics"])
                        metrics.update(critic_output_metrics)

                    # implement critic warmup
                    if self.config.trainer.critic_warmup <= self.global_steps:
                        # Mirror verl's RayPPOTrainer._update_actor: the EngineWorker path needs a
                        # TensorDict in no-padding format with training metadata set via
                        # tu.assign_non_tensor.
                        batch.meta_info["multi_turn"] = self.config.actor_rollout_ref.rollout.multi_turn.enable
                        batch.meta_info["temperature"] = self.config.actor_rollout_ref.rollout.temperature
                        ppo_mini_batch_size = self.config.actor_rollout_ref.actor.ppo_mini_batch_size * self.config.actor_rollout_ref.rollout.n
                        update_batch = batch.to_tensordict()
                        update_batch = left_right_2_no_padding(update_batch)
                        num_mini_batch = self._resolve_num_mini_batch(len(batch), ppo_mini_batch_size)
                        tu.assign_non_tensor(
                            update_batch,
                            calculate_entropy=(self.config.actor_rollout_ref.actor.entropy_coeff != 0.0),
                            global_batch_size=(len(batch) // num_mini_batch if self.config.algorithm.adv_estimator == "gae" else ppo_mini_batch_size),
                            num_mini_batch=num_mini_batch,
                            epochs=self.config.actor_rollout_ref.actor.ppo_epochs,
                            seed=self.config.actor_rollout_ref.actor.data_loader_seed,
                            dataloader_kwargs={"shuffle": self.config.actor_rollout_ref.actor.shuffle},
                        )

                        # update actor
                        with marked_timer("update_actor", timing_raw, color="red"):
                            actor_output = self.actor_rollout_wg.update_actor(update_batch)

                        # save checkpoint
                        if self.config.trainer.save_freq > 0 and self.global_steps % self.config.trainer.save_freq == 0:
                            with marked_timer("save_checkpoint", timing_raw, color="green"):
                                self._save_checkpoint()

                        # update weights from trainer to rollout
                        with marked_timer("update_weights", timing_raw, color="red"):
                            self.checkpoint_manager.update_weights(self.global_steps)

                        # verl 0.7.1 new worker returns TensorDict; extract metrics
                        if isinstance(actor_output, TensorDict):
                            actor_output_metrics = reduce_metrics(tu.get(actor_output, "metrics"))
                        else:
                            actor_output_metrics = reduce_metrics(actor_output.meta_info["metrics"])
                        metrics.update(actor_output_metrics)

                    # Visualize some sample trajectories
                    if batch is not None and len(batch) > 0:
                        # Randomly select a few samples to visualize
                        batch_size = len(batch)
                        num_samples = min(2, batch_size)  # Visualize up to 2 samples
                        if num_samples > 0:
                            sample_indices = np.random.choice(batch_size, size=num_samples, replace=False)
                            for idx in sample_indices:
                                self.visualize_trajectory_last_step(batch, sample_idx=idx, max_samples=1)

                # validate
                if self.val_reward_fn is not None and self.config.trainer.test_freq > 0 and self.global_steps % self.config.trainer.test_freq == 0:
                    with marked_timer("testing", timing_raw, color="green"):
                        self.agent_execution_engine.set_training_step(self.global_steps, mode="val", epoch=epoch)
                        val_metrics: dict = self._validate_agent()
                    metrics.update(val_metrics)

                with marked_timer("stop_profile", timing_raw):
                    self._stop_profiling(do_profile)

                # training metrics
                metrics.update(
                    {
                        "training/global_step": self.global_steps,
                        "training/epoch": epoch,
                    }
                )
                # collect metrics
                metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic))
                metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
                # TODO: implement actual tflpo and theoretical tflpo
                n_gpus = self.resource_pool_manager.get_n_gpus()
                metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))

                metrics["batch/solve_none"] = solve_none / num_tasks
                metrics["batch/solve_all"] = solve_all / num_tasks
                metrics["batch/solve_partial"] = solve_partial / num_tasks

                for key, value in workflow_metrics.items():
                    metrics[f"batch/{key}"] = np.mean(value)

                # Denominator should be the number of attempted tasks (including those dropped before 1st step),
                # otherwise metrics are biased/inflated.
                for r in TerminationReason:
                    metrics[f"batch/{r.value}"] = termination_counts[r.value] / max(1, num_tasks)

                metrics["batch/num_tasks"] = num_tasks

                # TODO: make a canonical logger that supports various backend
                logger.log(data=metrics, step=self.global_steps)

                batch = None
                solve_none = 0
                solve_all = 0
                solve_partial = 0
                num_tasks = 0
                termination_counts = Counter()
                workflow_metrics = defaultdict(list)
                metrics = {}
                timing_raw = {}

                self.global_steps += 1

                if self.global_steps >= self.total_training_steps:
                    # perform validation after training
                    if self.val_reward_fn is not None:
                        self.agent_execution_engine.set_training_step(self.global_steps, mode="val", epoch=epoch)
                        val_metrics = self._validate_agent()
                        pprint(f"Final validation metrics: {val_metrics}")
                        logger.log(data=val_metrics, step=self.global_steps)

                    try:
                        logger.finish()
                    except Exception:
                        pass  # skip errors during cleanup

                    return

    def _validate_agent(self):
        is_correct_lst = []
        data_source_lst = []
        uid_lst = []
        workflow_metrics_by_source = defaultdict(lambda: defaultdict(list))
        batches_for_distill = []

        for test_data in self.val_dataloader:
            test_batch = DataProto.from_single_dict(test_data)
            test_batch.non_tensor_batch["task_ids"] = np.array([str(uuid.uuid4()) for _ in range(len(test_batch.batch))], dtype=object)

            n_val_samples = self.config.actor_rollout_ref.rollout.val_kwargs.n
            test_batch = test_batch.repeat(repeat_times=n_val_samples, interleave=True)

            test_batch.meta_info = {"validate": True}

            # Keep a mapping from task_id -> data_source so we can account for dropped episodes.
            # data_source is a top-level column only for verl-native datasets; rLLM-registered ones keep it inside extra_info.
            sources = test_batch.non_tensor_batch.get("data_source")
            if sources is None:
                sources = [info.get("data_source", "unknown") for info in test_batch.non_tensor_batch.get("extra_info", [])]
            task_to_source = dict(zip(test_batch.non_tensor_batch["task_ids"].tolist(), sources, strict=False))

            test_output_gen_batch = self.generate_trajectories(batch=test_batch)

            # Account for dropped episodes in validation metrics to avoid inflated pass@k.
            dropped_episodes = test_output_gen_batch.meta_info.get("dropped_episodes", [])
            for ep in dropped_episodes:
                uid = ep.get("task_id")
                if uid is None:
                    continue
                is_correct_lst.append(False)
                uid_lst.append(uid)
                data_source_lst.append(task_to_source.get(uid, "unknown"))

            repeat_counts = test_output_gen_batch.meta_info["repeat_counts"]
            # need to repeat to make shape match
            test_batch = test_batch.sample_level_repeat(repeat_counts)
            test_output_gen_batch.meta_info.pop("repeat_counts", None)  # no longer needed after this
            test_batch = test_batch.union(test_output_gen_batch)

            if self.distill_enabled:
                batches_for_distill.append(test_batch)

            seen_episodes = set()
            selected_idxs = []
            for i, episode_id in enumerate(test_batch.non_tensor_batch["episode_ids"]):
                if episode_id not in seen_episodes:
                    seen_episodes.add(episode_id)
                    selected_idxs.append(i)
            test_batch = test_batch.select_idxs(selected_idxs)

            is_correct_lst.extend(test_batch.non_tensor_batch["is_correct"])
            uid_lst.extend(test_batch.non_tensor_batch["task_ids"])

            data_sources = [task_to_source.get(task_id, "unknown") for task_id in test_batch.non_tensor_batch["task_ids"]]
            data_source_lst.extend(data_sources)

            # Collect workflow metrics per episode, into its data source and the aggregate.
            for i, data_source in enumerate(data_sources):
                episode_metrics = test_batch.non_tensor_batch["metrics"][i]
                if episode_metrics is not None:
                    for key, value in episode_metrics.items():
                        workflow_metrics_by_source[data_source][key].append(float(value))
                        workflow_metrics_by_source["all"][key].append(float(value))

        metrics = {}
        is_correct_array = np.array(is_correct_lst)
        uid_array = np.array(uid_lst)
        data_source_array = np.array(data_source_lst)

        groups = [(str(data_source), data_source_array == data_source) for data_source in np.unique(data_source_array)]
        if groups:
            groups.append(("all", np.ones(len(data_source_array), dtype=bool)))

        for group, mask in groups:
            pass_rates = defaultdict(list)

            is_correct_group = is_correct_array[mask]
            for is_correct, uid in zip(is_correct_group, uid_array[mask], strict=False):
                pass_rates[uid].append(is_correct)

            metrics[f"val/{group}/pass@1"] = np.mean(is_correct_group)
            metrics[f"val/{group}/pass@{n_val_samples}"] = np.mean([1 if any(pass_rate) else 0 for pass_rate in pass_rates.values()])

            for key, values in workflow_metrics_by_source[group].items():
                if values:
                    metrics[f"val/{group}/{key}"] = np.mean(values)

        # Compute distillation metrics if enabled
        if self.distill_enabled and batches_for_distill:
            try:
                # Concatenate all validation batches
                combined_batch = DataProto.concat(batches_for_distill)
                combined_batch.meta_info["temperature"] = self.config.actor_rollout_ref.rollout.temperature

                # Convert to TensorDict + no-padding, then convert back.
                cb_td = combined_batch.to_tensordict()
                cb_td = left_right_2_no_padding(cb_td)
                tu.assign_non_tensor(cb_td, calculate_entropy=True, compute_loss=False, temperature=self.config.actor_rollout_ref.rollout.temperature)
                old_log_prob_output = self.actor_rollout_wg.compute_log_prob(cb_td)
                log_probs = tu.get(old_log_prob_output, "log_probs")
                log_probs = no_padding_2_padding(log_probs, cb_td)
                old_log_prob = DataProto.from_tensordict(tu.get_tensordict({"old_log_probs": log_probs.float()}))
                combined_batch = combined_batch.union(old_log_prob)

                # Compute distillation advantages
                distill_advantages = asyncio.run_coroutine_threadsafe(self._compute_distill_advantages(combined_batch), self._loop).result()

                # Extract distillation metrics
                response_mask = combined_batch.batch["response_mask"]
                valid_advantages = distill_advantages[response_mask.bool()]
                if len(valid_advantages) > 0:
                    metrics["val/distill/mean_advantage"] = valid_advantages.mean().item()
                    metrics["val/distill/std_advantage"] = valid_advantages.std().item()
                    metrics["val/distill/min_advantage"] = valid_advantages.min().item()
                    metrics["val/distill/max_advantage"] = valid_advantages.max().item()
            except Exception as e:
                print(f"Warning: Failed to compute distillation metrics during validation: {e}")
                import traceback

                traceback.print_exc()

        return metrics

    async def _compute_distill_advantages(self, batch: DataProto) -> torch.Tensor:
        """
        Compute distillation advantages by querying teacher and aligning logprobs.

        For each sample in the batch:
        1. Extract student completion_ids, student logprobs, and (if needed) chat_completions
        2. Query teacher for logprobs on the same completion
        3. Align teacher logprobs to student tokens (byte-level alignment if different tokenizers)
        4. Compute per-token advantages: teacher_logprob - student_logprob

        Args:
            batch: DataProto containing student responses, logprobs, and optionally chat_completions
                  (chat_completions only needed when shared_tokenizer=False)

        Returns:
            Tensor of shape (batch_size, max_response_length) with per-token advantages.
            Padded positions have advantages = 0.0
        """
        shared_tokenizer = self.config.rllm.distill.shared_tokenizer

        prompts = batch.batch["prompts"]  # (batch_size, max_prompt_length)
        responses = batch.batch["responses"]  # (batch_size, max_response_length)
        response_mask = batch.batch["response_mask"]  # (batch_size, max_response_length)
        attention_mask = batch.batch["attention_mask"]  # (batch_size, max_prompt_length + max_response_length)
        rollout_log_probs = batch.batch["rollout_log_probs"]  # (batch_size, max_response_length)

        batch_size, max_prompt_length = prompts.shape
        _, max_response_length = responses.shape
        advantages = torch.zeros((batch_size, max_response_length), dtype=torch.float32)

        # Only need chat_completions and chat_parser when tokenizers differ
        if not shared_tokenizer:
            from rllm.trainer.distill import align_teacher_logprobs

            chat_completions = batch.non_tensor_batch.get("chat_completions", None)
            if chat_completions is None:
                raise ValueError("chat_completions not found in batch, cannot perform distillation.")

            if not hasattr(self.teacher_engine, "chat_parser") or self.teacher_engine.chat_parser is None:
                raise ValueError("Teacher engine does not have a chat_parser.")
            teacher_chat_parser = self.teacher_engine.chat_parser

        async def get_teacher_logprobs(prompt: str | list[int], prompt_length: int, sample_idx: int) -> list[float]:
            """Query teacher for logprobs
            Note: We assume the teacher engine is vLLM, not SGLang.
            This is because SGLang does not support prompt_logprobs through the completions endpoint.
            Though we could support this through the echo and logprobs params if needed.
            You can still use SGLang to serve the policy, but you should ensure the temperature is 1.0 and the top_p is 1.0."""

            teacher_resp = await self.teacher_engine.completion(
                prompt,
                max_tokens=1,
                extra_body={"prompt_logprobs": 1},
            )
            if not teacher_resp.prompt_logprobs:
                raise ValueError(f"Teacher missing prompt_logprobs for sample {sample_idx}.")

            return teacher_resp.prompt_logprobs[prompt_length:]

        async def process_sample(sample_idx: int) -> None:
            """Process a single sample: query teacher, align, compute advantages."""
            try:
                student_prompt_length = attention_mask[sample_idx, :max_prompt_length].sum().item()
                if student_prompt_length == 0:
                    raise ValueError(f"Sample {sample_idx} has no valid prompt tokens.")

                student_response_length = attention_mask[sample_idx, -max_response_length:].sum().item()
                if student_response_length == 0:
                    raise ValueError(f"Sample {sample_idx} has no valid response tokens.")

                student_prompt_ids = prompts[sample_idx, -student_prompt_length:].tolist()
                student_response_ids = responses[sample_idx, :student_response_length].tolist()
                student_logprobs = rollout_log_probs[sample_idx, :student_response_length].tolist()

                if shared_tokenizer:
                    # Fast path: student and teacher use the same tokenizer
                    # Directly use student token IDs for teacher query
                    teacher_ids = student_prompt_ids + student_response_ids
                    aligned_teacher_logprobs = await get_teacher_logprobs(teacher_ids, student_prompt_length, sample_idx)

                else:
                    # Slow path: different tokenizers, need byte-level alignment
                    sample_chat_completions = chat_completions[sample_idx]
                    if sample_chat_completions is None or len(sample_chat_completions) == 0:
                        raise ValueError(f"Sample {sample_idx} has no chat_completions for distillation.")

                    teacher_prompt_messages = sample_chat_completions[:-1]
                    teacher_completion_messages = sample_chat_completions[-1:]

                    reasoning_str = teacher_completion_messages[0].get("reasoning", "")
                    content_str = teacher_completion_messages[0].get("content", "")
                    if not reasoning_str and not content_str:
                        raise ValueError(f"Sample {sample_idx} has no reasoning or content in teacher completion message.")

                    # Build teacher prompt and completion
                    teacher_prompt = teacher_chat_parser.parse(
                        teacher_prompt_messages,
                        is_first_msg=True,
                        add_generation_prompt=True,
                        tools=[],
                        accumulate_reasoning=False,
                    )
                    teacher_prompt_ids = self.teacher_tokenizer.encode(teacher_prompt, add_special_tokens=False)

                    teacher_completion = teacher_chat_parser.parse(
                        teacher_completion_messages,
                        is_first_msg=False,
                        add_generation_prompt=False,
                        tools=[],
                        accumulate_reasoning=True,
                    )
                    if teacher_completion.startswith(teacher_chat_parser.generation_prompt):
                        teacher_completion = teacher_completion[len(teacher_chat_parser.generation_prompt) :]
                    teacher_completion_ids = self.teacher_tokenizer.encode(teacher_completion, add_special_tokens=False)

                    teacher_full_prompt = teacher_prompt + teacher_completion
                    teacher_prompt_length = len(teacher_prompt_ids)
                    teacher_logprobs = await get_teacher_logprobs(teacher_full_prompt, teacher_prompt_length, sample_idx)

                    # Align teacher logprobs to student tokens using fast byte-level alignment algorithm
                    aligned_teacher_logprobs = align_teacher_logprobs(
                        student_ids=student_response_ids,
                        student_tokenizer=self.tokenizer,
                        teacher_ids=teacher_completion_ids,
                        teacher_tokenizer=self.teacher_tokenizer,
                        teacher_logprobs=teacher_logprobs,
                        student_logprobs=student_logprobs,
                        reasoning_str=reasoning_str,
                        content_str=content_str,
                    )

                    # Visualize first sample for debugging alignment
                    if sample_idx == 0:
                        from rllm.trainer.distill import visualize_alignment

                        visualize_alignment(
                            student_ids=student_response_ids,
                            student_tokenizer=self.tokenizer,
                            teacher_ids=teacher_completion_ids,
                            teacher_tokenizer=self.teacher_tokenizer,
                            teacher_logprobs=teacher_logprobs,
                            student_logprobs=student_logprobs,
                            reasoning_str=reasoning_str,
                            content_str=content_str,
                            max_tokens=150,
                        )

                # reverse kl: teacher_logprob - student_logprob
                sample_advantages = [t_lp - s_lp for t_lp, s_lp in zip(aligned_teacher_logprobs, student_logprobs, strict=False)]

                advantages[sample_idx, :student_response_length] = torch.tensor(sample_advantages, dtype=torch.float32)

            except Exception as e:
                print(f"Error processing sample {sample_idx} for distillation: {e}")
                import traceback

                traceback.print_exc()
                batch.non_tensor_batch["is_valid"][sample_idx] = False  # drop the item from the batch

        await asyncio.gather(*[process_sample(i) for i in range(batch_size)])
        advantages *= response_mask.float()
        return advantages

    def generate_trajectories(self, batch, timing_raw=None, **kwargs):
        """
        Generates trajectories asynchronously using the agent execution engine's excute tasks method.
        Post-processing is done in the engine as well.

        Args:
            batch: The input batch for trajectory generation
            timing_raw: Dictionary to store timing information for profiling
            **kwargs: Additional arguments to pass to trajectory_generator

        Returns:
            list: List of collected processed trajectories
        """
        if timing_raw is None:
            timing_raw = {}

        with marked_timer("generate_trajectories", timing_raw, color="red"):
            coro = self.agent_execution_engine.execute_tasks_verl(batch, **kwargs)
            final_gen_batch_output = asyncio.run_coroutine_threadsafe(coro, self._loop).result()

        return final_gen_batch_output

    def _update_critic(self, batch: DataProto) -> DataProto:
        """Use the unified critic worker with a divisor of the actual row count."""
        config = self.config.critic
        batch_td = left_right_2_no_padding(batch.to_tensordict())
        requested_size = config.ppo_mini_batch_size * self.config.actor_rollout_ref.rollout.n
        sp_size = config.get("fsdp", {}).get("ulysses_sequence_parallel_size", config.get("ulysses_sequence_parallel_size", 1))
        dp_size = max(1, self.critic_wg.world_size // sp_size)
        num_mini_batch = self._resolve_num_mini_batch(len(batch), requested_size, dp_size=dp_size)
        tu.assign_non_tensor(
            batch_td,
            global_batch_size=len(batch) // num_mini_batch,
            num_mini_batch=num_mini_batch,
            epochs=config.ppo_epochs,
            seed=config.data_loader_seed,
            dataloader_kwargs={"shuffle": config.shuffle},
        )
        output = self.critic_wg.train_mini_batch(batch_td).get()
        metrics = {key if key.startswith("critic/") else f"critic/{key}": value for key, value in tu.get(output, "metrics").items()}
        if "critic/mfu" in metrics:
            metrics["perf/mfu/critic"] = metrics.pop("critic/mfu")
        return DataProto.from_single_dict(data={}, meta_info={"metrics": metrics})

    def _resolve_num_mini_batch(self, num_rows: int, ppo_mini_batch_size: int, dp_size: int | None = None) -> int:
        """How many mini-batches to split the actor update into.

        verl <=0.7 chunked the update with ``DataProto.split()``, which tolerated
        a short final chunk, so an oversized ``ppo_mini_batch_size`` simply meant
        "one gradient step over everything". verl 0.8 routes through
        ``make_iterator``, which *asserts* that the per-DP shard divides evenly by
        the mini-batch size, and dies otherwise.

        That assert is fine for single-turn workflows, where the row count is
        exactly ``train_batch_size * rollout.n``. It is not fine under
        ``rllm.stepwise_reward``, where a row is an agent step and the count
        depends on how long the episodes happened to run -- no fixed
        ``ppo_mini_batch_size`` can divide it.

        So express the split as a *count* instead of a size: take the number of
        mini-batches the configured size implies, then walk down to the nearest
        value that actually divides the shard. This reproduces the old
        ``split()`` semantics (including the "one step over everything" case,
        which is what the agentic configs have always effectively used) while
        satisfying verl 0.8's assert for any batch shape.
        """
        if dp_size is None:
            dp_size = getattr(self.actor_rollout_wg, "world_size", None) or 1
            sp_size = getattr(self.config.actor_rollout_ref.actor, "ulysses_sequence_parallel_size", 1) or 1
            dp_size = max(1, dp_size // sp_size)

        rows_per_dp = max(1, num_rows // dp_size)
        num_mini_batch = min(max(1, num_rows // max(1, ppo_mini_batch_size)), rows_per_dp)
        while num_mini_batch > 1 and rows_per_dp % num_mini_batch != 0:
            num_mini_batch -= 1
        return num_mini_batch

    def _pad_dataproto_to_world_size(self, batch):
        world_sizes = []
        if self.use_critic and self.critic_wg.world_size != 0:
            world_sizes.append(self.critic_wg.world_size)
        if self.use_reference_policy and self.ref_policy_wg.world_size != 0:
            world_sizes.append(self.ref_policy_wg.world_size)
        if self.use_rm and self.rm_wg.world_size != 0:
            world_sizes.append(self.rm_wg.world_size)
        if self.hybrid_engine:
            if self.actor_rollout_wg.world_size != 0:
                world_sizes.append(self.actor_rollout_wg.world_size)
        else:
            if self.actor_wg.world_size != 0:
                world_sizes.append(self.actor_wg.world_size)
            if hasattr(self, "rollout_wg") and self.rollout_wg.world_size != 0:
                world_sizes.append(self.rollout_wg.world_size)
        if not world_sizes:
            return batch

        world_size = reduce(math.lcm, world_sizes)

        batch = self._remove_padding(batch)  # Remove any padded steps from the batch (just in case)
        original_batch_size = batch.batch["prompts"].shape[0]
        batch, pad_size = pad_dataproto_to_divisor(batch, world_size)

        for i in range(pad_size):
            idx = original_batch_size + i
            batch.non_tensor_batch["is_last_step"][idx] = False
            batch.non_tensor_batch["is_pad_step"][idx] = True
            batch.non_tensor_batch["is_valid"][idx] = False
            batch.batch["response_mask"][idx] = 0
            for key in ("advantages", "returns", "token_level_rewards", "token_level_scores"):
                if key in batch.batch:
                    batch.batch[key][idx] = 0

        return batch

    def _remove_padding(self, batch):
        """Removes padded steps from the batch"""
        is_pad_step = batch.non_tensor_batch["is_pad_step"]
        non_pad_step_indices = np.where(is_pad_step == False)[0]
        batch = batch.select_idxs(non_pad_step_indices)  # This batch only has non_pad steps
        return batch

    def shutdown(self):
        """A cleanup method to gracefully stop the background event loop."""
        if hasattr(self, "agent_execution_engine") and self.agent_execution_engine is not None:
            self.agent_execution_engine.shutdown()
            self.agent_execution_engine = None
        if hasattr(self, "_loop") and self._loop is not None and self._loop.is_running():
            self._loop.call_soon_threadsafe(self._loop.stop)
        if hasattr(self, "_thread") and self._thread is not None:
            self._thread.join()

    def visualize_trajectory_last_step(self, tensor_batch, sample_idx=0, max_samples=1):
        """
        Visualize last steps from a workflow rollout using the shared visualization utility.
        """
        from rllm.utils.visualization import visualize_trajectories

        # Select only last steps if stepwise-advantage is enabled
        if "is_last_step" in tensor_batch.non_tensor_batch:
            is_last = tensor_batch.non_tensor_batch["is_last_step"]
            if is_last is not None and len(is_last) == len(tensor_batch):
                tensor_batch = tensor_batch[is_last]

        if len(tensor_batch) == 0:
            return

        end_idx = min(sample_idx + max_samples, len(tensor_batch))
        indices = list(range(sample_idx, end_idx))

        visualize_trajectories(
            batch=tensor_batch,
            tokenizer=self.tokenizer,
            sample_indices=indices,
            mask_key="response_mask",
            reward_key="step_rewards" if self.config.rllm.stepwise_reward else "traj_rewards",
            show_workflow_metadata=True,
        )
