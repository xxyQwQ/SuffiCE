from dataclasses import dataclass, field

import torch


@dataclass
class ProcessedStepData:
    """One tokenized unit ready for batching — exactly one row in the final batch.

    The ``step_*`` naming predates the merge path and means *row*, not agent
    step. What a row holds depends on which path in
    :mod:`rllm.trainer.verl.transform` built it:

    - ``_process_trajectory_stepwise`` (``rllm.stepwise_reward``): one agent
      step, with its own prompt and its own reward.
    - ``_process_trajectory`` (the merge path): one **context segment**, i.e. a
      maximal run of agent steps whose prompts are prefix extensions of one
      another, collapsed into a single prompt + interleaved response. A
      trajectory contributes one row per segment — usually one, more if it
      rebuilt its context mid-rollout.

    So on the merge path a row is coarser than an agent step, and ``credits``
    below is what puts the per-step granularity back inside it.
    """

    prompt: torch.Tensor
    response: torch.Tensor
    mask: torch.Tensor
    step_reward: float
    step_id: str
    multi_modal_inputs: dict = field(default_factory=dict)  # Optional multimodal inputs (e.g., image_grid_thw for Qwen-VL)
    advantage: float | list[float] | None = None
    logprobs: list[float] | None = None  # Per-token rollout log probs for importance sampling
    routing_matrices: torch.Tensor | None = None  # (response_len, num_layers, topk) int tensor for R3 router replay
    # Span-annotated credit records for SARL and PPO: each is a
    # `Step.metadata["credits"]` dict plus the `[start, end)` offsets of the
    # emitting step's action tokens within `response`. One row can hold the
    # credits of several steps, which is how a merged segment keeps per-step
    # locality. PPO places rewards at step ends and computes GAE across rows.
    # See `rllm.trainer.verl.advantage` for the record schema.
    credits: list[dict] = field(default_factory=list)
    # Non-empty only on a row that exists to be *read* rather than trained on:
    # the name under which `rllm.trainer.verl.scoring` looks its
    # log-probabilities up, and the flag that has it dropped once they are read.
    # Empty for every workflow that does not ask.
    target: str = ""


@dataclass
class AccumulatedData:
    """Column store for a batch under construction: one list per column.

    Almost every list is **parallel** — entry ``i`` describes batch row ``i``,
    and :meth:`add_step` appends to all of them together so they cannot drift.
    Three exceptions to keep in mind:

    - ``repeat_counts`` is indexed by **episode**, not by row: entry ``j`` is
      how many rows episode ``j`` produced. See
      :func:`~rllm.trainer.verl.transform.transform_episodes_to_dataproto`.
    - ``advantages``, ``rollout_logprobs`` and ``routing_matrices`` are appended
      only when the step carried them, so they are either empty or full-length.
      Callers check the length before using them.
    - ``episode_ids`` / ``is_correct`` / ``termination_reasons`` / ``metrics``
      are episode-level values, but stored per row: ``_process_episode``
      replicates each across the rows its episode emitted.
    """

    # Tensor data (to be batched)
    prompts: list[torch.Tensor] = field(default_factory=list)
    responses: list[torch.Tensor] = field(default_factory=list)
    traj_mask: list[torch.Tensor] = field(default_factory=list)

    # Reward data (parallel to tensor lists)
    traj_rewards: list[float] = field(default_factory=list)
    step_rewards: list[float] = field(default_factory=list)

    # ID tracking (parallel to tensor lists)
    trajectory_ids: list[str] = field(default_factory=list)
    # Actual sampled trajectory identity and temporal row order, independent of
    # task/role grouping and of batch balancing across workers.
    trajectory_uids: list[str] = field(default_factory=list)
    row_indices: list[int] = field(default_factory=list)
    trajectory_complete: list[bool] = field(default_factory=list)
    step_ids: list[str] = field(default_factory=list)
    episode_ids: list[str] = field(default_factory=list)  # unique identifier for each rollout

    # Metadata (parallel to tensor lists)
    step_nums: list[int] = field(default_factory=list)  # rows the row's own trajectory emitted (segments on the merge path, agent steps under stepwise_reward)
    is_last_step: list[bool] = field(default_factory=list)  # last row of its trajectory
    is_correct: list[bool] = field(default_factory=list)  # whether the episode was correct
    termination_reasons: list = field(default_factory=list)  # termination reason for each episode (TerminationReason enum)
    metrics: list[dict] = field(default_factory=list)  # episode-level metrics

    # Multimodal data (parallel to tensor lists)
    multi_modal_inputs: list[dict] = field(default_factory=list)  # Optional multimodal inputs per step

    # Episode-level tracking
    repeat_counts: list[int] = field(default_factory=list)  # number of batch rows per episode

    # Advantage data (not None if stepwise advantages are already computed)
    advantages: list[float | list[float]] = field(default_factory=list)

    # Per-row trajectory role name (for per-role loss routing in VerlBackend)
    group_roles: list[str] = field(default_factory=list)

    # Span-annotated credit records per row (parallel to the tensor lists)
    credits: list[list[dict]] = field(default_factory=list)

    # Scoring-row names per row, empty on an ordinary row (parallel to the
    # tensor lists). See `rllm.trainer.verl.scoring`.
    targets: list[str] = field(default_factory=list)

    # Rollout log probs (parallel to tensor lists, only populated when available)
    rollout_logprobs: list[torch.Tensor] = field(default_factory=list)

    # Routing matrices for R3 router replay (parallel to tensor lists, only populated when available).
    # Each entry is shape (response_len, num_layers, topk).
    routing_matrices: list[torch.Tensor] = field(default_factory=list)

    def add_step(
        self,
        step_data: ProcessedStepData,
        trajectory_id: str,
        traj_reward: float,
        step_num: int,
        is_last: bool,
        group_role: str = "",
        trajectory_uid: str = "",
        row_index: int = 0,
        trajectory_complete: bool = True,
    ):
        """Append one batch row to every parallel list.

        This helper ensures all lists stay in sync and reduces boilerplate.
        """
        self.prompts.append(step_data.prompt)
        self.responses.append(step_data.response)
        self.traj_mask.append(step_data.mask)
        self.step_rewards.append(step_data.step_reward)
        self.traj_rewards.append(traj_reward)
        self.step_ids.append(step_data.step_id)

        if step_data.advantage is not None:  # make sure to not add None to the list
            self.advantages.append(step_data.advantage)

        self.trajectory_ids.append(trajectory_id)
        self.trajectory_uids.append(trajectory_uid)
        self.row_indices.append(row_index)
        self.trajectory_complete.append(trajectory_complete)
        self.step_nums.append(step_num)
        self.is_last_step.append(is_last)
        self.multi_modal_inputs.append(step_data.multi_modal_inputs)
        self.group_roles.append(group_role)
        self.credits.append(step_data.credits)
        self.targets.append(step_data.target)

        if step_data.logprobs is not None and len(step_data.logprobs) > 0:
            self.rollout_logprobs.append(torch.tensor(step_data.logprobs, dtype=torch.float32))

        if step_data.routing_matrices is not None:
            self.routing_matrices.append(step_data.routing_matrices)

    def __len__(self) -> int:
        """Return the total number of batch rows accumulated."""
        return len(self.prompts)
