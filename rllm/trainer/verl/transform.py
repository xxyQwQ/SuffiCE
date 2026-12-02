import base64
import json
import logging
import uuid

import numpy as np
import torch
from verl.protocol import DataProto
from verl.utils.torch_functional import pad_sequence_to_length

from rllm.engine.rollout import VerlEngine
from rllm.trainer.verl.dataclass import AccumulatedData, ProcessedStepData
from rllm.types import Episode, Trajectory, TrajectoryGroup
from rllm.workflows.workflow import TerminationReason

logger = logging.getLogger(__name__)


def _pad_sequence_batch(sequences: list[torch.Tensor], pad_token_id: int, max_length: int, left_pad: bool = True) -> torch.Tensor:
    """Pads a list of sequences to a maximum length.

    Args:
        sequences: List of sequences to pad.
        pad_token_id: The token ID to use for padding.
        max_length: The maximum length to pad to.
        left_pad: Whether to pad on the left or right.
    Returns:
        torch.Tensor: The padded sequences.
    """
    if left_pad:
        rev_sequences = [torch.flip(seq, dims=[0]) for seq in sequences]
        batch = torch.nn.utils.rnn.pad_sequence(rev_sequences, batch_first=True, padding_value=pad_token_id).flip(dims=[1])
    else:
        batch = torch.nn.utils.rnn.pad_sequence(sequences, batch_first=True, padding_value=pad_token_id)

    batch = pad_sequence_to_length(batch, max_length, pad_token_id, left_pad=left_pad)
    # additional truncation check
    batch = batch[:, -max_length:] if left_pad else batch[:, :max_length]
    return batch


def _retrieve_batch_attention_masks(batch: torch.Tensor, pad_token_id: int, max_length: int) -> torch.Tensor:
    """Retrieves the attention masks for a batch of prompts/responses.

    Note that in original implementation, this operation is padding-aware, i.e. it has DIFFERENT behavior for left-pad (prompts)
    and right-pad (responses) sequences. This is to ensure compatibility with the `input_ids` constructed with results from function `_pad_sequence_batch`.

    The current version simply uses the constructed `promits_batch` (`responses_batch`) instead of the original `prompts` (`responses`) lengths.
    """
    assert len(batch.shape) == 2, f"batch must be a 2D tensor, but got {batch.shape}"
    assert batch.shape[1] == max_length, f"input batch must have been padded to {max_length}, but got {batch.shape[1]}"
    return batch != pad_token_id


def _build_step_and_trajectory_rewards(step_rewards: list[float], trajectory_rewards: list[float], responses_batch: torch.Tensor, responses: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """Builds the step and trajectory rewards for a batch of prompts/responses.

    Args:
        step_rewards: List of step rewards.
        trajectory_rewards: List of trajectory rewards.
        shape: Shape of the step and trajectory rewards. Should be (bs, max_response_length).
        responses: List of responses. Should be a list of tensors with shape (seq_len,).
    Returns:
        tuple[torch.Tensor, torch.Tensor]: The step and trajectory rewards.
    """
    assert len(step_rewards) == len(trajectory_rewards), "step_rewards and trajectory_rewards must have the same length"

    step_rewards_batch = torch.zeros(responses_batch.shape, dtype=torch.float32)  # shape: [bs, max_response_length]
    trajectory_rewards_batch = torch.zeros(responses_batch.shape, dtype=torch.float32)  # shape: [bs, max_response_length]
    for i, (step_reward, trajectory_reward, response) in enumerate(zip(step_rewards, trajectory_rewards, responses, strict=False)):
        resp_len = len(response)
        if resp_len > 0 and resp_len <= responses_batch.shape[1]:
            step_rewards_batch[i, resp_len - 1] = step_reward
            trajectory_rewards_batch[i, resp_len - 1] = trajectory_reward

    return step_rewards_batch, trajectory_rewards_batch


def _build_per_step_advantages(response_mask: torch.Tensor, advantages: list[float] | list[list[float]]) -> torch.Tensor:
    """Builds the per-step advantages for a batch of prompts/responses."""
    assert response_mask.shape[0] == len(advantages), "response_mask and advantages must have the same length"
    if isinstance(advantages[0], list):
        # verticle stack the advantages (which implicitly ensures that all advantages have the same length)
        advantages_tensor = torch.tensor(advantages, dtype=torch.float32)
    else:
        advantages_tensor = torch.tensor(advantages, dtype=torch.float32).unsqueeze(-1)
    return advantages_tensor * response_mask


def _handle_multimodal_position_ids(processor, input_ids: torch.Tensor, attention_mask: torch.Tensor, multi_modal_inputs: list[dict]) -> torch.Tensor:
    """Handle multimodal position ids calculation. Borrowed from verl.utils.dataset.rl_dataset.py

    Args:
        processor: The multimodal processor (e.g., Qwen2VLProcessor or Qwen3VLProcessor).
        input_ids: Tensor of input token IDs with shape (batch_size, seq_length).
        attention_mask: Tensor of attention masks with shape (batch_size, seq_length).
        multi_modal_inputs: List of dicts containing multimodal inputs per batch item.
    Returns:
        torch.Tensor: Position IDs tensor with shape (batch_size, 4, seq_length) for Qwen-VL models.
    """
    batch_size = input_ids.shape[0]
    position_ids_list = []

    if processor is not None and "Qwen2VLImageProcessor" in processor.image_processor.__class__.__name__:
        # qwen-vl mrope
        if "Qwen3VLProcessor" in processor.__class__.__name__:
            from verl.models.transformers.qwen3_vl import get_rope_index
        else:
            from verl.models.transformers.qwen2_vl import get_rope_index

        for i in range(batch_size):
            model_inputs = multi_modal_inputs[i] if i < len(multi_modal_inputs) else {}
            vision_position_ids = get_rope_index(
                processor,
                input_ids=input_ids[i],
                image_grid_thw=model_inputs.get("image_grid_thw"),
                video_grid_thw=model_inputs.get("video_grid_thw"),
                second_per_grid_ts=model_inputs.get("second_per_grid_ts"),
                attention_mask=attention_mask[i],
            )  # (3, seq_length)
            valid_mask = attention_mask[i].bool()
            text_position_ids = torch.ones((1, len(input_ids[i])), dtype=torch.long)
            text_position_ids[0, valid_mask] = torch.arange(valid_mask.sum().item())
            position_ids_list.append(torch.cat((text_position_ids, vision_position_ids), dim=0))  # (4, seq_length)

    else:
        # Fallback: should not reach here if called correctly
        raise ValueError(f"Unsupported processor type: {processor.__class__.__name__ if processor else None}")

    # Stack all position_ids to form batch: (batch_size, 4, seq_length)
    position_ids = torch.stack(position_ids_list, dim=0)
    return position_ids


def _batch_tensors_and_build_data_proto(accumulated: AccumulatedData, pad_token_id: int, max_prompt_length: int, max_response_length: int, processor=None) -> "DataProto":
    """Batches the tensors from an AccumulatedData.

    Args:
        accumulated: AccumulatedData to batch the tensors from.
        pad_token_id: The token ID to use for padding.
        max_prompt_length: The maximum length to pad the prompts to.
        max_response_length: The maximum length to pad the responses to.
        processor: Optional multimodal processor for handling position IDs (e.g., Qwen2VLProcessor).
    Returns:
        DataProto: The DataProto built from the AccumulatedData.
    """
    prompts_batch = _pad_sequence_batch(accumulated.prompts, pad_token_id, max_prompt_length, left_pad=True)  # shape: [bs, max_prompt_length]
    responses_batch = _pad_sequence_batch(accumulated.responses, pad_token_id, max_response_length, left_pad=False)  # shape: [bs, max_response_length]
    input_ids = torch.concat([prompts_batch, responses_batch], dim=1)  # shape: [bs, max_prompt_length + max_response_length]

    prompts_mask = _retrieve_batch_attention_masks(prompts_batch, pad_token_id, max_prompt_length)
    responses_mask = _retrieve_batch_attention_masks(responses_batch, pad_token_id, max_response_length)
    attention_mask = torch.concat([prompts_mask, responses_mask], dim=1)  # shape: [bs, max_prompt_length + max_response_length]

    # Handle position_ids: use multimodal handler if processor is available
    if processor is not None and hasattr(processor, "image_processor") and "Qwen2VLImageProcessor" in processor.image_processor.__class__.__name__:
        position_ids = _handle_multimodal_position_ids(
            processor=processor,
            input_ids=input_ids,
            attention_mask=attention_mask,
            multi_modal_inputs=accumulated.multi_modal_inputs,
        )
    else:
        position_ids = (torch.cumsum(attention_mask, dim=1) - 1) * attention_mask  # shape: [bs, max_prompt_length + max_response_length]

    traj_mask = _pad_sequence_batch(accumulated.traj_mask, 0, max_response_length, left_pad=False)  # shape: [bs, max_response_length]

    step_rewards_batch, traj_rewards_batch = _build_step_and_trajectory_rewards(
        accumulated.step_rewards, accumulated.traj_rewards, responses_batch, accumulated.responses
    )  # shape: [bs, max_response_length]

    # Spans are clipped here because this is the only place that knows
    # `max_response_length`, and responses are right-padded, so a pre-padding
    # index equals its post-padding index and no coordinate conversion is
    # needed. Built as an explicitly 1-D object array: `np.array` on a list of
    # equal-length lists would produce a 2-D array instead.
    credits_column = np.empty(len(accumulated.credits), dtype=object)
    for i, row_credits in enumerate(accumulated.credits):
        credits_column[i] = _clip_credit_spans(row_credits, max_response_length)

    non_tensors = {
        "episode_ids": np.array(accumulated.episode_ids),  # unique identifier for each rollout
        "trajectory_ids": np.array(accumulated.trajectory_ids),
        "trajectory_uids": np.array(accumulated.trajectory_uids),
        "row_indices": np.array(accumulated.row_indices),
        "trajectory_complete": np.array(accumulated.trajectory_complete),
        "step_ids": np.array(accumulated.step_ids),
        "batch_ids": np.array([str(uuid.uuid4())] * len(accumulated.trajectory_ids)),
        "step_nums": np.array(accumulated.step_nums),
        "is_correct": np.array(accumulated.is_correct),
        "termination_reasons": np.array([x.value for x in accumulated.termination_reasons]),
        "metrics": np.array(accumulated.metrics, dtype=object),
        "is_valid": np.ones(len(accumulated.trajectory_ids), dtype=bool),
        "is_last_step": np.array(accumulated.is_last_step),
        # The padding is done after the transform (in `_pad_dataproto_to_world_size`), so we simply set all to False here
        "is_pad_step": np.zeros(len(accumulated.trajectory_ids), dtype=bool),
        # Per-row trajectory role name (for per-role loss routing)
        "group_roles": np.array(accumulated.group_roles, dtype=object),
        # Span-annotated credit records, read by `compute_sarl_advantage`
        "credits": credits_column,
        # Scoring-row names, read by `rllm.trainer.verl.scoring`
        "targets": np.array(accumulated.targets, dtype=object),
    }

    # Include multi_modal_inputs in non_tensors if any are present
    if any(mm_inputs for mm_inputs in accumulated.multi_modal_inputs):
        non_tensors["multi_modal_inputs"] = np.array(accumulated.multi_modal_inputs, dtype=object)

    tensors = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "position_ids": position_ids,
        "prompts": prompts_batch,
        "responses": responses_batch,
        "response_mask": traj_mask,
        "traj_rewards": traj_rewards_batch,
        "step_rewards": step_rewards_batch,
    }

    # Include rollout log probs if available (enables importance sampling & bypass mode)
    if accumulated.rollout_logprobs and len(accumulated.rollout_logprobs) == len(accumulated.responses):
        rollout_logprobs_batch = _pad_sequence_batch(accumulated.rollout_logprobs, 0, max_response_length, left_pad=False)
        tensors["rollout_log_probs"] = rollout_logprobs_batch

    # Routed experts for R3 router replay. Each routing tensor covers
    # (prompt + response) tokens for its row (last step's routing in the
    # cumulative segment). Place at [max_prompt_length - len(prompt) :
    # max_prompt_length + len(response)] to match verl's agent_loop layout —
    # left-padded prompt region, right-padded response region, zeros elsewhere.
    if accumulated.routing_matrices and len(accumulated.routing_matrices) == len(accumulated.responses):
        _, num_layers, topk = accumulated.routing_matrices[0].shape
        ref_dtype = accumulated.routing_matrices[0].dtype
        bs = len(accumulated.routing_matrices)
        total_length = max_prompt_length + max_response_length
        routed_experts = torch.zeros(bs, total_length, num_layers, topk, dtype=ref_dtype)
        for i, r in enumerate(accumulated.routing_matrices):
            len_p = min(accumulated.prompts[i].shape[0], max_prompt_length)
            start_pos = max_prompt_length - len_p
            end_pos = min(start_pos + r.shape[0], total_length)
            routed_experts[i, start_pos:end_pos] = r[: end_pos - start_pos]
        tensors["routed_experts"] = routed_experts

    return DataProto.from_dict(
        tensors=tensors,
        non_tensors=non_tensors,
        meta_info={
            "repeat_counts": accumulated.repeat_counts,
        },
    )


def _decode_routing_matrices(encoded: list[str] | None) -> torch.Tensor | None:
    """Decode the [shape_header_json, base64_blob] wire format into a (length, num_layers, topk) tensor."""
    if not encoded or len(encoded) != 2:
        return None
    header = json.loads(encoded[0])
    num_layers, topk = header["shape"]
    dtype = np.dtype(header["dtype"])
    arr = np.frombuffer(base64.b64decode(encoded[1]), dtype=dtype).reshape(-1, num_layers, topk)
    return torch.from_numpy(arr.copy())


def _stepwise_group(step) -> str | None:
    """The semantic group a step's score is comparable within, if it names one.

    Read only on the per-step path (see :func:`_process_trajectory_stepwise`),
    where it becomes the tail of ``step_id`` and therefore the GRPO group.
    StraTA uses ``"strategy"``, ``"action_{i}"`` and ``"judgment"``; a step that
    names nothing falls back to its index.

    It does **not** decide which path a trajectory takes -- that is
    ``rllm.stepwise_reward``, threaded in as the ``stepwise`` argument below.
    """
    group = step.info.get("group")
    return str(group) if group is not None else None


def _span_credits(step, start: int, end: int) -> list[dict]:
    """The step's credit records, each pinned to the span its action occupies.

    ``start``/``end`` are offsets into the *segment's* response, which is the
    row a merged trajectory becomes, so a credit emitted by step ``t`` reaches
    only step ``t``'s tokens even though the row holds several steps. That
    locality is the whole reason the credits exist: a merged row carries one
    scalar otherwise, and a malformed step would be indistinguishable from a
    well-formed one.

    Returns an empty list for a workflow that emits no credits, in which case
    the row simply contributes nothing under ``adv_estimator=sarl``.
    """
    credits = step.info.get("credits") or []
    return [{**record, "start": int(start), "end": int(end)} for record in credits]


def _clip_credit_spans(credits: list[dict], max_response_length: int) -> list[dict]:
    """Drop or trim spans that fall outside a right-truncated response.

    ``_pad_sequence_batch`` cuts an overlong response at ``max_response_length``,
    so a span that starts past the cut no longer refers to anything and one that
    straddles it refers to fewer tokens than the step emitted. Left unadjusted
    the estimator would write outside ``response_mask`` and assert.
    """
    clipped = []
    for record in credits:
        end = min(int(record["end"]), max_response_length)
        if int(record["start"]) >= end:
            continue
        clipped.append({**record, "end": end} if end != record["end"] else record)
    return clipped


def _process_trajectory_stepwise(trajectory: Trajectory, task_id: str, accumulated: AccumulatedData) -> int:
    """Emits one batch row per step, keyed by the step's semantic group.

    The default :func:`_process_trajectory` collapses a trajectory into a
    single row carrying the trajectory reward, which suits outcome-supervised
    agents but erases two things a hierarchically-grouped method needs: the
    per-step reward, and *which* steps are comparable to each other.

    Here each step keeps its own ``step.reward`` and gets
    ``step_id = "{task_id}_{trajectory.name}_{group}"``, where ``group`` is the
    step's ``metadata["group"]``. The trainer aliases ``step_ids`` onto verl's
    ``uid`` under ``rllm.stepwise_reward``, so GRPO normalises within
    ``(task, role)`` buckets rather than per trajectory. With ``gamma=0`` each
    step's return is its own reward, so a strategy step is compared against
    the other strategies for that task and an action step against the other
    rollouts under the same strategy.

    Steps are emitted verbatim rather than prefix-merged: methods that use
    this path build a fresh, bounded prompt per step, so consecutive steps are
    not prefix-extensions of one another and there is nothing to merge.
    """
    name = trajectory.name
    trajectory_id = f"{task_id}_{name}"
    traj_reward = 0.0 if trajectory.reward is None else trajectory.reward

    valid_steps = []
    for step_idx, step in enumerate(trajectory.steps):
        if step.model_output is None or step.model_output.prompt_ids is None:
            logger.warning(f"Step {step_idx} in trajectory {trajectory_id} has no valid model_output, skipping")
            continue
        valid_steps.append(step)

    if not valid_steps:
        return 0

    for step_idx, step in enumerate(valid_steps):
        prompt = list(step.model_output.prompt_ids)
        response = list(step.model_output.completion_ids)
        logprobs = list(step.model_output.logprobs or [])
        if logprobs and len(logprobs) != len(response):
            logprobs = logprobs + [0.0] * (len(response) - len(logprobs))

        group = _stepwise_group(step) or f"step{step_idx}"
        trainable = 0 if step.info.get("context_only") else 1
        target = step.info.get("target") or ""
        step_data = ProcessedStepData(
            prompt=torch.tensor(prompt, dtype=torch.long),
            response=torch.tensor(response, dtype=torch.long),
            mask=torch.full((len(response),), trainable, dtype=torch.long),
            step_reward=step.reward,
            step_id=f"{trajectory_id}_{group}",
            multi_modal_inputs=step.model_output.multi_modal_inputs or {},
            advantage=None,
            logprobs=logprobs or None,
            routing_matrices=_decode_routing_matrices(step.routing_matrices),
            credits=_span_credits(step, 0, len(response)),
            target=target,
        )
        accumulated.add_step(
            step_data=step_data,
            trajectory_id=trajectory_id,
            traj_reward=traj_reward,
            step_num=len(valid_steps),
            is_last=(step_idx == len(valid_steps) - 1),
            group_role=name,
            trajectory_uid=trajectory.uid,
            row_index=step_idx,
            trajectory_complete=len(valid_steps) == len(trajectory.steps),
        )

    return len(valid_steps)


def _process_trajectory(trajectory: Trajectory, task_id: str, accumulated: AccumulatedData, stepwise: bool = False) -> int:
    """Processes a trajectory and returns an AccumulatedData.

    Multi-turn trajectories whose steps form a cumulative-prefix chain
    (each step's prompt is an extension of the previous step's full sequence,
    e.g. a ReAct/tool-call agent that appends tool messages and assistant
    responses to a growing message list) are merged into a SINGLE row whose
    response is the concatenation of [A0, obs1, A1, obs2, A2, ...] with
    response_mask = 1 only on action tokens (the model's outputs at each
    turn) and 0 on observation tokens (tool messages, system messages
    inserted between turns).

    This mirrors Tinker's ``trajectory_to_datums`` representation. Combined
    with ``loss_agg_mode=seq-mean-token-mean`` it gives per-trajectory
    equal-weighted gradients regardless of step count: a 6-turn rollout
    contributes the same to the loss as a 2-turn rollout, which matches
    Tinker's per-Datum aggregation. Without merging, verl emits one row per
    step and per-trajectory weight scales with step count.

    A step that is *not* a prefix-extension of the running segment (e.g.
    the agent rebuilt its context mid-trajectory) closes the current
    segment and starts a new one — the trajectory then contributes multiple
    rows. For typical agents this never fires, so the common case is one row
    per trajectory.

    Only the **final** segment is flagged ``is_last_step``, and every segment
    reports ``step_num`` = the segment count, so that anything reading a row
    can tell a mid-trajectory segment from the one that ended the rollout.

    A merged row carries exactly one scalar reward, so per-step signals would be
    lost. Each step's ``metadata["credits"]`` is therefore recorded alongside
    the ``[start, end)`` offsets of its action within the segment's response —
    see :func:`_span_credits` — which is what lets
    ``algorithm.adv_estimator=sarl`` put a step's penalty on that step's tokens
    without splitting the row.

    Two further per-step flags ride along, both no-ops unless a workflow sets
    them. ``info["context_only"]`` puts the step's tokens in the response with
    ``response_mask = 0``, which is how a generation gets conditioned on more
    than ``data.max_prompt_length`` without training on any of it.
    ``info["target"]`` names a row built to be *read*: its log-probabilities are
    looked up under that name and it is dropped before the actor update -- see
    :mod:`rllm.trainer.verl.scoring`.

    Args:
        trajectory: Trajectory to process.
        task_id: Task identifier corresponding to the episode.
        accumulated: AccumulatedData to process the trajectory into.
        stepwise: Emit one row per agent step, each keeping its own prompt and
            its own ``Step.reward``, via :func:`_process_trajectory_stepwise`.
            Carries ``rllm.stepwise_reward``. Costs ``O(T^2)`` tokens for an
            agent whose prompt grows, which is why merging is the default.
    Returns:
        Number of rows emitted to ``accumulated`` (typically 1; >1 only if
        the trajectory's steps couldn't all be prefix-merged).
    """
    name = trajectory.name
    trajectory_id = f"{task_id}_{name}"
    if len(trajectory.steps) == 0:
        print(f"Trajectory {trajectory_id} has no steps, skipping")
        return 0

    if stepwise:
        return _process_trajectory_stepwise(trajectory, task_id, accumulated)

    traj_reward = 0.0 if trajectory.reward is None else trajectory.reward

    # Drop steps without valid model_output up-front; the merge logic below
    # assumes every entry has prompt_ids and completion_ids.
    valid_steps = []
    for step_idx, step in enumerate(trajectory.steps):
        if step.model_output is None or step.model_output.prompt_ids is None:
            logger.warning(f"Step {step_idx} in trajectory {trajectory_id} has no valid model_output, skipping")
            continue
        valid_steps.append(step)

    if not valid_steps:
        return 0

    # ------------------------------------------------------------------
    # Walk steps and merge prefix-extending steps into segments.
    # ------------------------------------------------------------------
    # A *segment* is one merged row in the batch. We accumulate response
    # tokens and a parallel mask:
    #   response = [action_tokens for step0,
    #               delta_obs_for_step1, action_tokens_step1,
    #               delta_obs_for_step2, action_tokens_step2, ...]
    #   mask     = [1*N_act0,
    #               0*N_obs1, 1*N_act1,
    #               0*N_obs2, 1*N_act2, ...]
    # The segment's prompt is the *initial* prompt of the first step in
    # that segment. ``full_seq`` tracks prompt+all-action-and-obs tokens
    # so we can detect prefix-extension on the next step.

    def _new_segment(step):
        prompt = list(step.model_output.prompt_ids)
        action = list(step.model_output.completion_ids)
        action_lp = list(step.model_output.logprobs or [])
        # If logprobs missing/short, pad to action length with zeros so
        # accumulator lists stay aligned. add_step skips logprobs entirely
        # when the list is empty, but we keep parity with action_tokens.
        if action_lp and len(action_lp) != len(action):
            action_lp = list(action_lp) + [0.0] * (len(action) - len(action_lp))
        trainable = 0 if step.info.get("context_only") else 1
        target = step.info.get("target") or ""
        return {
            "prompt": prompt,
            "response": list(action),
            "mask": [trainable] * len(action),
            "logprobs": list(action_lp),
            "full_seq": list(prompt) + list(action),
            "multi_modal": step.model_output.multi_modal_inputs or {},
            # A new segment opens its response with the action, so the span is
            # [0, len(action)).
            "credits": _span_credits(step, 0, len(action)),
            "target": target,
            # Hold the latest step that produced routing in this segment. Each step's
            # routing covers (step.prompt + step.action), and the segment is cumulative
            # by construction, so the last step's routing covers seg["full_seq"]. We
            # decode at emit time rather than per-step.
            "last_routing_step": step if step.routing_matrices else None,
        }

    def _emit(seg, step_num, is_last, row_index):
        prompt_t = torch.tensor(seg["prompt"], dtype=torch.long)
        response_t = torch.tensor(seg["response"], dtype=torch.long)
        mask_t = torch.tensor(seg["mask"], dtype=torch.long)
        last_routing_step = seg["last_routing_step"]
        routing_t = _decode_routing_matrices(last_routing_step.routing_matrices) if last_routing_step is not None else None
        # step_id is keyed by trajectory.uid (no per-segment suffix). All
        # segments of one trajectory share the same scalar advantage from
        # collect_reward_and_advantage_from_trajectory_groups (broadcast
        # mode), so collisions across segments are harmless: the dict in
        # update_dataproto_with_advantages would write the same value
        # for either key.
        step_data = ProcessedStepData(
            prompt=prompt_t,
            response=response_t,
            mask=mask_t,
            step_reward=traj_reward,
            step_id=trajectory.uid,
            multi_modal_inputs=seg["multi_modal"],
            advantage=None,
            logprobs=seg["logprobs"] if seg["logprobs"] else None,
            routing_matrices=routing_t,
            credits=seg["credits"],
            target=seg["target"],
        )
        accumulated.add_step(
            step_data=step_data,
            trajectory_id=trajectory_id,
            traj_reward=traj_reward,
            step_num=step_num,
            is_last=is_last,
            group_role=name,
            trajectory_uid=trajectory.uid,
            row_index=row_index,
            trajectory_complete=len(valid_steps) == len(trajectory.steps),
        )

    segments = []
    seg = _new_segment(valid_steps[0])
    for step in valid_steps[1:]:
        prompt_ids = list(step.model_output.prompt_ids)
        if len(prompt_ids) >= len(seg["full_seq"]) and prompt_ids[: len(seg["full_seq"])] == seg["full_seq"]:
            # Cumulative — extend the current segment.
            delta_obs = prompt_ids[len(seg["full_seq"]) :]
            action = list(step.model_output.completion_ids)
            action_lp = list(step.model_output.logprobs or [])
            if action_lp and len(action_lp) != len(action):
                action_lp = list(action_lp) + [0.0] * (len(action) - len(action_lp))

            trainable = 0 if step.info.get("context_only") else 1
            target = step.info.get("target") or ""

            # The action lands after the observation delta that precedes it.
            start = len(seg["response"]) + len(delta_obs)
            seg["credits"].extend(_span_credits(step, start, start + len(action)))
            # First non-empty name wins: a row is scoring scaffolding as a whole.
            seg["target"] = seg["target"] or target

            seg["response"].extend(delta_obs)
            seg["response"].extend(action)
            seg["mask"].extend([0] * len(delta_obs))
            seg["mask"].extend([trainable] * len(action))
            seg["logprobs"].extend([0.0] * len(delta_obs))
            seg["logprobs"].extend(action_lp)
            seg["full_seq"].extend(delta_obs)
            seg["full_seq"].extend(action)

            if step.routing_matrices is not None:
                seg["last_routing_step"] = step
        else:
            # Non-cumulative — close out current segment, start a new one.
            segments.append(seg)
            seg = _new_segment(step)

    segments.append(seg)
    for idx, segment in enumerate(segments):
        _emit(segment, step_num=len(segments), is_last=(idx == len(segments) - 1), row_index=idx)
    return len(segments)


def _process_episode(episode: Episode, task_id: str, accumulated: AccumulatedData, stepwise: bool = False) -> int:
    """Processes an episode into ``accumulated``.

    Args:
        episode: Episode to process.
        task_id: Task identifier corresponding to the episode.
        accumulated: AccumulatedData to process the episode into.
        stepwise: See :func:`_process_trajectory`.
    Returns:
        The number of batch **rows** this episode emitted — segments, not agent
        steps, on the merge path. This becomes the episode's ``repeat_counts``
        entry, which the trainer feeds to ``DataProto.sample_level_repeat`` to
        line the task batch up against these rows, so it has to count rows.
    """
    total_rows = 0

    if all(len(trajectory.steps) == 0 for trajectory in episode.trajectories):
        # termination hits before an agent finishes it's first step
        # (e.g., the initial prompt exceeds max_prompt_length or a timeout occurs)
        # we delete the episode from the batch by setting repeat_counts to 0
        print(f"Episode {episode.id} has no valid trajectories, dropping it from the batch")
        return 0

    for trajectory in episode.trajectories:
        total_rows += _process_trajectory(trajectory, task_id, accumulated, stepwise=stepwise)

    # Episode-level values, replicated across every row the episode emitted so
    # they stay parallel with the tensor columns.
    accumulated.episode_ids.extend([episode.id] * total_rows)
    accumulated.is_correct.extend([episode.is_correct] * total_rows)
    termination_reason = episode.termination_reason if episode.termination_reason is not None else TerminationReason.UNKNOWN
    accumulated.termination_reasons.extend([termination_reason] * total_rows)
    accumulated.metrics.extend([episode.metrics] * total_rows)

    return total_rows


def _process_trajectory_group(trajectory_group: TrajectoryGroup, task_id: str, accumulated: AccumulatedData, stepwise: bool = False) -> int:
    """Processes a trajectory group into ``accumulated``, returning its row count."""
    total_rows = 0
    for trajectory in trajectory_group.trajectories:
        total_rows += _process_trajectory(trajectory, task_id, accumulated, stepwise=stepwise)

    # Extend episode-level data for all rows in this trajectory group
    # TrajectoryGroup doesn't have episode-level metadata, so we use reasonable defaults
    # TODO(listar2000): check whether and how we should supplement these info from trajectory groups.
    group_id = trajectory_group.group_id if trajectory_group.group_id else task_id
    accumulated.episode_ids.extend([group_id] * total_rows)
    accumulated.is_correct.extend([False] * total_rows)  # default to False for trajectory groups
    accumulated.termination_reasons.extend([TerminationReason.UNKNOWN] * total_rows)
    accumulated.metrics.extend([{}] * total_rows)  # empty metrics for trajectory groups

    return total_rows


def _compute_merge_metrics(accumulated: AccumulatedData, total_agent_steps: int) -> dict[str, float]:
    """Per-batch metrics characterising the merge step.

    Naming matches Tinker's transform_trajectory_groups_to_datums so the
    same metric paths show up regardless of backend:

    - batch/steps_per_traj/{mean,min,max}: number of rows emitted per
      trajectory after prefix-merging. =1 for cumulative trajectories,
      >1 if a prefix break forced a split mid-trajectory.

    - batch/step_response_length/{mean,min,max}: length of the response
      region per row (action tokens + any interleaved observation tokens).
      For unmerged single-step trajectories this is just the action token
      count; for merged multi-turn it's actions + tool/observation tokens.

    - batch/action_token_ratio/{mean,min,max}: fraction of response
      tokens per row that are trainable (mask=1). =1.0 for single-step
      rows (no observations); <1.0 for merged multi-turn (the lower it
      is, the more tool/observation overhead is in the row).

    - batch/merge_compression_ratio: total agent steps ÷ total emitted
      rows. =N for a fully cumulative N-turn batch; =1 means no merging
      occurred (per-step rows, or all single-step trajectories).
    """
    if not accumulated.responses:
        return {}

    # Each row's step_id is trajectory.uid (set by _process_trajectory),
    # so counting occurrences gives rows-per-trajectory.
    from collections import Counter

    import numpy as _np

    rows_per_traj = list(Counter(accumulated.step_ids).values())
    response_lens = [int(r.numel()) for r in accumulated.responses]
    action_token_ratios = []
    for mask in accumulated.traj_mask:
        n = int(mask.numel())
        if n > 0:
            action_token_ratios.append(float(mask.sum().item()) / n)
    total_emitted_rows = len(accumulated.responses)

    return {
        "batch/steps_per_traj/mean": float(_np.mean(rows_per_traj)),
        "batch/steps_per_traj/min": int(_np.min(rows_per_traj)),
        "batch/steps_per_traj/max": int(_np.max(rows_per_traj)),
        "batch/step_response_length/mean": float(_np.mean(response_lens)),
        "batch/step_response_length/min": int(_np.min(response_lens)),
        "batch/step_response_length/max": int(_np.max(response_lens)),
        "batch/action_token_ratio/mean": float(_np.mean(action_token_ratios)) if action_token_ratios else 0.0,
        "batch/action_token_ratio/min": float(_np.min(action_token_ratios)) if action_token_ratios else 0.0,
        "batch/action_token_ratio/max": float(_np.max(action_token_ratios)) if action_token_ratios else 0.0,
        "batch/merge_compression_ratio": (total_agent_steps / total_emitted_rows if total_emitted_rows > 0 else 0.0),
    }


def transform_episodes_to_dataproto(
    episodes: list[Episode],
    rollout_engine: VerlEngine,
    max_prompt_length: int,
    max_response_length: int,
    stepwise: bool = False,
) -> DataProto:
    """
    Transforms a list of episodes (from running a rLLM workflow) into a verl-compatible DataProto.

    Args:
        episodes: List of episodes to transform.
        rollout_engine: Rollout engine that contains the tokenizer and (optional) multimodal processor.
        max_prompt_length: The maximum length of the prompts.
        max_response_length: The maximum length of the responses.
        stepwise: One row per agent step instead of per merged segment; carries
            ``rllm.stepwise_reward``. See :func:`_process_trajectory`.
    Returns:
        DataProto: The DataProto built from the episodes. Per-batch merge
        metrics (batch/steps_per_traj, batch/step_response_length) are
        stashed on ``meta_info["merge_metrics"]`` so the caller can lift
        them into trainer_state.metrics without a signature change.
    """
    tokenizer = rollout_engine.tokenizer
    processor = getattr(rollout_engine, "processor", None)

    accumulated = AccumulatedData()
    total_agent_steps = 0
    for episode in episodes:
        # Every episode gets a repeat_counts slot, including one that produced
        # nothing. The caller aligns this batch against the one it handed to the
        # workflows with DataProto.sample_level_repeat, where a count of 0 is
        # exactly how a row gets removed. Skipping the entry instead would leave
        # the list short and shift every later row onto the wrong task.
        if episode is None:
            accumulated.repeat_counts.append(0)
            continue
        task_id = episode.task_id
        # Counted separately from the row count below, and only for the merge
        # metrics: their ratio is how much the merge actually compressed.
        total_agent_steps += sum(len(traj.steps) for traj in episode.trajectories)
        accumulated.repeat_counts.append(_process_episode(episode, task_id, accumulated, stepwise=stepwise))

    if not accumulated.responses:
        # Otherwise this surfaces as "received an empty list of sequences" from
        # deep inside torch's pad_sequence.
        raise RuntimeError(f"All {len(episodes)} episodes in this batch were dropped before producing a step, so there is nothing to train on. Check the termination reasons -- max_prompt_length_exceeded usually means the task's opening prompt does not fit data.max_prompt_length.")

    assert hasattr(tokenizer, "pad_token_id"), "Tokenizer must have a pad token ID"
    pad_token_id = tokenizer.pad_token_id
    batch = _batch_tensors_and_build_data_proto(accumulated, pad_token_id, max_prompt_length, max_response_length, processor)
    batch.meta_info["merge_metrics"] = _compute_merge_metrics(accumulated, total_agent_steps)
    return batch


# TODO: extract common logic from transform_episodes_to_dataproto and transform_trajectory_groups_to_dataproto
def transform_trajectory_groups_to_dataproto(
    trajectory_groups: list[TrajectoryGroup],
    rollout_engine: VerlEngine,
    max_prompt_length: int,
    max_response_length: int,
    stepwise: bool = False,
) -> DataProto:
    """
    Transforms a list of trajectory groups (from running a rLLM workflow) into a verl-compatible DataProto.
    """
    tokenizer = rollout_engine.tokenizer
    processor = getattr(rollout_engine, "processor", None)

    accumulated = AccumulatedData()
    for trajectory_group in trajectory_groups:
        task_id = trajectory_group.task_id
        total_rows = _process_trajectory_group(trajectory_group, task_id, accumulated, stepwise=stepwise)
        accumulated.repeat_counts.append(total_rows)

    assert tokenizer is not None and hasattr(tokenizer, "pad_token_id"), "Tokenizer must have a pad token ID"
    pad_token_id = tokenizer.pad_token_id
    return _batch_tensors_and_build_data_proto(accumulated, pad_token_id, max_prompt_length, max_response_length, processor)


def update_dataproto_with_advantages(batch: DataProto, container: list[Episode] | list[TrajectoryGroup], mode: str = "broadcast") -> DataProto:
    """
    Updates a DataProto with advantages. Useful when we use rLLM-native advantage computation,
    after which we need to update the DataProto with the advantages.
    """
    # Build a step_id → advantage mapping from episodes/trajectory groups.
    # step_id format must match _process_trajectory's emit: just trajectory.uid.
    # _process_trajectory now emits one row per *trajectory* (prefix-merged
    # multi-step) rather than one row per step, so a single advantage per
    # trajectory is sufficient. In broadcast mode all steps in a trajectory
    # share the same scalar advantage from
    # collect_reward_and_advantage_from_trajectory_groups, so reading from
    # the first valid step is safe.
    adv_by_traj_uid: dict[str, float] = {}
    for item in container:
        for trajectory in item.trajectories:
            if not trajectory.steps:
                continue
            adv = next(
                (s.advantage for s in trajectory.steps if s.advantage is not None),
                0.0,
            )
            adv_by_traj_uid[trajectory.uid] = adv if isinstance(adv, float) else float(adv)

    # Match advantages to batch entries by step_id (robust to batch reordering and padding)
    n_total = len(batch.non_tensor_batch["trajectory_ids"])
    step_ids = batch.non_tensor_batch["step_ids"]
    is_pad = batch.non_tensor_batch.get("is_pad_step", np.zeros(n_total, dtype=bool))

    # step_ids in the batch are trajectory.uid values (set by _process_trajectory).
    # The scalar advantage is broadcast across response tokens by
    # _build_per_step_advantages, multiplied by response_mask which is 0
    # on observation tokens between actions — so observation tokens
    # automatically receive zero advantage in the loss.
    advantages = [0.0 if is_pad[i] else adv_by_traj_uid.get(str(step_ids[i]), 0.0) for i in range(n_total)]

    advantage_tensor = _build_per_step_advantages(batch.batch["response_mask"], advantages)
    batch.batch["advantages"] = advantage_tensor
    batch.batch["returns"] = advantage_tensor

    # TODO(listar2000): we should support `token_level_scores` from the `Step` attribute level.
    # we also need to implement the `kl_penalty` logic used in `verl`.
    if mode == "broadcast":
        batch.batch["token_level_scores"] = batch.batch["traj_rewards"]
        batch.batch["token_level_rewards"] = batch.batch["traj_rewards"]
    else:
        raise ValueError(f"Stepwise advantage mode {mode} not supported in experimental unified trainer.")

    return batch
