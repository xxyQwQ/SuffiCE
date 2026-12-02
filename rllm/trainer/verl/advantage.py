"""Multi-source, span-local advantage estimation (``algorithm.adv_estimator=sarl``).

verl's estimators take ``token_level_rewards``, a ``[bs, T]`` tensor holding a
single scalar at ``resp_len - 1``, so they structurally cannot carry K reward
sources times per-step values. This estimator reads the credit records a
workflow hung off each ``Step`` instead, which the transform has paired with the
token span of the step that emitted them, and writes advantages directly.

A credit record is a plain dict, built inline by the workflow::

    {"name": "format", "value": -1.0, "weight": 0.1, "level": "step", "centralize": True, "normalize": True}

- **name** identifies the reward source. Records sharing a name are compared
  against each other, and it is the key the source's metrics are reported under.
- **group** overrides *only* the first of those, for a source whose comparison is
  finer than its identity. Optional, defaulting to ``name``.
- **value** is the raw reward, on whatever scale the source naturally has. It is
  what the group statistics are taken over, so it must not carry the weight. It
  may arrive as ``None`` from a workflow that cannot know it until the batch has
  been through the actor, in which case
  :mod:`rllm.trainer.verl.scoring` has to have filled it in by the time this runs.
- **weight** is what the source is worth — part of the method, so it is set by
  the workflow and nothing on this side configures it. It multiplies the
  **advantage**, after baselining and scaling, never the reward. Folding it into
  ``value`` instead is a no-op under ``normalize``, where λ cancels exactly
  between numerator and σ, and only accidentally equivalent otherwise.
- **level** is ``"step"`` (this step alone) or ``"trajectory"`` (the same value
  on every step of the rollout, i.e. the usual outcome broadcast).
- **centralize** subtracts the mean of ``value`` over the ``(task_id, name)``
  group. Off means the raw value is used.
- **normalize** divides by that group's standard deviation. A group with no
  spread — one member, or members that all agree — divides by 1.
- **saturation** bounds the result of those two to ``[-saturation, saturation]``, for
  a source whose raw value is unbounded. Optional; applied *after* centering and
  scaling, so the bound is in units of the group's own spread, not the source's.

The last two are independent, so a source picks any of the four combinations.
Every shipped source turns both on, which is GRPO as published applied per
source; ``centralize`` alone is Dr. GRPO's scaling, and neither leaves a bounded
penalty on its own raw scale. The transform adds ``start`` / ``end`` — the
offsets of the emitting step's action tokens within its row's response.

For row ``i`` and token ``u``::

    A[i, u] = Σ_{c : u ∈ span(c)}  λ(c) · (value(c) − b(c)) / s(c)

Three properties are deliberate:

- **Std normalisation is per source**, and the shipped specs turn it on, so each
  source gets the original GRPO scaling for itself alone. What that costs is
  worth knowing before copying the setting: dividing a source by its own group
  std targets ``Σ_k J_k / σ_k`` — a reweighting that drifts with batch
  statistics and *amplifies* a source as the model masters it (σ → 0, guarded
  only where the spread is exactly zero), where ``centralize`` alone plus the
  workflow's fixed weights target the fixed objective ``Σ_k λ_k J_k``.
- **Summing per-source advantages is valid by linearity**, not by any
  independence assumption: ``∇J = Σ_k λ_k ∇J_k``, and each term may carry its
  own baseline (or none — a baseline reduces variance, it is not needed for
  unbiasedness). Correlation between sources affects only the variance.
- **A span decides which tokens a credit reaches, not how much each one gets.**
  Every token in the span carries the full ``λ(value − b) / s``, exactly as GRPO puts
  the whole return on every response token — so a trajectory-level credit
  covering a rollout's actions is elementwise identical to GRPO, and every other
  source is on that same per-token scale. Dividing by the span length instead
  would make a rollout's weight depend on how verbose its actions happened to
  be, which has nothing to do with how well it did.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch
from verl.protocol import DataProto

TRAJECTORY = "trajectory"
EPSILON = 1e-6


def _rollout_keys(batch: DataProto) -> tuple[list[tuple[str, str]], list[str]]:
    """Per-row rollout identity and task identity.

    ``trajectory_ids`` is ``{task_id}_{name}``, shared by the ``rollout.n``
    rollouts of a task, so it does not identify a rollout on its own;
    ``episode_ids`` is ``{task_id}:{rollout_idx}``, which does. The pair also
    keeps multi-trajectory episodes apart. Kept as python tuples rather than a
    numpy array so they stay hashable.
    """
    trajectory_ids = batch.non_tensor_batch["trajectory_ids"]
    episode_ids = batch.non_tensor_batch["episode_ids"]
    rollouts = [(str(t), str(e)) for t, e in zip(trajectory_ids, episode_ids, strict=True)]
    tasks = [str(e).split(":")[0] for e in episode_ids]
    return rollouts, tasks


def group_key(record: dict) -> str:
    """What a record is centered within, which need not be what it reports as.

    ``name`` has to be stable across the batch, since it is the key a source's
    metrics accumulate under; a per-snapshot name would spray one metric path per
    snapshot and none of them would be comparable step to step. The comparison a
    method wants can be much finer than that. A method that resamples N
    candidates at one snapshot and compares them against each other alone needs
    every snapshot to be its own group while all of them keep reporting under one
    name — which is the whole of what ``group`` is for, and what makes a shared
    reference term redundant (see :mod:`rllm.trainer.verl.scoring`).

    Shared with :mod:`rllm.trainer.verl.scoring`, which reports per-group
    diagnostics for the credits it fills in.
    """
    return str(record.get("group") or record["name"])


def _spread(values: list[float]) -> float:
    """The divisor a ``normalize`` record uses: the group's std, guarded.

    Sample std, as verl's GRPO takes it. A group of one, or one whose members
    all agree, has no spread and divides by 1 instead; verl divides by its
    epsilon there, which is elementwise identical for a centralized credit
    (the numerator is zero too) and merely finite for one that is not.
    """
    if len(values) < 2:
        return 1.0
    std = float(np.std(values, ddof=1))
    return std + EPSILON if std > 0.0 else 1.0


def _group_statistics(batch: DataProto, valid: np.ndarray, tasks: list[str], rollouts: list[tuple[str, str]]) -> dict[tuple[str, str], tuple[float, float]]:
    """Mean and spread of ``value`` per ``(task_id, group)`` group, over de-duplicated rollouts.

    A trajectory-level credit is emitted on every step of a rollout, and a
    rollout may span several rows, so the same value would otherwise be counted
    once per step. De-duplicating by ``(rollout, name)`` gives a group with
    exactly ``rollout.n`` members — the group GRPO is meant to average over.

    Taken over the raw ``value``, since the weight is applied to the advantage
    these statistics produce rather than to the reward they are taken over.
    """
    credits = batch.non_tensor_batch["credits"]
    values: dict[tuple[str, str], list[float]] = defaultdict(list)
    seen: set[tuple] = set()

    for i in np.flatnonzero(valid):
        for record in credits[i]:
            if not (record["centralize"] or record["normalize"]):
                continue
            if record["level"] == TRAJECTORY:
                key = (rollouts[i], record["name"])
                if key in seen:
                    continue
                seen.add(key)
            values[(tasks[i], group_key(record))].append(float(record["value"]))

    return {key: (float(np.mean(vals)), _spread(vals)) for key, vals in values.items()}


def compute_sarl_advantage(batch: DataProto) -> tuple[DataProto, dict[str, float]]:
    """Write ``advantages``/``returns`` from the batch's credit records.

    Args:
        batch: Must carry ``response_mask`` and the ``credits`` non-tensor
            column the transform builds.

    Returns:
        The batch, and the ``credit/*`` metrics to log.
    """
    if "credits" not in batch.non_tensor_batch:
        raise KeyError("adv_estimator=sarl needs the 'credits' column; it is built by rllm.trainer.verl.transform, so this batch did not come through transform_episodes_to_dataproto.")

    response_mask = batch.batch["response_mask"]
    credits = batch.non_tensor_batch["credits"]
    is_pad = batch.non_tensor_batch.get("is_pad_step", np.zeros(len(credits), dtype=bool))
    valid = ~np.asarray(is_pad, dtype=bool)

    rollouts, tasks = _rollout_keys(batch)
    _assert_every_value_is_known(credits, valid)
    statistics = _group_statistics(batch, valid, tasks, rollouts)

    advantages = torch.zeros_like(response_mask, dtype=torch.float32)
    covered = torch.zeros_like(response_mask, dtype=torch.bool)
    absolute: dict[str, float] = defaultdict(float)

    for i in np.flatnonzero(valid):
        for record in credits[i]:
            start, end = int(record["start"]), int(record["end"])
            if end <= start:
                continue
            covered[i, start:end] = True

            mean, spread = statistics.get((tasks[i], group_key(record)), (0.0, 1.0))
            baseline = mean if record["centralize"] else 0.0
            scale = spread if record["normalize"] else 1.0
            standardized = (float(record["value"]) - baseline) / scale
            # Saturated here rather than on `value`, so a source with no absolute
            # scale of its own is still bounded -- in units of its group's
            # spread, which is the same across sources, envs and iterations.
            saturation = record.get("saturation")
            if saturation is not None:
                standardized = min(max(standardized, -float(saturation)), float(saturation))
            per_token = float(record["weight"]) * standardized

            if per_token != 0.0:
                advantages[i, start:end] += per_token
            # Registered even at zero so a source the workflow weighted to
            # nothing reports 0.0 rather than vanishing from the metrics.
            absolute[record["name"]] += abs(per_token) * (end - start)

    trainable = response_mask.bool() & torch.from_numpy(valid)[:, None]
    _assert_spans_are_sound(covered, trainable, torch.from_numpy(~valid), advantages)

    advantages = advantages * response_mask
    batch.batch["advantages"] = advantages
    batch.batch["returns"] = advantages

    num_trainable = int(trainable.sum())
    metrics = {f"credit/{name}/mean_abs_advantage": value / num_trainable for name, value in absolute.items()} if num_trainable else {}
    metrics["credit/coverage"] = float((covered & trainable).sum()) / num_trainable if num_trainable else 0.0
    return batch, metrics


def _assert_every_value_is_known(credits: np.ndarray, valid: np.ndarray) -> None:
    """A pending credit that nothing filled in would train on a garbage number.

    ``value=None`` is how a workflow says the quantity does not exist until the
    batch has been through the actor. :func:`rllm.trainer.verl.scoring.resolve_pending_credits`
    is what fills it, and it either resolves a record or drops it — so one
    surviving to here means the trainer never ran the scoring pass, or ran it on
    a different batch.
    """
    for i in np.flatnonzero(valid):
        for record in credits[i]:
            if record.get("value") is None:
                raise AssertionError(f"credit source {record['name']!r} on row {int(i)} is still pending its value; rllm.trainer.verl.scoring.resolve_pending_credits has to run between compute_log_prob and the advantage.")


def _assert_spans_are_sound(covered: torch.Tensor, trainable: torch.Tensor, padded: torch.Tensor, advantages: torch.Tensor) -> None:
    """Two silent failure modes, guarded rather than left to the tests.

    A span that escapes ``response_mask`` trains on observation tokens, and a
    padded row that receives credit trains on a duplicated row. Neither raises
    on its own — multiplying by the mask would quietly discard the first and
    hide the second — so both are checked here.
    """
    escaped = covered & ~trainable
    if bool(escaped.any()):
        rows = torch.nonzero(escaped.any(dim=1)).flatten().tolist()
        raise AssertionError(f"credit spans reach {int(escaped.sum())} token(s) outside response_mask on rows {rows[:8]}; the transform's span offsets disagree with the row it built, so training would run on environment text.")

    if bool(padded.any()) and bool(advantages[padded].any()):
        rows = torch.nonzero(advantages[padded].any(dim=1)).flatten().tolist()
        raise AssertionError(f"padded rows {rows[:8]} received credit; they are duplicates of real rows and would be trained on twice.")
