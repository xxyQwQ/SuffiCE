"""Credit rewards and token GAE over complete, possibly segmented trajectories.

Context rebuilds are not terminal transitions. We gather only generated tokens
in trajectory order, run verl's GAE once on that sequence, and scatter the
results back to the original rows. Critic forwards still use each row's actual
context; its first response value is the value *before* generating that token.

These workflows collect complete finite-budget episodes: environment completion
and exhaustion of the task's interaction/token budget both have zero tail value.
Partial rollout chunks requiring an unobserved continuation state are not
supported here. Missing rows and failed steps are errors, not new episode
boundaries. A row the transform cut to its length budget is used as cut, the
same as under SARL: its credit spans were already clipped to what remains.
"""

import math
from collections import defaultdict

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from verl.protocol import DataProto
from verl.trainer.ppo.core_algos import compute_gae_advantage_return


def trajectory_rows(batch: DataProto) -> list[list[int]]:
    """Validate complete trajectories and recover order after batch balancing."""
    meta = batch.non_tensor_batch
    required = ("episode_ids", "trajectory_uids", "row_indices", "step_nums", "is_last_step", "trajectory_complete")
    missing = [key for key in required if key not in meta]
    if missing:
        raise ValueError(f"Trajectory GAE requires transform metadata: {missing}")
    groups = defaultdict(list)
    is_pad = meta.get("is_pad_step", np.zeros(len(batch), dtype=bool))
    is_valid = meta.get("is_valid", np.ones(len(batch), dtype=bool))
    reasons = meta.get("termination_reasons", [""] * len(batch))
    for i in range(len(batch)):
        if is_pad[i]:
            continue
        if not meta["trajectory_uids"][i]:
            raise ValueError("Trajectory GAE requires a nonempty trajectory UID")
        groups[(str(meta["episode_ids"][i]), str(meta["trajectory_uids"][i]))].append(i)

    ordered = []
    for key, rows in groups.items():
        rows.sort(key=lambda i: int(meta["row_indices"][i]))
        indices = [int(meta["row_indices"][i]) for i in rows]
        if indices != list(range(len(rows))) or any(int(meta["step_nums"][i]) != len(rows) for i in rows):
            raise ValueError(f"Incomplete or duplicate rows in trajectory {key}: {indices}")
        if [bool(meta["is_last_step"][i]) for i in rows] != [False] * (len(rows) - 1) + [True]:
            raise ValueError(f"Invalid terminal row in trajectory {key}")
        for i in rows:
            if not meta["trajectory_complete"][i] or not is_valid[i]:
                raise ValueError(f"Trajectory {key} contains a missing/invalid step; cannot compute GAE across it")
            if reasons[i] in ("error", "timeout"):
                raise ValueError(f"Trajectory {key} ended in error/timeout, not a finite-budget terminal state")
        ordered.append(rows)
    return ordered


@torch.no_grad()
def credits_to_token_rewards(batch: DataProto) -> torch.Tensor:
    """Map step credits to step ends, and each trajectory credit to its end once.

    Only raw value, weight and level define PPO rewards. The SARL-specific group
    centering, std normalization and advantage saturation are intentionally not
    applied: PPO's baseline is its critic. Step.reward is a reporting scalar and
    is never used as a fallback (it may already broadcast/clamp the outcome).
    """
    mask = batch.batch["response_mask"].bool()
    rewards = torch.zeros_like(mask, dtype=torch.float32)
    credits = batch.non_tensor_batch["credits"]
    for rows in trajectory_rows(batch):
        terminal = next(((i, int(mask[i].nonzero()[-1])) for i in reversed(rows) if mask[i].any()), None)
        if terminal is None:
            raise ValueError("Trajectory GAE received a trajectory with no generated tokens")
        sources = {}
        outcomes = {}
        has_credits = False
        for i in rows:
            for record in credits[i]:
                has_credits = True
                name, level = record["name"], record["level"]
                if level not in ("step", "trajectory"):
                    raise ValueError(f"Unsupported credit level {level!r} for {name}")
                weight = float(record["weight"])
                if not math.isfinite(weight):
                    raise ValueError(f"Nonfinite credit weight for {name}")
                spec = (level, weight)
                if name in sources and sources[name] != spec:
                    raise ValueError(f"Inconsistent credit specification for {name}")
                sources[name] = spec
                if weight == 0:
                    continue
                if record.get("value") is None:
                    raise ValueError(f"Unresolved credit {name}; resolve pending credits before GAE")
                value = float(record["value"])
                if not math.isfinite(value):
                    raise ValueError(f"Nonfinite credit value for {name}")
                if level == "trajectory":
                    if name in outcomes and outcomes[name] != value:
                        raise ValueError(f"Inconsistent trajectory credit value for {name}")
                    outcomes[name] = value
                else:
                    start, end = int(record["start"]), int(record["end"])
                    if not 0 <= start < end <= mask.shape[1]:
                        raise ValueError(f"Invalid credit span for {name}: [{start}, {end})")
                    positions = mask[i, start:end].nonzero().flatten()
                    if not len(positions):
                        raise ValueError(f"Step credit {name} has no generated token to reward")
                    rewards[i, start + int(positions[-1])] += weight * value
        if not has_credits:
            raise ValueError("Trajectory GAE requires credit records; Step.reward/traj_rewards are not PPO rewards")
        for name, value in outcomes.items():
            rewards[terminal] += sources[name][1] * value
    return rewards


@torch.no_grad()
def compute_trajectory_gae(batch: DataProto, gamma: float, lam: float) -> DataProto:
    """GAE across rows, skipping observations without discounting through them.

    The packed batch has one row per actual trajectory, never one per context
    segment. This carries both nextvalues and lastgaelam across every rebuild.
    verl whitens advantages over all valid generated tokens; returns are computed
    before whitening. Padding/observation positions are zero in both outputs.
    """
    if not 0 <= gamma <= 1 or not 0 <= lam <= 1:
        raise ValueError("GAE gamma and lambda must be in [0, 1]")
    mask = batch.batch["response_mask"].bool()
    rewards = batch.batch["token_level_rewards"]
    values = batch.batch["values"]
    groups = trajectory_rows(batch)
    flat_indices = []
    for rows in groups:
        indices = torch.cat([mask[i].nonzero().flatten() + i * mask.shape[1] for i in rows])
        if not len(indices):
            raise ValueError("Trajectory GAE received a trajectory with no generated tokens")
        flat_indices.append(indices)
    if not flat_indices:
        raise ValueError("Trajectory GAE received no valid trajectories")
    packed_rewards = pad_sequence([rewards.flatten()[idx] for idx in flat_indices], batch_first=True)
    packed_values = pad_sequence([values.flatten()[idx] for idx in flat_indices], batch_first=True)
    packed_mask = pad_sequence([torch.ones_like(idx, dtype=values.dtype) for idx in flat_indices], batch_first=True)
    # masked_whiten uses sample variance and cannot normalize a singleton.
    # A single generated token has zero centered advantage; its return remains
    # the unnormalized reward target.
    if sum(len(idx) for idx in flat_indices) == 1:
        advantages, returns = torch.zeros_like(packed_rewards), packed_rewards.clone()
    else:
        advantages, returns = compute_gae_advantage_return(packed_rewards, packed_values, packed_mask, gamma, lam)
    output_advantages = torch.zeros_like(rewards)
    output_returns = torch.zeros_like(rewards)
    for i, idx in enumerate(flat_indices):
        output_advantages.view(-1)[idx] = advantages[i, :len(idx)]
        output_returns.view(-1)[idx] = returns[i, :len(idx)]
    batch.batch["advantages"] = output_advantages
    batch.batch["returns"] = output_returns
    return batch
