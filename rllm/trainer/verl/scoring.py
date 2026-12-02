"""Credits that only the log-probability forward can compute.

A credit record normally reaches the trainer with its value already in it: the
workflow knew the task return, the format verdict and the generation's length
while the rollout was running. Some quantities do not exist until the batch has
been through the actor. The case this was built for scores a candidate summary by
the log-probability the policy still assigns the turns the rollout actually went
on to take, reading that summary in place of the history it replaces — and that
is not a number any rollout can produce.

Such a record arrives **pending**: ``value`` is ``None`` and ``pending`` names the
two rows the value is the difference of::

    {"name": "suffice_score", "value": None, "weight": 1.0, "level": "step",
     "centralize": True, "normalize": True, "saturation": 3.0,
     "pending": {"source": "<rollout>/0/source", "target": "<rollout>/0/target",
                 "horizon": 3}}

A named row resolves to the mean over its **last ``horizon`` turns** of the mean
log-probability of the turn's tokens, and the value is ``source`` minus
``target``. A turn is a contiguous run of ``response_mask == 1``: the actions
being read are masked in and everything between them out, so the runs *are* the
turns, in order, and nothing has to travel with a row but its name. A row that
came back with fewer runs than ``horizon`` — right-truncated at
``max_response_length`` — resolves nothing rather than a mean over a subset.

The per-turn mean comes first so a long reasoning trace does not dominate a short
one by token count alone.

A named row is not always a throwaway. Naming a row and building one only to
be read are different things, and the target is usually the former: the window
it covers is the tail of a segment the rollout trains on anyway, so its
log-probabilities are already being computed and a second row would duplicate
them. What is dropped after resolution is the rows that **carry no credits** --
those are the ones that exist only to be read, and training on them would weight
replayed tokens as if the policy had just produced them.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch
from verl.protocol import DataProto

from rllm.trainer.verl.advantage import group_key

LOG_PROB_KEY = "old_log_probs"


def _valid_rows(batch: DataProto) -> np.ndarray:
    """Row indices that are neither padding nor duplicates of it.

    ``_pad_dataproto_to_world_size`` repeats real rows to reach a divisor and
    flags the copies, and a copy shares its non-tensor entries *by reference*
    with the row it came from. Visiting both would resolve the same record twice
    and would make a scoring row's name look ambiguous.
    """
    targets = batch.non_tensor_batch["targets"]
    is_pad = batch.non_tensor_batch.get("is_pad_step", np.zeros(len(targets), dtype=bool))
    return np.flatnonzero(~np.asarray(is_pad, dtype=bool))


def _turn_means(mask: torch.Tensor, log_probs: torch.Tensor) -> list[float]:
    """The mean log-probability of each masked run, in order.

    A scoring row alternates trained-on actions with masked-out observations, so
    a run of ``response_mask == 1`` is exactly one replayed turn.
    """
    flags = np.concatenate(([False], np.asarray(mask.detach().cpu().numpy(), dtype=bool), [False]))
    edges = np.flatnonzero(flags[1:] != flags[:-1])
    return [float(log_probs[start:end].mean()) for start, end in zip(edges[0::2], edges[1::2], strict=True)]


def _scoring_rows(batch: DataProto, rows: np.ndarray) -> dict[str, list[float]]:
    """Every scoring row's per-turn means, as ``target -> [mean per turn]``.

    A name published by two rows maps to the empty list rather than to whichever
    was seen last, since one of the two would be scoring the wrong candidate; so
    does a row with no trained-on token. Both read as unresolvable below.
    """
    targets = batch.non_tensor_batch["targets"]
    response_mask = batch.batch["response_mask"]
    log_probs = batch.batch[LOG_PROB_KEY]

    turns: dict[str, list[float]] = {}
    for i in rows:
        target = str(targets[i] or "")
        if not target:
            continue
        turns[target] = [] if target in turns else _turn_means(response_mask[i], log_probs[i])
    return turns


def _row_mean(name: str | None, horizon: int, turns: dict[str, list[float]]) -> float | None:
    """One named row's mean over its last ``horizon`` turns, or ``None``.

    The tail rather than the whole row, because the target is a segment the
    rollout trains on and the window is only its last few turns; a row built to be
    read holds exactly the window and the tail is all of it.

    Unresolved rather than approximated when the row is missing, its name is
    ambiguous, or it came back with fewer turns than the record asked for. A
    record is only comparable to the rest of its group if it covers the whole
    window, so one covering a subset has to leave the group rather than quietly
    mean over less.

    A horizon of 0 is unresolved too, and has to be rejected before the slice:
    ``len(means) < 0`` is never true and ``means[-0:]`` is the whole row, so a
    record whose window ended up empty would otherwise score over every turn of
    the rollout rather than over nothing.
    """
    means = turns.get(str(name or ""))
    if not means or horizon <= 0 or len(means) < horizon:
        return None
    return float(np.mean(means[-horizon:]))


def _resolve(pending: dict, turns: dict[str, list[float]]) -> float | None:
    """The two rows' difference, or ``None`` when either cannot supply its half."""
    horizon = int(pending["horizon"])
    source = _row_mean(pending["source"], horizon, turns)
    target = _row_mean(pending["target"], horizon, turns)
    if source is None or target is None:
        return None
    return source - target


def resolve_pending_credits(batch: DataProto) -> tuple[DataProto, dict[str, float]]:
    """Fill in every pending credit off the log-probabilities, then drop scoring rows.

    Runs between ``compute_log_prob`` and the advantage, so the values it writes
    come from the same weights and the same numerical path the actor update will
    use. A no-op — down to not touching the batch — for a workflow that names no
    scoring rows, which is every workflow that ships here.

    Args:
        batch: Must carry ``old_log_probs``, ``response_mask`` and the
            ``targets`` column the transform builds.

    Returns:
        The batch with the scoring rows removed, and the ``scoring/*`` metrics.
    """
    if "targets" not in batch.non_tensor_batch:
        return batch, {}

    rows = _valid_rows(batch)
    turns = _scoring_rows(batch, rows)
    if not turns:
        return batch, {}

    credits = batch.non_tensor_batch["credits"]
    values: dict[str, list[float]] = defaultdict(list)
    groups: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    unresolved: dict[str, int] = defaultdict(int)

    for i in rows:
        kept = []
        for record in credits[i]:
            pending = record.get("pending")
            if pending is None:
                kept.append(record)
                continue
            value = _resolve(pending, turns)
            if value is None:
                # Dropped rather than kept at some stand-in value, so the record
                # stays out of its group's mean as well as out of the loss. The
                # tokens it would have covered keep their other sources, so
                # `credit/coverage` is unaffected.
                unresolved[record["name"]] += 1
                continue
            record["value"] = value
            record.pop("pending")
            kept.append(record)
            values[record["name"]].append(value)
            groups[record["name"]][group_key(record)].append(value)
        credits[i][:] = kept

    metrics = _scoring_metrics(values, groups, unresolved)

    targets = batch.non_tensor_batch["targets"]
    # Named and carrying no credits: the row exists only to be read. A named row
    # that does carry them is a training row whose turns something else quoted,
    # and dropping it would delete the rollout it came from.
    is_scoring = np.array([bool(str(target or "")) and not len(credits[i]) for i, target in enumerate(targets)], dtype=bool)
    metrics["scoring/scorer_rows"] = float(int(is_scoring.sum()))
    if is_scoring.any():
        batch = batch.select_idxs(np.flatnonzero(~is_scoring))
        # Set before the rows were dropped, and read by the throughput metrics.
        batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()

    return batch, metrics


def _scoring_metrics(values: dict[str, list[float]], groups: dict[str, dict[str, list[float]]], unresolved: dict[str, int]) -> dict[str, float]:
    """What to watch: the values themselves, and whether their groups can separate.

    A group with no spread contributes nothing whatever its values are — a
    centered credit whose members all agree is exactly zero — so ``group_spread``
    is the fraction of snapshots that produced a gradient at all, and the first
    number to read on a run that trains but does not move.
    """
    metrics: dict[str, float] = {}
    for name, resolved in values.items():
        metrics[f"scoring/{name}/value"] = float(np.mean(resolved))
        metrics[f"scoring/{name}/records"] = float(len(resolved))
        metrics[f"scoring/{name}/unresolved"] = float(unresolved.get(name, 0))

        sizes = [len(members) for members in groups[name].values()]
        spread = [1.0 if len(members) > 1 and float(np.std(members)) > 0.0 else 0.0 for members in groups[name].values()]
        metrics[f"scoring/{name}/groups"] = float(len(sizes))
        metrics[f"scoring/{name}/group_size"] = float(np.mean(sizes))
        metrics[f"scoring/{name}/group_spread"] = float(np.mean(spread))

    for name, count in unresolved.items():
        metrics.setdefault(f"scoring/{name}/unresolved", float(count))
    return metrics
