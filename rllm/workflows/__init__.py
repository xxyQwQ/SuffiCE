"""Engine module for rLLM.

This module contains the core execution infrastructure for agent trajectory rollout.
"""

from .workflow import TerminationEvent, TerminationReason, Workflow

__all__ = [
    "Workflow",
    "TerminationReason",
    "TerminationEvent",
    "TimingTrackingMixin",
    "BaselineWorkflow",
    "CompactionWorkflow",
    "SufficeWorkflow",
]


def __getattr__(name):
    if name == "TimingTrackingMixin":
        from .timing_mixin import TimingTrackingMixin as _Mixin

        return _Mixin
    if name == "BaselineWorkflow":
        from .baseline_workflow import BaselineWorkflow as _Baseline

        return _Baseline
    if name == "CompactionWorkflow":
        from .compaction_workflow import CompactionWorkflow as _Compaction

        return _Compaction
    if name == "SufficeWorkflow":
        from .suffice_workflow import SufficeWorkflow as _Suffice

        return _Suffice
    raise AttributeError(name)
