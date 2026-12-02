"""Env / agent / workflow class lookup tables.

Used by the ``rllm.trainer.agent_trainer.AgentTrainer`` path to resolve
config strings (``env.name``, ``agent.name``, ``workflow.name``) to
concrete classes for the AgentGym environments and workflows.
"""


def safe_import(module_path, class_name):
    try:
        module = __import__(module_path, fromlist=[class_name])
        return getattr(module, class_name)
    except (ImportError, AttributeError, ModuleNotFoundError):
        return None


# One class per environment; the reward variant is a constructor flag on it
# (`use_decay`), not a separate registry entry.
ENV_CLASSES: dict = {
    "alfworld": safe_import("rllm.environments.alfworld.alfworld_text", "AlfworldTextEnv"),
    "webshop": safe_import("rllm.environments.webshop.webshop_text", "WebshopTextEnv"),
    "sciworld": safe_import("rllm.environments.sciworld.sciworld_text", "SciworldTextEnv"),
}
AGENT_CLASSES: dict = {}

WORKFLOW_CLASSES = {
    "baseline_workflow": safe_import("rllm.workflows.baseline_workflow", "BaselineWorkflow"),
    "compaction_workflow": safe_import("rllm.workflows.compaction_workflow", "CompactionWorkflow"),
    "suffice_workflow": safe_import("rllm.workflows.suffice_workflow", "SufficeWorkflow"),
}

# Filter out None values for unavailable imports
ENV_CLASS_MAPPING = {k: v for k, v in ENV_CLASSES.items() if v is not None}
AGENT_CLASS_MAPPING = {k: v for k, v in AGENT_CLASSES.items() if v is not None}
WORKFLOW_CLASS_MAPPING = {k: v for k, v in WORKFLOW_CLASSES.items() if v is not None}
