"""The entry point for every training run, whatever the algorithm or environment.

A launch varies along two axes, and both are read from config rather than baked
into a per-algorithm launcher:

- **environment** — ``+experiment.env``, which picks the env class and the
  registered dataset that goes with it.
- **algorithm** — ``rllm.workflow.name``, which picks the workflow that defines
  the rollout and its rewards.

Nothing method-specific lives here. A workflow's own knobs, including the env's
``use_decay`` reward shape, are passed by the train script under
``+rllm.workflow.workflow_args.*``; see ``examples/train/README.md``.

``examples/evaluate/launch_trainer.py`` is the counterpart for evaluation runs.
It resolves the same two axes, so a workflow added below has to be added there
too.
"""

import hydra
from omegaconf import OmegaConf

from rllm.data.dataset import DatasetRegistry
from rllm.trainer.agent_trainer import AgentTrainer
from rllm.environments.alfworld.alfworld_text import AlfworldTextEnv
from rllm.environments.sciworld.sciworld_text import SciworldTextEnv
from rllm.environments.webshop.webshop_text import WebshopTextEnv
from rllm.workflows.baseline_workflow import BaselineWorkflow
from rllm.workflows.compaction_workflow import CompactionWorkflow
from rllm.workflows.suffice_workflow import SufficeWorkflow

ENVIRONMENTS = {
    "alfworld": (AlfworldTextEnv, "alfworld_text"),
    "sciworld": (SciworldTextEnv, "sciworld_text"),
    "webshop": (WebshopTextEnv, "webshop_text"),
}

# Imported eagerly rather than resolved through
# ``rllm.trainer.env_agent_mappings.WORKFLOW_CLASS_MAPPING``: that registry
# swallows an ImportError into a missing key, which would surface here as an
# unknown-workflow error instead of the traceback that explains it.
WORKFLOWS = {
    "baseline_workflow": BaselineWorkflow,
    "compaction_workflow": CompactionWorkflow,
    "suffice_workflow": SufficeWorkflow,
}


@hydra.main(config_path="pkg://rllm.trainer.config", config_name="agent_ppo_trainer", version_base=None)
def main(config):
    env = config.experiment.env
    if env not in ENVIRONMENTS:
        raise ValueError(f"Environment {env!r} is unsupported, pick one of {sorted(ENVIRONMENTS)}.")
    env_cls, dataset_name = ENVIRONMENTS[env]

    workflow = config.rllm.workflow.name
    if workflow not in WORKFLOWS:
        raise ValueError(f"Workflow {workflow!r} is unsupported, pick one of {sorted(WORKFLOWS)}.")
    workflow_cls = WORKFLOWS[workflow]

    workflow_args = OmegaConf.to_container(config.rllm.workflow.workflow_args, resolve=True)
    workflow_args["env_cls"] = env_cls

    train_dataset = DatasetRegistry.load_dataset(dataset_name, "train")
    val_dataset = DatasetRegistry.load_dataset(dataset_name, "test")
    if train_dataset is None or val_dataset is None:
        raise ValueError("The dataset is empty.")

    trainer = AgentTrainer(
        workflow_class=workflow_cls,
        workflow_args=workflow_args,
        config=config,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
    )
    trainer.train()


if __name__ == "__main__":
    main()
