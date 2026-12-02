"""The entry point for every evaluation run, whatever the algorithm or environment.

Evaluation is the training loop stopped after its initial validation pass, so
this resolves the same two axes as ``examples/train/launch_trainer.py`` — the
environment from ``+experiment.env``, the algorithm from ``rllm.workflow.name``
— and differs only in refusing to run anything that is not an evaluation. A
workflow added to ``WORKFLOWS`` there has to be added here too.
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
    # The trainer checks `val_only` *inside* the `val_before_train` branch, so
    # `val_only=True` with `val_before_train=False` does not evaluate and exit —
    # it falls through into real training, overwriting the checkpoint being
    # measured. Both flags are stated by the evaluate scripts; refuse the run
    # rather than let an override turn it into training.
    if not (config.trainer.val_before_train and config.trainer.val_only):
        raise ValueError(
            "Evaluation needs trainer.val_before_train=True and trainer.val_only=True, got "
            f"val_before_train={config.trainer.val_before_train}, val_only={config.trainer.val_only}. "
            "The loop only honours val_only when val_before_train is on, so this run would train instead."
        )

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

    # The train split is still loaded: `AgentTrainer` feeds it to
    # `data.train_files`, which verl builds a dataloader from before it reaches
    # the validation pass, even on a run that never trains.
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
