# Training

A single entry point, `examples.train.launch_trainer`, covers every method and environment via Hydra configuration:

- **Environment**: `+experiment.env=<alfworld|webshop|sciworld>` selects the environment client and registered dataset.
- **Method**: `rllm.workflow.name=<baseline|compaction|suffice>_workflow` selects the rollout and reward workflow, with method-specific arguments passed under `+rllm.workflow.workflow_args.*`.

## Prerequisites

1. Set up the `suffice` training environment and register the datasets ([`examples/setup/suffice/README.md`](../setup/suffice/README.md)).
2. Install the AgentGym server for the target benchmark: [ALFWorld](../setup/alfworld/README.md), [WebShop](../setup/webshop/README.md), or [SciWorld](../setup/sciworld/README.md).
3. Configure Weights & Biases (`wandb login`) if using the default `["console","wandb"]` logger, or pass `'trainer.logger=[console]'` to disable W&B.

## Methods and Scripts

Each script is named `<method>-grpo-<env>-text-<model>.sh` and automatically starts its environment server, waits for readiness, launches training on 8 GPUs, and terminates the server on exit.

| Script Prefix | Workflow | Description |
|---------------|----------|-------------|
| `baseline-grpo-…` | `baseline_workflow` | **GRPO w/o Comp.** Cumulative context (`num_histories=-1`) without compaction; rollouts exceeding the single-segment token budget are truncated. |
| `compaction-grpo-…` | `compaction_workflow` | **GRPO w/ Comp.** Cumulative context with policy-generated summaries triggered at `comp_thres` and applied immediately, supervised by outcome and format rewards only. |
| `suffice-grpo-…` | `suffice_workflow` | **SuffiCE (Ours).** Deferred summary application (`comp_horizon=3`) plus compatibility scoring (`suffice_score`) and summary token-budget penalty (`compaction_length`). |

Example commands:

```bash
# Qwen2.5-7B-Instruct
bash ./examples/train/baseline-grpo-alfworld-text-qwen2.5-7b.sh
bash ./examples/train/compaction-grpo-alfworld-text-qwen2.5-7b.sh
bash ./examples/train/suffice-grpo-alfworld-text-qwen2.5-7b.sh

# Qwen3-4B (thinking disabled)
bash ./examples/train/baseline-grpo-sciworld-text-qwen3-4b.sh
bash ./examples/train/compaction-grpo-sciworld-text-qwen3-4b.sh
bash ./examples/train/suffice-grpo-sciworld-text-qwen3-4b.sh
```

## Context and Compaction Budgets

All methods within a given backbone and environment share the same token budgets (with `1k = 1024`):

| Backbone | Budget | ALFWorld | WebShop | SciWorld |
|----------|--------|----------|---------|----------|
| **Qwen2.5-7B-Instruct** | `data.max_prompt_length` / `data.max_response_length` | 4096 / 4096 | 3072 / 3072 | 4096 / 4096 |
| | `gen_limit` | 4096 | 3072 | 4096 |
| | `comp_thres` ($B_{\mathrm{trigger}}$) | 7168 | 5120 | 7168 |
| | `comp_limit` ($B_{\mathrm{boundary}}$) / `comp_times` | 1024 / 5 | 1024 / 5 | 1024 / 5 |
| **Qwen3-4B** | `data.max_prompt_length` / `data.max_response_length` | 8192 / 8192 | 6144 / 6144 | 8192 / 8192 |
| | `gen_limit` | 4096 | 4096 | 4096 |
| | `comp_thres` ($B_{\mathrm{trigger}}$) | 14336 | 10240 | 14336 |
| | `comp_limit` ($B_{\mathrm{boundary}}$) / `comp_times` | 1024 / 5 | 1024 / 5 | 1024 / 5 |

For SuffiCE, all settings use `comp_horizon=3` ($L=3$), `compaction_length.threshold=512` ($B_{\mathrm{threshold}}$), `compaction_length.bound=1024` ($B_{\mathrm{boundary}}$), `compaction_length.weight=1.0`, `suffice_score.weight=1.0`, and `suffice_score.saturation=3.0`.

## Customizing a Run

Scripts read `MODEL_PATH`, `EXPERIMENT_NAME`, `CHECKPOINT_DIR`, and `<ENV>_API_PORT` from the environment when set, and forward any extra Hydra overrides on the command line (use `++` when overriding a `workflow_args` key already passed with `+`):

```bash
# Use a local model directory and run a 1-step smoke test without W&B
MODEL_PATH=/path/to/Qwen2.5-7B-Instruct \
bash ./examples/train/suffice-grpo-alfworld-text-qwen2.5-7b.sh \
    trainer.total_training_steps=1 \
    trainer.val_before_train=False \
    trainer.test_freq=-1 \
    trainer.save_freq=-1 \
    'trainer.logger=[console]'
```

## Outputs

Each run writes outputs under `./checkpoints/${EXPERIMENT_NAME}/`:

| Path | Contents |
|------|----------|
| `models/global_step_N/actor/huggingface/` | Saved HuggingFace model checkpoints (saved every `trainer.save_freq=50` steps; final checkpoint is `global_step_150`). |
| `episodes/{train,val}_step_N_epoch_E/` | Per-episode JSON logs with full trajectories, rewards, and metadata. |
| `hydra/` | Resolved Hydra configuration for the run. |
| `wandb/` | Weights & Biases run logs. |
