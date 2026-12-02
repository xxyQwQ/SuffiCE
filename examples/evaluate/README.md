# Evaluation

Evaluation runs the validation pass over the held-out test split via `examples.evaluate.launch_trainer`, which resolves `+experiment.env` and `rllm.workflow.name` identically to training and requires both `trainer.val_before_train=True` and `trainer.val_only=True` so an override cannot accidentally trigger training.

## Prerequisites

1. A trained checkpoint (or a base HuggingFace model to evaluate untrained performance).
2. The `suffice` environment, registered datasets, and the target AgentGym environment server: [ALFWorld](../setup/alfworld/README.md), [WebShop](../setup/webshop/README.md), or [SciWorld](../setup/sciworld/README.md).

## Scripts

Every training script in [`examples/train/`](../train/README.md) has a matching evaluation script of the same name here. By default, each script:

- Evaluates `./checkpoints/train-<name>/models/global_step_150/actor/huggingface` on 1 GPU (`trainer.n_gpus_per_node=1`).
- Runs 3 stochastic evaluation repeats (`SEEDS="1 2 3"`, `val_kwargs.temperature=0.7`, `top_p=0.8`, `top_k=20`), starting and stopping a clean environment server for each repeat.
- Mirrors the rollout and budget settings of its training counterpart. For SuffiCE, deferred summary application (`comp_horizon=3`) remains active during evaluation while compatibility scoring is automatically disabled during validation.

```bash
# Evaluate trained SuffiCE checkpoints (Qwen2.5-7B-Instruct)
bash ./examples/evaluate/suffice-grpo-alfworld-text-qwen2.5-7b.sh
bash ./examples/evaluate/suffice-grpo-webshop-text-qwen2.5-7b.sh
bash ./examples/evaluate/suffice-grpo-sciworld-text-qwen2.5-7b.sh

# Evaluate a different checkpoint or use 2 GPUs
MODEL_PATH=./checkpoints/train-suffice-grpo-alfworld-text-qwen2.5-7b/models/global_step_100/actor/huggingface \
bash ./examples/evaluate/suffice-grpo-alfworld-text-qwen2.5-7b.sh \
    trainer.n_gpus_per_node=2

# Evaluate an untrained base model without / with compaction
EXPERIMENT_NAME=evaluate-untrained-baseline-alfworld-text-qwen2.5-7b \
MODEL_PATH=Qwen/Qwen2.5-7B-Instruct \
bash ./examples/evaluate/baseline-grpo-alfworld-text-qwen2.5-7b.sh

EXPERIMENT_NAME=evaluate-untrained-compaction-alfworld-text-qwen2.5-7b \
MODEL_PATH=Qwen/Qwen2.5-7B-Instruct \
bash ./examples/evaluate/compaction-grpo-alfworld-text-qwen2.5-7b.sh
```

> **Note:** When changing `MODEL_PATH` to evaluate a different checkpoint or untrained model, always set a fresh `EXPERIMENT_NAME` (or `BASE_CHECKPOINT_DIR`), since the trainer checks `trainer.default_local_dir` for existing checkpoints before validating.

## Outputs and Metrics

Each repeat writes to `./checkpoints/${EXPERIMENT_NAME}/seed-<N>/`:

| Path | Contents |
|------|----------|
| `logs.jsonl` | Step-0 validation metrics written by `trainer.logger=["console","file"]`. Aggregate the 3 repeats from these files to compute mean and standard deviation. |
| `episodes/val_step_0_epoch_0/` | Full JSON trajectory logs for every evaluated episode. |
| `hydra/` | Resolved Hydra configuration. |

Key metrics reported per task category (`<source>`) and across the entire split (`all`):

| Metric | Meaning |
|--------|---------|
| `val/<source>/metrics/success_rate` | Fraction of episodes solved (headline metric on ALFWorld and WebShop). |
| `val/<source>/metrics/task_score` | Graded environment score (headline metric on SciWorld and reported on WebShop). |
| `val/<source>/metrics/truncated` | Fraction of episodes terminated by the context/response budget rather than environment completion. |
| `val/<source>/metrics/format_rate` | Fraction of model responses parsed into valid environment actions. |
| `val/<source>/metrics/num_steps` | Average number of environment steps per episode. |
