# ALFWorld Environment

## Installation

Install the ALFWorld environment server in its own conda environment:

```bash
cd ./agentgym/agentenv-alfworld
conda create -n alfworld python=3.9 -y
conda activate alfworld
bash ./setup.sh
cd ../..
```

By default, `setup.sh` downloads game files to `~/.cache/alfworld`, which the server reads automatically unless `ALFWORLD_DATA` is overridden.

To start the API server manually (e.g., for dataset verification):

```bash
conda activate alfworld
alfworld --host 0.0.0.0 --port 36001
```

## Dataset Preparation

Register the ALFWorld dataset (3,553 train / 140 test tasks across 6 subtasks, max 50 steps per episode). No server is required for this step:

```bash
conda activate suffice
python -m examples.setup.alfworld.prepare_dataset
```

Verify the environment server connection (with the server running above):

```bash
conda activate suffice
export ALFWORLD_API_BASE_URL=http://127.0.0.1:36001
python -m examples.setup.alfworld.check_dataset
```

## Training and Evaluation

The run scripts under [`examples/train/`](../../train/README.md) and [`examples/evaluate/`](../../evaluate/README.md) start and stop the ALFWorld API server automatically:

| Method | Model | Train | Evaluate |
|--------|-------|-------|----------|
| GRPO w/o Comp. | Qwen2.5-7B-Instruct | `examples/train/baseline-grpo-alfworld-text-qwen2.5-7b.sh` | `examples/evaluate/baseline-grpo-alfworld-text-qwen2.5-7b.sh` |
| GRPO w/ Comp. | Qwen2.5-7B-Instruct | `examples/train/compaction-grpo-alfworld-text-qwen2.5-7b.sh` | `examples/evaluate/compaction-grpo-alfworld-text-qwen2.5-7b.sh` |
| SuffiCE | Qwen2.5-7B-Instruct | `examples/train/suffice-grpo-alfworld-text-qwen2.5-7b.sh` | `examples/evaluate/suffice-grpo-alfworld-text-qwen2.5-7b.sh` |
| GRPO w/o Comp. | Qwen3-4B | `examples/train/baseline-grpo-alfworld-text-qwen3-4b.sh` | `examples/evaluate/baseline-grpo-alfworld-text-qwen3-4b.sh` |
| GRPO w/ Comp. | Qwen3-4B | `examples/train/compaction-grpo-alfworld-text-qwen3-4b.sh` | `examples/evaluate/compaction-grpo-alfworld-text-qwen3-4b.sh` |
| SuffiCE | Qwen3-4B | `examples/train/suffice-grpo-alfworld-text-qwen3-4b.sh` | `examples/evaluate/suffice-grpo-alfworld-text-qwen3-4b.sh` |
