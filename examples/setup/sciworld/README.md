# SciWorld Environment

## Installation

Install the SciWorld environment server in its own conda environment:

```bash
cd ./agentgym/agentenv-sciworld
conda create -n sciworld python=3.8 -y
conda activate sciworld
bash ./setup.sh
cd ../..
```

To start the API server manually (e.g., for dataset verification):

```bash
conda activate sciworld
sciworld --host 0.0.0.0 --port 36001
```

## Dataset Preparation

Register the SciWorld dataset (1,768 train / 175 test tasks across 5 categories, max 50 steps per episode). No server is required for this step:

```bash
conda activate suffice
python -m examples.setup.sciworld.prepare_dataset
```

Verify the environment server connection (with the server running above):

```bash
conda activate suffice
export SCIWORLD_API_BASE_URL=http://127.0.0.1:36001
python -m examples.setup.sciworld.check_dataset
```

## Training and Evaluation

The run scripts under [`examples/train/`](../../train/README.md) and [`examples/evaluate/`](../../evaluate/README.md) start and stop the SciWorld API server automatically:

| Method | Model | Train | Evaluate |
|--------|-------|-------|----------|
| GRPO w/o Comp. | Qwen2.5-7B-Instruct | `examples/train/baseline-grpo-sciworld-text-qwen2.5-7b.sh` | `examples/evaluate/baseline-grpo-sciworld-text-qwen2.5-7b.sh` |
| GRPO w/ Comp. | Qwen2.5-7B-Instruct | `examples/train/compaction-grpo-sciworld-text-qwen2.5-7b.sh` | `examples/evaluate/compaction-grpo-sciworld-text-qwen2.5-7b.sh` |
| SuffiCE | Qwen2.5-7B-Instruct | `examples/train/suffice-grpo-sciworld-text-qwen2.5-7b.sh` | `examples/evaluate/suffice-grpo-sciworld-text-qwen2.5-7b.sh` |
| GRPO w/o Comp. | Qwen3-4B | `examples/train/baseline-grpo-sciworld-text-qwen3-4b.sh` | `examples/evaluate/baseline-grpo-sciworld-text-qwen3-4b.sh` |
| GRPO w/ Comp. | Qwen3-4B | `examples/train/compaction-grpo-sciworld-text-qwen3-4b.sh` | `examples/evaluate/compaction-grpo-sciworld-text-qwen3-4b.sh` |
| SuffiCE | Qwen3-4B | `examples/train/suffice-grpo-sciworld-text-qwen3-4b.sh` | `examples/evaluate/suffice-grpo-sciworld-text-qwen3-4b.sh` |
