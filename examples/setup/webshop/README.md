# WebShop Environment

## Installation

Install the WebShop environment server in its own conda environment:

```bash
cd ./agentgym/agentenv-webshop
conda env create -n webshop -f ./environment.yml
conda activate webshop
bash ./setup.sh
cd ../..
```

To start the API server manually (e.g., for dataset verification):

```bash
conda activate webshop
webshop --host 0.0.0.0 --port 36001
```

## Dataset Preparation

Register the WebShop dataset (6,410 train / 500 test tasks, max 20 steps per episode). No server is required for this step:

```bash
conda activate suffice
python -m examples.setup.webshop.prepare_dataset
```

Verify the environment server connection (with the server running above):

```bash
conda activate suffice
export WEBSHOP_API_BASE_URL=http://127.0.0.1:36001
python -m examples.setup.webshop.check_dataset
```

## Training and Evaluation

The run scripts under [`examples/train/`](../../train/README.md) and [`examples/evaluate/`](../../evaluate/README.md) start and stop the WebShop API server automatically:

| Method | Model | Train | Evaluate |
|--------|-------|-------|----------|
| GRPO w/o Comp. | Qwen2.5-7B-Instruct | `examples/train/baseline-grpo-webshop-text-qwen2.5-7b.sh` | `examples/evaluate/baseline-grpo-webshop-text-qwen2.5-7b.sh` |
| GRPO w/ Comp. | Qwen2.5-7B-Instruct | `examples/train/compaction-grpo-webshop-text-qwen2.5-7b.sh` | `examples/evaluate/compaction-grpo-webshop-text-qwen2.5-7b.sh` |
| SuffiCE | Qwen2.5-7B-Instruct | `examples/train/suffice-grpo-webshop-text-qwen2.5-7b.sh` | `examples/evaluate/suffice-grpo-webshop-text-qwen2.5-7b.sh` |
| GRPO w/o Comp. | Qwen3-4B | `examples/train/baseline-grpo-webshop-text-qwen3-4b.sh` | `examples/evaluate/baseline-grpo-webshop-text-qwen3-4b.sh` |
| GRPO w/ Comp. | Qwen3-4B | `examples/train/compaction-grpo-webshop-text-qwen3-4b.sh` | `examples/evaluate/compaction-grpo-webshop-text-qwen3-4b.sh` |
| SuffiCE | Qwen3-4B | `examples/train/suffice-grpo-webshop-text-qwen3-4b.sh` | `examples/evaluate/suffice-grpo-webshop-text-qwen3-4b.sh` |
