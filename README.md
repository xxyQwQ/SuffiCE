<h1 align="center">
    SuffiCE: Densifying Supervision for Context Compaction in Agentic Reinforcement Learning with Suffix-Compatibility Estimation
</h1>

<p align="center">
    Implementation for the paper "SuffiCE: Densifying Supervision for Context Compaction in Agentic Reinforcement Learning with Suffix-Compatibility Estimation".
</p>

<p align="center">
    <a href="https://arxiv.org/abs/2611.41420"> <img alt="arXiv Paper" src="https://img.shields.io/badge/arXiv-Paper-red?style=for-the-badge&logo=arxiv&logoColor=red"></a>
    <a href="https://github.com/xxyQwQ/SuffiCE"> <img alt="GitHub Code" src="https://img.shields.io/badge/GitHub-Code-blue?style=for-the-badge&logo=github&logoColor=blue"></a>
    <a href="https://huggingface.co/collections/xxyQwQ/suffice"> <img alt="HuggingFace Model" src="https://img.shields.io/badge/HuggingFace-Model-yellow?style=for-the-badge&logo=huggingface&logoColor=yellow"></a>
</p>

![Method](assets/method.png)

Integrating context compaction techniques into agentic reinforcement learning (RL) allows large-language-model (LLM)-based agents to overcome the limit of the context window and to explore and learn more thoroughly on long-horizon tasks. However, current compaction-integrated agentic RL supervises trajectories only with sparse outcome rewards, which cannot tell whether a failed task results from errors or omissions in a summary or from incorrect decisions.

In this work, we present **Suffi**x-**C**ompatibility **E**stimation (**SuffiCE**), a method that densifies supervision for policy-generated summaries without additional supervision or environment interaction:

- **Deferred summarization** postpones applying a generated summary by $L$ turns so that the agent continues acting on the original (raw) context, yielding reference actions that are independent of the summary.
- **Compatibility scoring** compares the log-likelihoods of those reference actions under the compacted context versus the original context, providing a local quality reward for the summary alongside a token-budget penalty.

Experiments across various benchmarks and backbones show that SuffiCE outperforms all baselines, overcoming the cold-start problem to learn a distinct summarization pattern.

## 📰 News

- **[2026/12/01]** The preprint of our paper is available on [arXiv](https://arxiv.org/abs/2611.41420), with code released on [GitHub](https://github.com/xxyQwQ/SuffiCE).

## ⚙️ Setup

Our implementation is built on [rLLM](https://github.com/rllm-org/rllm) and [AgentGym](https://github.com/WooooDyy/AgentGym). Follow the full installation tutorial [here](examples/setup/suffice/README.md):

```bash
git clone https://github.com/xxyQwQ/SuffiCE
cd SuffiCE
bash ./examples/setup/suffice/install_suffice.sh
```

Then register the benchmark datasets:

```bash
conda activate suffice
python -m examples.setup.alfworld.prepare_dataset
python -m examples.setup.webshop.prepare_dataset
python -m examples.setup.sciworld.prepare_dataset
```

## 🚀 Usage

### 1. Environment

Each AgentGym environment runs as a standalone HTTP server in its own conda environment so its dependencies stay isolated from the training stack. Follow the per-environment setup guides before running experiments:

| Environment | Description | Train / Test | Setup Guide |
|-------------|-------------|--------------|-------------|
| **ALFWorld** | Text-based embodied household tasks | 3,553 / 140 | [`README.md`](examples/setup/alfworld/README.md) |
| **WebShop** | Web-based online shopping | 6,410 / 500 | [`README.md`](examples/setup/webshop/README.md) |
| **SciWorld** | Text-based scientific experimentation | 1,768 / 175 | [`README.md`](examples/setup/sciworld/README.md) |

### 2. Training

All training scripts live under [`examples/train/`](examples/train/README.md) and share a single launcher. Each script automatically starts its environment server, runs training, and shuts the server down on exit. We recommend 8 NVIDIA H100 GPUs for training.

```bash
# SuffiCE on ALFWorld / WebShop / SciWorld (Qwen2.5-7B-Instruct)
bash ./examples/train/suffice-grpo-alfworld-text-qwen2.5-7b.sh
bash ./examples/train/suffice-grpo-webshop-text-qwen2.5-7b.sh
bash ./examples/train/suffice-grpo-sciworld-text-qwen2.5-7b.sh

# SuffiCE with Qwen3-4B (thinking disabled)
bash ./examples/train/suffice-grpo-alfworld-text-qwen3-4b.sh
bash ./examples/train/suffice-grpo-webshop-text-qwen3-4b.sh
bash ./examples/train/suffice-grpo-sciworld-text-qwen3-4b.sh
```

Matched baseline scripts are provided alongside SuffiCE for all three environments and both backbones. See [`README.md`](examples/train/README.md) for all scripts, length budgets, and Hydra override examples.

### 3. Evaluation

Matching evaluation scripts live under [`examples/evaluate/`](examples/evaluate/README.md) and evaluate a checkpoint over three repeats on the held-out test split:

```bash
bash ./examples/evaluate/suffice-grpo-alfworld-text-qwen2.5-7b.sh
bash ./examples/evaluate/suffice-grpo-webshop-text-qwen2.5-7b.sh
bash ./examples/evaluate/suffice-grpo-sciworld-text-qwen2.5-7b.sh
bash ./examples/evaluate/suffice-grpo-alfworld-text-qwen3-4b.sh
bash ./examples/evaluate/suffice-grpo-webshop-text-qwen3-4b.sh
bash ./examples/evaluate/suffice-grpo-sciworld-text-qwen3-4b.sh
```

See [`README.md`](examples/evaluate/README.md) for evaluating custom checkpoints or untrained base models and reading metrics from `logs.jsonl`.

## 🤗 Models

Model checkpoints are available on [HuggingFace](https://huggingface.co/collections/xxyQwQ/suffice). You can download them for evaluation.

## 📜 Citation

Please consider citing our paper if you find it helpful:

```bibtex
@article{xue2026suffice,
  title={SuffiCE: Densifying Supervision for Context Compaction in Agentic Reinforcement Learning with Suffix-Compatibility Estimation},
  author={Xue, Xiangyuan and Zhou, Yifan and Tang, Shengji and Wang, Zidong and Lu, Zeyu and Yin, Zhenfei and Ouyang, Wanli},
  journal={arXiv preprint arXiv:2611.41420},
  year={2026}
}
```
