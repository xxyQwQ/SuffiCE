#!/usr/bin/env bash
# Set up the `suffice` conda environment with vendored rLLM and the verl training stack.
#
# Usage:
#   bash ./examples/setup/suffice/install_suffice.sh
#
# Optional environment variables:
#   ENV_NAME=suffice         Conda environment name to create/use
#   PY_VERSION=3.11          Python version (>=3.11 required by rLLM)
#   FLASH_ATTN_FROM_SOURCE=1 Compile flash-attn from source instead of using a prebuilt wheel
#   TORCH_CUDA_ARCH_LIST=9.0 Restrict flash-attn source build to a specific GPU architecture

set -euo pipefail

ENV_NAME="${ENV_NAME:-suffice}"
PY_VERSION="${PY_VERSION:-3.11}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"

CONDA_BASE="$(conda info --base)"
# shellcheck disable=SC1091
source "${CONDA_BASE}/etc/profile.d/conda.sh"

if ! conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
    conda create -n "${ENV_NAME}" "python=${PY_VERSION}" -y
fi
conda activate "${ENV_NAME}"

python -m pip install --upgrade pip setuptools wheel

# Pin PyTorch first to match vLLM 0.22.1.
pip install "torch==2.11.0" "torchvision==0.26.0"

# Install vendored rLLM in editable mode.
pip install -e "${REPO_ROOT}" "litellm[proxy]==1.83.0"

# Install verl before vLLM so numpy resolves consistently with upstream's uv override.
pip install "verl==0.8.0" "ray[default]>=2.41.0" "qwen-vl-utils"
pip install "vllm==0.22.1" "transformers>=5.5.3"

# Extra dependencies for WebShop HTML parsing and experiment logging.
pip install beautifulsoup4 wandb

# Install flash-attn (required by verl FSDP).
if [[ "${FLASH_ATTN_FROM_SOURCE:-0}" == "1" ]]; then
    FLASH_ATTENTION_FORCE_BUILD=TRUE \
        pip install --no-build-isolation --no-binary flash-attn "flash-attn==2.8.3"
else
    pip install --no-build-isolation "flash-attn==2.8.3"
fi

echo "=== Installed versions ==="
python - <<'PY'
import torch, rllm, vllm, verl, transformers
print("rllm        :", rllm.__file__)
print("torch       :", torch.__version__)
print("vllm        :", vllm.__version__)
print("verl        :", verl.__version__)
print("transformers:", transformers.__version__)
print("cuda avail  :", torch.cuda.is_available(), "| devices:", torch.cuda.device_count())
PY
