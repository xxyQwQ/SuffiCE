# Framework Setup

## Dependencies

Clone the repository and navigate into it:

```bash
git clone https://github.com/xxyQwQ/SuffiCE
cd SuffiCE
```

Run the installation script to create the `suffice` conda environment (Python 3.11) and install the vendored rLLM framework together with the `verl` + `vLLM` training stack:

```bash
bash ./examples/setup/suffice/install_suffice.sh
```

If prebuilt `flash-attn` wheels are incompatible with your system glibc / CUDA toolkit, build `flash-attn` from source (optionally restricting `TORCH_CUDA_ARCH_LIST` to your GPU architecture, e.g., `9.0` for Hopper / `8.0` for Ampere):

```bash
FLASH_ATTN_FROM_SOURCE=1 TORCH_CUDA_ARCH_LIST="9.0" \
    bash ./examples/setup/suffice/install_suffice.sh
```

## Dataset Preparation

Register the three benchmark datasets in rLLM. This step reads only in-repo configuration files and deterministic split definitions, so no environment server needs to be running:

```bash
conda activate suffice
python -m examples.setup.alfworld.prepare_dataset
python -m examples.setup.webshop.prepare_dataset
python -m examples.setup.sciworld.prepare_dataset
```

Registered datasets are stored under `.rllm/datasets/` at the repository root (configurable via the `RLLM_HOME` environment variable).

## Environment Servers

Each environment server runs in its own conda environment because its dependencies conflict with the RL training stack. Set up the environments you plan to run:

- [ALFWorld](../alfworld/README.md)
- [WebShop](../webshop/README.md)
- [SciWorld](../sciworld/README.md)

## Utilities

Saved HuggingFace checkpoints can be converted from `fp32` to `bf16` with:

```bash
python ./examples/setup/suffice/convert_checkpoint.py \
    --load_path <path_to_fp32_checkpoint> \
    --save_path <path_to_bf16_checkpoint>
```
