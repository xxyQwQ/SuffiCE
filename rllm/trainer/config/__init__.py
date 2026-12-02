from omegaconf import OmegaConf

from rllm.paths import rllm_home

if not OmegaConf.has_resolver("rllm_home"):
    OmegaConf.register_new_resolver("rllm_home", rllm_home)
