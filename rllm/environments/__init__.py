from rllm.environments.base.base_env import BaseEnv

__all__ = [
    "BaseEnv",
    "AlfworldTextEnv",
    "WebshopTextEnv",
    "SciworldTextEnv",
]


# The AgentGym environments talk to their servers over HTTP and pull in
# per-env dependencies, so they are resolved lazily -- importing
# rllm.environments must stay cheap and must not fail when only one env's
# deps are installed.
def __getattr__(name):
    if name == "AlfworldTextEnv":
        from rllm.environments.alfworld.alfworld_text import AlfworldTextEnv

        return AlfworldTextEnv
    if name == "WebshopTextEnv":
        from rllm.environments.webshop.webshop_text import WebshopTextEnv

        return WebshopTextEnv
    if name == "SciworldTextEnv":
        from rllm.environments.sciworld.sciworld_text import SciworldTextEnv

        return SciworldTextEnv
    raise AttributeError(name)
