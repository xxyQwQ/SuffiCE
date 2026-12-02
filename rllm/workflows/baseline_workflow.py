from typing import Dict, List, Optional, Type

import numpy as np

from rllm.engine.rollout import ModelOutput, RolloutEngine
from rllm.environments.base.base_env import BaseEnv
from rllm.types import Episode, Step, Trajectory
from rllm.utils.token_chain import TokenChain
from rllm.workflows.workflow import Workflow


class BaselineWorkflow(Workflow):
    """Baseline: one action per step, over a multi-turn conversation.

    Args:
        env_cls: the environment class, instantiated once per workflow instance.
        env_args: its constructor arguments, e.g. the env server's ``base_url``.
        credit_args: per-source overrides of :attr:`CREDIT_ARGS`, merged onto it
            source by source, so a launch can name a single field and leave the
            rest of that source's spec standing.
        gen_limit: the cap on every call. What is left of
            ``data.max_response_length`` caps it too, whichever is tighter.
        num_histories: how many **completed turns** each prompt re-sends.
    """

    CREDIT_FIELDS = ("weight", "level", "centralize", "normalize")
    CREDIT_ARGS: Dict[str, Dict] = {
        "outcome_reward": {"weight": 1.0, "level": "trajectory", "centralize": True, "normalize": True},
        "format_reward": {"weight": 0.0, "level": "step", "centralize": True, "normalize": True},
        "action_length": {"weight": 0.0, "level": "step", "centralize": True, "normalize": True, "threshold": 4096, "bound": 4096},
    }

    guidance_prompt: str = """Please strictly follow the guidance below to complete the task.\n\n1. Follow formatting instructions exactly as required.\n2. Do not rush to take action, think and explore thoroughly in order to fully gather information.\n3. Complete the task only once sufficient information has been collected, and before the step budget is exhausted."""

    def __init__(
        self,
        rollout_engine: RolloutEngine,
        env_cls: Type[BaseEnv] = BaseEnv,
        env_args: Optional[Dict] = None,
        credit_args: Optional[Dict] = None,
        gen_limit: int = 8192,
        num_histories: int = -1,
        **kwargs,
    ):
        super().__init__(rollout_engine, **kwargs)
        self.env_cls = env_cls
        self.env_args = env_args or {}
        self.env = self.env_cls(**self.env_args)
        self.gen_limit = gen_limit
        self.num_histories = int(num_histories)

        # Both names are checked, since an override that lands nowhere is
        # silent: the default stands and the run reports a healthy zero.
        overrides = credit_args or {}
        for name, override in overrides.items():
            if name not in self.CREDIT_ARGS:
                raise ValueError(f"Unknown credit source {name!r}: this workflow scores {sorted(self.CREDIT_ARGS)}.")
            unknown = set(override or {}) - set(self.CREDIT_ARGS[name])
            if unknown:
                raise ValueError(f"Unknown fields {sorted(unknown)} on credit source {name!r}, which takes {sorted(self.CREDIT_ARGS[name])}.")
        self.credit_args = {name: {**spec, **(overrides.get(name) or {})} for name, spec in self.CREDIT_ARGS.items()}

        self.max_response_length = getattr(rollout_engine, "max_response_length", None)
        self.token_chain = TokenChain(rollout_engine)

    def _length_reward(self, num_tokens: int) -> float:
        """A soft hinge: 0 up to ``threshold`` tokens, ramping linearly to -1 at ``bound``."""
        threshold = self.credit_args["action_length"]["threshold"]
        bound = self.credit_args["action_length"]["bound"]
        if num_tokens <= threshold:
            return 0.0
        elif num_tokens <= bound:
            return -(num_tokens - threshold) / (bound - threshold)
        else:
            return -1.0

    def _format_reward(self, valid_format: bool) -> float:
        """-1 for an unparseable action, 0 otherwise."""
        return 0.0 if valid_format else -1.0

    def _clip_reward(self, reward: float, lower: float = -1.0, upper: float = 1.0) -> float:
        return min(max(reward, lower), upper)

    def _build_credit(self, source: str, value: float, name: Optional[str] = None) -> Dict:
        """One credit record: the raw value, plus the fields the estimator reads."""
        spec = self.credit_args[source]
        return {"name": name or source, "value": value, **{field: spec[field] for field in self.CREDIT_FIELDS}}

    def _build_messages(self, messages: List[Dict]) -> List[Dict]:
        """The prompt for the turn: the system message, then the tail ``num_histories`` retains."""
        system, history = messages[0], messages[1:]
        if self.num_histories >= 0:
            # Format: [system] + [(user, assistant)*k] + [user]
            # So we need to keep the last (2 * self.num_histories + 1) messages
            history = history[-(2 * self.num_histories + 1) :]
        return [system] + history

    async def run(self, task: Optional[Dict] = None, uid: Optional[str] = None, **kwargs) -> Episode:
        self.reset(task, uid)
        self.token_chain.reset()
        steps: List[Step] = []
        observation, information = await self.run_in_executor(self.env.reset, self.task)
        messages: List[Dict] = [{
            "role": "system",
            "content": f"{information['description']}\n\n{self.guidance_prompt}",
        }]
        prompt_tokens: int = -1
        response_tokens: int = 0
        done: bool = False
        truncated: bool = False

        while not done:
            user_message = {
                "role": "user",
                "content": f"{information['feedback']}\n\n{information['instruction']}",
            }
            messages.append(user_message)
            model_input = self._build_messages(messages)
            taken_tokens = self.token_chain.count(model_input)
            if prompt_tokens < 0:
                prompt_tokens = taken_tokens
            response_tokens = taken_tokens - prompt_tokens
            if response_tokens >= self.max_response_length:
                truncated = True
                reward = await self.run_in_executor(self.env.truncate)
                break

            model_output: ModelOutput = await self.token_chain.generate(
                model_input,
                application_id=uid,
                enforce_max_prompt_length=self.num_histories >= 0 or not steps,
                max_tokens=min(self.gen_limit, self.max_response_length - response_tokens),
                **kwargs,
            )
            assistant_message = {
                "role": "assistant",
                "text": model_output.text,
                "content": model_output.content,
                "reasoning": model_output.reasoning,
            }
            messages.append(assistant_message)

            response = model_output.content or model_output.text or ""
            observation, reward, done, information = await self.run_in_executor(self.env.step, response)
            step = Step(
                chat_completions=model_input + [assistant_message],
                thought=model_output.reasoning or "",
                action=response,
                model_output=model_output,
                metadata={
                    # Every step plays the same role here, so under
                    # `stepwise_reward` all of them land in one group per task.
                    "group": "action",
                    "num_tokens": model_output.completion_length,
                    "step": information["step"],
                    "valid_format": information["valid_format"],
                    "step_reward": information["step_reward"],
                },
            )
            steps.append(step)

        outcome_reward = sum(step.metadata["step_reward"] for step in steps)
        for step in steps:
            step.metadata["credits"] = [
                self._build_credit("outcome_reward", outcome_reward),
                self._build_credit("format_reward", self._format_reward(step.metadata["valid_format"])),
                self._build_credit("action_length", self._length_reward(step.metadata["num_tokens"])),
            ]
            # The reported scalar, and the training signal under
            # `stepwise_reward`: the same terms summed at the same weights.
            step.reward = self._clip_reward(sum(credit["weight"] * credit["value"] for credit in step.metadata["credits"]))

        trajectory = Trajectory(name="baseline", task=task, steps=steps, reward=outcome_reward)
        collections: Dict = await self.run_in_executor(self.env.compute_metrics)
        metrics = {f"metrics/{key}": float(np.mean(value)) for key, value in collections.items()}
        episode = Episode(id=uid, task=self.task, is_correct=True, trajectories=[trajectory], metrics=metrics)
        return episode
