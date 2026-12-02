import os
import json
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from typing import Any, Tuple, List, Dict, Optional

from bs4 import BeautifulSoup

from rllm.environments.base.base_env import BaseEnv


class WebshopTextEnv(BaseEnv):
    """WebShop over the AgentGym HTTP server.

    Same contract as ``AlfworldTextEnv``: no conversation state in the env, a
    static ``description`` at ``reset``, then ``feedback`` plus a short
    ``instruction`` every step, and the same ``use_decay`` flag.
    """

    @staticmethod
    def from_dict(env_args: Dict) -> "WebshopTextEnv":
        return WebshopTextEnv(**env_args)

    description_template = """You are interacting with a WebShop environment with text interface. Your goal is to purchase an item that satisfies the following requirement: {description_text}.\n\nAt each step you will be shown the admissible actions, and you should take one of them. First think step by step to decide the next action. Then provide your action enclosed within <action>...</action> tags. For example:\nThe item satisfies the user's requirements. I need to directly purchase it.\n<action>click[buy now]</action>"""

    instruction_template = """You have taken {taken_steps} steps with {remaining_steps} steps remaining.\nThe admissible actions are listed as follows:\n{action_text}\nPlease think step by step first, then take one action from the list above, enclosed within <action>...</action> tags."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        use_decay: bool = True,
        **kwargs: Dict,
    ):
        self.base_url = base_url
        if self.base_url is None:
            self.base_url = os.environ.get("WEBSHOP_API_BASE_URL", None)
        assert self.base_url is not None, "API is not provided."
        self.use_decay = bool(use_decay)
        self.env_id = self._api_create()

    def __del__(self):
        if self.env_id is not None:
            self._api_close()
        self.env_id = None

    def _api_request(self, method: str = "GET", path: str = "/docs", payload: Optional[Dict] = None) -> Any:
        try:
            url = self.base_url + path
            headers = {"Content-Type": "application/json"}
            data = None if payload is None else json.dumps(payload).encode("utf-8")
            request = Request(url=url, data=data, headers=headers, method=method)
            response = urlopen(request, timeout=300)
            return json.loads(response.read().decode("utf-8"))
        except HTTPError as error:
            raise RuntimeError(f"API request {url} failed (status {error.code}).") from error
        except Exception as error:
            raise RuntimeError(f"API request {url} failed (unexpected error).") from error

    def _api_create(self) -> int:
        try:
            response = self._api_request(
                method="POST",
                path="/create"
            )
            assert isinstance(response, int), "API response is unexpected."
            return response
        except Exception as error:
            raise RuntimeError(f"Failed to create environment.") from error

    def _api_close(self) -> None:
        try:
            response = self._api_request(
                method="POST",
                path="/close",
                payload={"env_idx": self.env_id}
            )
            assert isinstance(response, bool), "API response is unexpected."
            return response
        except Exception as error:
            raise RuntimeError(f"Failed to close environment.") from error

    def _api_reset(self, index: int) -> str:
        try:
            response = self._api_request(
                method="POST",
                path="/reset",
                payload={"env_idx": self.env_id, "session_id": index}
            )
            assert isinstance(response, list), "API response is unexpected."
            return response[0]
        except Exception as error:
            raise RuntimeError(f"Failed to reset environment.") from error

    def _api_step(self, action: str) -> Tuple[str, float, bool]:
        try:
            response = self._api_request(
                method="POST",
                path="/step",
                payload={"env_idx": self.env_id, "action": action},
            )
            assert isinstance(response, dict), "API response is unexpected."
            return response["state"], response["reward"], response["done"]
        except Exception as error:
            raise RuntimeError(f"Failed to step environment.") from error

    def _api_available_actions(self) -> Tuple[bool, List]:
        try:
            response = self._api_request(
                method="GET",
                path=f"/available_actions?env_idx={self.env_id}"
            )
            assert isinstance(response, dict), "API response is unexpected."
            return response["has_search_bar"], response["clickables"]
        except Exception as error:
            raise RuntimeError(f"Failed to fetch the available actions.") from error

    def _extract_description(self, text: str) -> str:
        parts = text.split(" [SEP] ")
        if "Instruction:" in parts:
            index = parts.index("Instruction:")
            if index + 1 < len(parts):
                return parts[index + 1].strip()
        return "(empty description)"

    def _extract_observation(self, text: str) -> str:
        parts = [part.strip() for part in text.split(" [SEP] ")]
        if "Instruction:" in parts:
            # Every page restates the goal right after the label, and the
            # description already carries it, so the body starts two segments on.
            # The purchase page has no label, and all of it -- target item and
            # reward breakdown included -- is kept: being the terminal step, the
            # only prompt it reaches is the self-judgment recap.
            index = parts.index("Instruction:")
            parts = parts[index + 2:]
        if len(parts) == 0:
            return "(empty observation)"
        return "\n".join(parts).strip()

    def _extract_action(self) -> List[str]:
        searchbar, clickables = self._api_available_actions()
        action_list: List[str] = []
        if searchbar:
            action_list.append("search[...]")
        for clickable in clickables:
            action_list.append(f"click[{clickable}]")
        return action_list

    def _build_reward(self, success: bool) -> float:
        # Called before `self.num_steps` is incremented, so a task solved on the
        # first step earns the full 1.0 even with the decay on.
        if not success:
            return 0.0
        if not self.use_decay:
            return 1.0
        return self.max_steps / (self.max_steps + self.num_steps)

    def _format_description(self) -> str:
        return self.description_template.format(
            description_text=self.description_text.strip()
        )

    def _format_instruction(self) -> str:
        if len(self.action_list) == 0:
            action_text = "(empty action)"
        else:
            action_text = ""
            for action in self.action_list:
                action_text += f"- {action}\n"
        return self.instruction_template.format(
            taken_steps=self.num_steps,
            remaining_steps=self.max_steps - self.num_steps,
            action_text=action_text.strip()
        )

    def _format_summary(self, step: int, action: str, feedback: str, remark: str) -> str:
        """See ``AlfworldTextEnv._format_summary``."""
        return f"Step: {step} | Action: {action} | Feedback: {self._clip_text(feedback)} | Remark: {remark}"

    def _clip_text(self, text: str, head: int = 100, tail: int = 100) -> str:
        if len(text) > head + tail:
            return f"{text[:head]} ... {text[-tail:]}"
        return text

    def _parse_action(self, text: str, tag: str) -> Optional[str]:
        try:
            soup = BeautifulSoup(text, "html.parser")
            candidates = soup.find_all(tag)
            if len(candidates) != 1:
                return None
            content = candidates[0].text.strip()
            return content or None
        except Exception:
            return None

    def reset(self, task: Optional[Dict] = None) -> Tuple[str, Dict]:
        assert task is not None, "Webshop task is required."
        self.random_seed = task["random_seed"]
        self.data_source = task["data_source"]
        self.max_steps = task["max_steps"]
        self.task_index = task["task_index"]

        api_observation = self._api_reset(self.task_index)
        self.description_text = self._extract_description(api_observation)
        self.observation_text = self._extract_observation(api_observation)
        self.action_list = self._extract_action()
        self.num_steps = 0
        self.total_reward = 0.0
        self.done = False
        self.truncated = False
        self.score = 0.0
        self.history = []

        self.description = self._format_description()
        self.feedback = self.observation_text.strip()
        self.instruction = self._format_instruction()
        # The standalone view; see `AlfworldTextEnv.reset`.
        observation = f"{self.description}\n\n{self.feedback}\n\n{self.instruction}"
        information = {
            "step": self.num_steps,
            "description": self.description,
            "feedback": self.feedback,
            "instruction": self.instruction,
            "action": None,
            "score": self.score,
            "summary": self._format_summary(0, "null", self.feedback, "environment reset"),
            "observation": observation
        }
        return observation, information

    def step(self, action: str) -> Tuple[str, float, bool, Dict]:
        if self.done:
            reward = 0.0
            self.feedback = "The task is already finished."
            self.instruction = "You do not need to take any action."
            observation = f"{self.feedback}\n\n{self.instruction}"
            information = {
                "step": self.num_steps,
                "description": self.description,
                "feedback": self.feedback,
                "instruction": self.instruction,
                "action": None,
                "score": self.score,
                "summary": self._format_summary(-1, "null", self.feedback, "task finished"),
                "observation": observation,
                "valid_format": True,
                "step_reward": reward
            }
            return observation, reward, self.done, information

        selected_action = self._parse_action(action, "action")
        if selected_action is None:
            reward = 0.0
            self.num_steps += 1
            self.total_reward += reward
            self.done = self.num_steps >= self.max_steps
            self.feedback = "No action could be parsed from your response, so the environment stayed unchanged."
            self.history.append({
                "step": self.num_steps,
                "action": "null",
                "valid_format": False,
                "step_reward": reward,
                "feedback": self.feedback
            })
            self.instruction = self._format_instruction()
            observation = f"{self.feedback}\n\n{self.instruction}"
            information = {
                "step": self.num_steps,
                "description": self.description,
                "feedback": self.feedback,
                "instruction": self.instruction,
                "action": None,
                "score": self.score,
                "summary": self._format_summary(self.num_steps, "null", self.feedback, "invalid action"),
                "observation": observation,
                "valid_format": False,
                "step_reward": reward
            }
            return observation, reward, self.done, information

        api_observation, api_score, done = self._api_step(selected_action)
        self.observation_text = self._extract_observation(api_observation)
        self.action_list = self._extract_action()
        score = api_score
        success = done and score == 1.0
        reward = self._build_reward(success)
        self.num_steps += 1
        self.total_reward += reward
        self.done = done or self.num_steps >= self.max_steps
        self.score = score
        self.history.append({
            "step": self.num_steps,
            "action": selected_action,
            "valid_format": True,
            "step_reward": reward,
            "feedback": self.observation_text
        })
        self.feedback = self.observation_text.strip()
        self.instruction = self._format_instruction()
        observation = f"{self.feedback}\n\n{self.instruction}"
        information = {
            "step": self.num_steps,
            "description": self.description,
            "feedback": self.feedback,
            "instruction": self.instruction,
            "action": selected_action,
            "score": self.score,
            "summary": self._format_summary(self.num_steps, selected_action, self.feedback, "action taken"),
            "observation": observation,
            "valid_format": True,
            "step_reward": reward
        }
        return observation, reward, self.done, information

    def truncate(self) -> float:
        """See ``AlfworldTextEnv.truncate``."""
        self.done = True
        self.truncated = True
        reward = self._build_reward(False)
        self.total_reward += reward
        return reward

    def compute_metrics(self) -> Dict:
        if not self.done:
            raise RuntimeError("Environment is unfinished yet.")
        num_steps = self.num_steps
        num_formats = 0
        for entry in self.history:
            if entry.get("valid_format"):
                num_formats += 1
        return {
            "num_steps": num_steps,
            "num_formats": num_formats,
            "format_rate": num_formats / max(1, num_steps),
            "total_reward": self.total_reward,
            "task_score": self.score,
            "truncated": 1.0 if self.truncated else 0.0,
            "success_rate": 1.0 if self.done and self.total_reward > 0.0 else 0.0
        }
