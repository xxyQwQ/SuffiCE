import re
import math
from collections import Counter
from typing import Type, Optional, List, Dict, Set

import numpy as np
from bs4 import BeautifulSoup

from rllm.engine.rollout import ModelOutput, RolloutEngine
from rllm.environments.base.base_env import BaseEnv
from rllm.types import Episode, Step, Trajectory
from rllm.utils.token_chain import TokenChain
from rllm.workflows.workflow import Workflow


class SufficeWorkflow(Workflow):
    """SuffiCE: compaction, plus a summary-specific update the terminal return cannot give.

    Args:
        env_cls: the environment class, instantiated once per workflow instance.
        env_args: its constructor arguments, e.g. the env server's ``base_url``.
        credit_args: per-source overrides of :attr:`CREDIT_ARGS`, merged onto it
            source by source.
        gen_limit: the cap on every call. What is left of
            ``data.max_response_length`` caps it too, whichever is tighter.
        comp_thres: the context size that forces a compaction, counted as
            ``data.max_prompt_length`` plus what the segment appended above its
            own prompt, so every segment gets the same interaction allowance.
        comp_limit: the token budget for the summary. Past it only its two ends
            survive, so a runaway summary costs its own middle rather than the
            next segment's prompt; the length credit still charges what was
            written.
        comp_times: how many compactions a rollout may spend. The turn that
            would need one more is recorded like any other and the rollout
            truncated, so a rollout spans at most ``comp_times + 1`` segments.
        comp_alters: how many recent turns the fallback summary reproduces, used
            only where the model wrote nothing usable.
        comp_horizon: how many turns keep running on the raw context after the
            summary is written and before it is applied. They are its waitlist,
            and the window it is scored over.
    """

    CREDIT_FIELDS = ("weight", "level", "centralize", "normalize")
    CREDIT_ARGS: Dict[str, Dict] = {
        "outcome_reward": {"weight": 1.0, "level": "trajectory", "centralize": True, "normalize": True},
        "compaction_quality": {"weight": 0.0, "level": "step", "centralize": True, "normalize": True, "phrase": 2, "frequency": 2},
        "format_reward": {"weight": 0.0, "level": "step", "centralize": True, "normalize": True},
        "action_length": {"weight": 0.0, "level": "step", "centralize": True, "normalize": True, "threshold": 1024, "bound": 4096},
        "compaction_length": {"weight": 0.0, "level": "step", "centralize": True, "normalize": True, "threshold": 1024, "bound": 4096},
        "suffice_score": {"weight": 0.0, "level": "step", "centralize": True, "normalize": True, "saturation": 3.0},
    }

    guidance_prompt: str = """Please strictly follow the guidance below to complete the task.\n\n1. Follow formatting instructions exactly as required.\n2. Do not rush to take action, think and explore thoroughly in order to fully gather information.\n3. Complete the task only once sufficient information has been collected, and before the step budget is exhausted."""

    compaction_prompt: str = """Your context is about to exceed its limit, so the interaction history above will now be removed. Write a summary to replace it. From the next step on, you will only see the task description, this summary, and the latest observation. In general, you should write the following five sections in order, and skip any section the history does not support:\n\n1. Objective: What the task is really asking for considering the intent behind it. Restate it as you understand it rather than copying its wording.\n2. History: The effective actions you have taken and what the environment answered. Reproduce important identifiers and values exactly rather than paraphrasing them.\n3. Pitfalls: Mistakes the history already made and traps you can see coming. You should avoid them in the future.\n4. Progress: The high-level subgoals already complete, and any partially done one together with what still stands in its way.\n5. Plan: The subgoals that remain and the direction the next actions should take.\n\nKeep the summary clean and concise. An over-long summary is truncated, keeping only its beginning and its end. First think step by step about what future actions will depend on. Then provide your summary enclosed within <summary>...</summary> tags."""

    def __init__(
        self,
        rollout_engine: RolloutEngine,
        env_cls: Type[BaseEnv] = BaseEnv,
        env_args: Optional[Dict] = None,
        credit_args: Optional[Dict] = None,
        gen_limit: int = 8192,
        comp_thres: int = 24576,
        comp_limit: int = 4096,
        comp_times: int = 5,
        comp_alters: int = 3,
        comp_horizon: int = 3,
        **kwargs,
    ):
        super().__init__(rollout_engine, **kwargs)
        self.env_cls = env_cls
        self.env_args = env_args or {}
        self.env = self.env_cls(**self.env_args)
        self.gen_limit = gen_limit
        self.comp_thres = comp_thres
        self.comp_limit = comp_limit
        self.comp_times = comp_times
        self.comp_alters = comp_alters
        self.comp_horizon = comp_horizon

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

        self.max_prompt_length = getattr(rollout_engine, "max_prompt_length", None)
        self.max_response_length = getattr(rollout_engine, "max_response_length", None)
        self.tokenizer = getattr(rollout_engine, "tokenizer", None)
        self.token_chain = TokenChain(rollout_engine)

        # A budget that does not fit is absorbed rather than raised: the generation
        # cap shrinks, or the transform cuts the row from the left.
        assert self.comp_limit <= self.gen_limit <= self.max_response_length
        assert self.max_prompt_length < self.comp_thres <= self.max_prompt_length + self.max_response_length - self.comp_limit

    def _extract_content(self, text: str, tag: str) -> Optional[str]:
        try:
            soup = BeautifulSoup(text, "html.parser")
            candidates = soup.find_all(tag)
            if len(candidates) != 1:
                return None
            content = candidates[0].text.strip()
            return content or None
        except Exception:
            return None

    def _clip_text(self, text: str, head: int = 1024, tail: int = 1024) -> str:
        """The two ends of an over-long text, with the middle dropped."""
        if len(text) <= head + tail:
            return text
        return f"{text[:head]} ... {text[-tail:]}"

    def _length_reward(self, source: str, num_tokens: int) -> float:
        """A soft hinge: 0 up to ``threshold`` tokens, ramping linearly to -1 at ``bound``."""
        threshold = self.credit_args[source]["threshold"]
        bound = self.credit_args[source]["bound"]
        if num_tokens <= threshold:
            return 0.0
        elif num_tokens <= bound:
            return -(num_tokens - threshold) / (bound - threshold)
        else:
            return -1.0

    def _format_reward(self, valid_format: bool) -> float:
        """-1 for an unparseable action or summary, 0 otherwise."""
        return 0.0 if valid_format else -1.0

    def _clip_reward(self, reward: float, lower: float = -1.0, upper: float = 1.0) -> float:
        return min(max(reward, lower), upper)

    def _n_grams(self, text: str, n: int) -> List[str]:
        """The text's ``n``-grams, over the words left once punctuation is dropped."""
        words = re.findall(r"[a-z0-9_]+", text.lower())
        return [" ".join(words[index:index + n]) for index in range(len(words) - n + 1)]

    def _collect_entities(self, text: str) -> Set[str]:
        """The entities a recall is counted in: every n-gram up to ``phrase`` words long."""
        phrase = self.credit_args["compaction_quality"]["phrase"]
        return {gram for n in range(1, phrase + 1) for gram in self._n_grams(text, n)}

    def _entity_recall(self, summary: str, turn_index: int, records: List[Dict]) -> float:
        """The entity recall is a heuristic score for compaction quality."""
        # Collect the entities from the records.
        record_entities: List[Set] = []
        for record in records:
            user_entities = self._collect_entities(record["user"])
            assistant_entities = self._collect_entities(record["assistant"])
            record_entities.append(user_entities | assistant_entities)
        entity_counts: Counter = Counter(entity for entities in record_entities for entity in entities)

        # Calculate the weights for the entities.
        threshold = self.credit_args["compaction_quality"]["frequency"]
        entity_weights: Dict[str, float] = {}
        for entity, count in entity_counts.items():
            if count >= threshold:
                entity_weights[entity] = math.log((len(record_entities) + 1) / (count + 1))

        # Calculate the entity recall.
        past_entities = set().union(*record_entities[:turn_index])
        future_entities = set().union(*record_entities[turn_index:])
        support_entities = past_entities & future_entities & set(entity_weights)
        covered_entities = self._collect_entities(summary) & support_entities
        support_mass = sum(entity_weights[entity] for entity in support_entities)
        covered_mass = sum(entity_weights[entity] for entity in covered_entities)
        return covered_mass / (support_mass + 1e-6)

    def _build_credit(self, source: str, value: float, name: Optional[str] = None) -> Dict:
        """One credit record: the raw value, plus the fields the estimator reads."""
        spec = self.credit_args[source]
        return {"name": name or source, "value": value, **{field: spec[field] for field in self.CREDIT_FIELDS}}

    def _fold_messages(self, messages: List[Dict], keep: int = 2) -> List[Dict]:
        """The last several messages verbatim, everything before them as a tally."""
        if len(messages) <= keep + 1:
            return list(messages)
        head, tail = messages[:-keep], messages[-keep:]
        counts = Counter(str(message.get("role")) for message in head)
        tally = ", ".join(f"{counts[role]} {role}" for role in ("system", "user", "assistant") if counts[role])
        return [{"role": "system", "content": f"{len(head)} earlier messages omitted ({tally})"}, *tail]

    def _force_summary(self, messages: List[Dict], keep: int = 3, head: int = 256, tail: int = 256) -> str:
        """The last few turns as a stand-in summary, for when the model wrote none."""
        lines = []
        cleaned = [message for message in messages if message["role"] in ["user", "assistant"]]
        for message in cleaned[-2 * keep:]:
            prefix = "Observation" if message["role"] == "user" else "Action"
            suffix = self._clip_text(message["content"], head=head, tail=tail)
            lines.append(f"{prefix}: {suffix}")
        recovered = "\n".join(lines) or "Nothing could be recovered from the previous interaction."
        return f"The most recent turns are reproduced here in its place:\n{recovered}"

    async def _create_compaction(self, steps: List[Step], messages: List[Dict], tokens: int, uid: Optional[str] = None, **kwargs) -> Step:
        """The summary written at the threshold, as a step for the rollout to cache."""
        user_message = {
            "role": "user",
            "content": self.compaction_prompt,
        }
        model_input = messages[:-1] + [user_message]
        response_tokens = self.token_chain.count(model_input) - tokens

        model_output: ModelOutput = await self.token_chain.generate(
            model_input,
            commit=False,
            application_id=uid,
            enforce_max_prompt_length=False,
            max_tokens=min(self.gen_limit, self.max_response_length - response_tokens),
            **kwargs,
        )
        assistant_message = {
            "role": "assistant",
            "text": model_output.text,
            "content": model_output.content,
            "reasoning": model_output.reasoning,
        }

        response = model_output.content or model_output.text or ""
        aborted = model_output.finish_reason == "length"
        extracted = None if aborted else self._extract_content(response, "summary")
        valid_format = extracted is not None
        summary = self._force_summary(messages[:-1], keep=self.comp_alters) if extracted is None else extracted

        summary_tokens = len(self.tokenizer.encode(summary, add_special_tokens=False))
        clipped = summary_tokens > self.comp_limit
        if clipped:
            summary = self._clip_text(summary)

        return Step(
            chat_completions=self._fold_messages(model_input + [assistant_message]),
            thought=model_output.reasoning or "",
            action=summary,
            model_output=model_output,
            metadata={
                "group": "compaction",
                "num_tokens": model_output.completion_length,
                "step": 0,
                "segment_index": steps[-1].metadata["segment_index"],
                "aborted": aborted,
                "valid_format": valid_format,
                "step_reward": 0.0,
                "summary": summary,
                "summary_tokens": summary_tokens,
                "clipped": clipped,
            },
        )

    async def run(self, task: Optional[Dict] = None, uid: Optional[str] = None, **kwargs) -> Episode:
        self.reset(task, uid)
        self.token_chain.reset()
        steps: List[Step] = []
        records: List[Dict] = []
        compactions: List[Dict] = []
        observation, information = await self.run_in_executor(self.env.reset, self.task)
        messages: List[Dict] = [
            {
                "role": "system",
                "content": f"{information['description']}\n\n{self.guidance_prompt}",
            },
            {
                "role": "user",
                "content": f"{information['feedback']}\n\n{information['instruction']}",
            },
        ]
        prompt_tokens: int = self.token_chain.count(messages)
        response_tokens: int = 0
        done: bool = False
        truncated: bool = False
        validating: bool = getattr(self.rollout_engine, "is_validation", False)
        cached: Optional[Dict] = None

        while not done:
            # Try to generate an action.
            model_output: ModelOutput = await self.token_chain.generate(
                messages,
                application_id=uid,
                enforce_max_prompt_length=not steps,
                max_tokens=min(self.gen_limit, self.max_response_length - response_tokens),
                **kwargs,
            )
            assistant_message = {
                "role": "assistant",
                "text": model_output.text,
                "content": model_output.content,
                "reasoning": model_output.reasoning,
            }

            # Try to step the environment.
            last_information = information
            response = model_output.content or model_output.text or ""
            observation, reward, done, information = await self.run_in_executor(self.env.step, response)
            user_message = {
                "role": "user",
                "content": f"{information['feedback']}\n\n{information['instruction']}",
            }
            records.append({
                "user": f"{last_information['feedback']}\n\n{last_information['instruction']}",
                "assistant": information["action"] or "",
            })

            # The turn is committed before the context is measured.
            action_step = Step(
                chat_completions=self._fold_messages(messages + [assistant_message]),
                thought=model_output.reasoning or "",
                action=response,
                model_output=model_output,
                metadata={
                    "group": "action",
                    "num_tokens": model_output.completion_length,
                    "step": information["step"],
                    "segment_index": len(compactions),
                    "valid_format": information["valid_format"],
                    "step_reward": information["step_reward"],
                },
            )
            steps.append(action_step)
            if cached:
                action_step.metadata["target"] = cached["target_id"]
                cached["waitlist"].append({
                    "action_step": action_step,
                    "assistant_message": assistant_message,
                    "user_message": user_message,
                })
            messages.append(assistant_message)
            messages.append(user_message)
            context_tokens = self.token_chain.count(messages)
            response_tokens = context_tokens - prompt_tokens

            # Trigger a compaction if the context size exceeds the threshold.
            counted_tokens = self.max_prompt_length + response_tokens
            if done or counted_tokens <= self.comp_thres:
                continue
            if len(compactions) >= self.comp_times:
                truncated = True
                reward = await self.run_in_executor(self.env.truncate)
                break

            # The summary is written and cached if there is none waiting yet.
            if cached is None:
                summary_step = await self._create_compaction(steps, messages, prompt_tokens, uid=uid, **kwargs)
                segment_index = summary_step.metadata["segment_index"]
                history = [step for step in steps if step.metadata["segment_index"] == segment_index]
                cached = {
                    "step": summary_step,
                    "information": information,
                    "history": history,
                    "waitlist": [],
                    "source_id": f"{self.uid}/{segment_index:08d}/source",
                    "target_id": f"{self.uid}/{segment_index:08d}/target",
                }

            # The summary waits until either the budget or the horizon is reached.
            exhausted = response_tokens >= self.max_response_length
            if not exhausted and len(cached["waitlist"]) < self.comp_horizon:
                continue

            cached["head"] = [
                {
                    "role": "system",
                    "content": f"{cached['information']['description']}\n\n{self.guidance_prompt}",
                },
                {
                    "role": "user",
                    "content": f"The earlier interaction history has been summarised due to insufficient context. You should continue working based on the summary presented as follows:\n{cached['step'].metadata['summary']}\n\nThe latest observation is presented as follows:\n{cached['information']['feedback']}\n\n{cached['information']['instruction']}",
                },
            ]
            messages = list(cached["head"])
            for entry in cached["waitlist"]:
                messages.append(entry["assistant_message"])
                messages.append(entry["user_message"])
            self.token_chain.reset()
            prompt_tokens = self.token_chain.count(messages)
            response_tokens = 0
            step_metadata = cached["step"].metadata
            cached.update({
                "turn_index": len(records),
                "pre_tokens": context_tokens,
                "post_tokens": prompt_tokens,
                "aborted": step_metadata["aborted"],
                "valid_format": step_metadata["valid_format"],
                "summary": step_metadata["summary"],
                "summary_tokens": step_metadata["summary_tokens"],
                "clipped": step_metadata["clipped"],
            })
            compactions.append(cached)
            cached = None

        # The credits are calculated for each step.
        outcome_reward = sum(step.metadata["step_reward"] for step in steps if step.metadata["group"] == "action")

        for step in steps:
            if step.metadata["group"] == "action":
                step.metadata["credits"] = [
                    self._build_credit("outcome_reward", outcome_reward),
                    self._build_credit("format_reward", self._format_reward(step.metadata["valid_format"])),
                    self._build_credit("action_length", self._length_reward("action_length", step.metadata["num_tokens"])),
                ]
            step.reward = self._clip_reward(sum(credit["weight"] * credit["value"] for credit in step.metadata["credits"]))

        for compaction in compactions:
            step = compaction["step"]
            entity_recall = self._entity_recall(step.metadata["summary"], compaction["turn_index"], records)
            compaction["entity_recall"] = entity_recall
            step.metadata["entity_recall"] = entity_recall
            step.metadata["credits"] = [
                self._build_credit("outcome_reward", outcome_reward),
                self._build_credit("compaction_quality", entity_recall),
                self._build_credit("format_reward", self._format_reward(step.metadata["valid_format"])),
                self._build_credit("compaction_length", self._length_reward("compaction_length", step.metadata["summary_tokens"])),
            ]
            step.reward = self._clip_reward(sum(credit["weight"] * credit["value"] for credit in step.metadata["credits"]))
            if not validating:
                spec = self.credit_args["suffice_score"]
                step.metadata["credits"].append({
                    "name": "suffice_score",
                    "value": None,
                    "saturation": spec["saturation"],
                    "pending": {
                        "source": compaction["source_id"],
                        "target": compaction["target_id"],
                        "horizon": len(compaction["waitlist"]),
                    },
                    **{field: spec[field] for field in self.CREDIT_FIELDS},
                })

        # The metrics are computed for the episode.
        collections: Dict = await self.run_in_executor(self.env.compute_metrics)
        metrics = {f"metrics/{key}": float(np.mean(value)) for key, value in collections.items()}
        metrics["metrics/num_compactions"] = float(len(compactions))
        metrics["metrics/num_segments"] = float(len(compactions) + 1)
        if compactions:
            metrics["metrics/pre_tokens"] = float(np.mean([compaction["pre_tokens"] for compaction in compactions]))
            metrics["metrics/post_tokens"] = float(np.mean([compaction["post_tokens"] for compaction in compactions]))
            metrics["metrics/summary_tokens"] = float(np.mean([compaction["summary_tokens"] for compaction in compactions]))
            metrics["metrics/summary_clipped"] = float(np.mean([1.0 if compaction["clipped"] else 0.0 for compaction in compactions]))
            metrics["metrics/summary_aborted"] = float(np.mean([1.0 if compaction["aborted"] else 0.0 for compaction in compactions]))
            metrics["metrics/summary_format"] = float(np.mean([1.0 if compaction["valid_format"] else 0.0 for compaction in compactions]))
            metrics["metrics/summary_recall"] = float(np.mean([compaction["entity_recall"] for compaction in compactions]))
            metrics["metrics/summary_waitlist"] = float(np.mean([len(compaction["waitlist"]) for compaction in compactions]))

        # The trajectory containing the action steps is included firstly.
        trajectories: List[Trajectory] = [Trajectory(
            name="main_execution",
            task=self.task,
            steps=steps,
            reward=outcome_reward,
        )]

        # The trajectories containing the compaction steps are included secondly.
        for compaction in compactions:
            history = [Step(
                chat_completions=step.chat_completions,
                thought=step.thought,
                action=step.action,
                model_output=ModelOutput(
                    prompt_ids=list(step.model_output.prompt_ids),
                    completion_ids=list(step.model_output.completion_ids),
                    logprobs=[0.0] * len(step.model_output.completion_ids),
                    prompt_length=len(step.model_output.prompt_ids),
                    completion_length=len(step.model_output.completion_ids),
                ),
                metadata={
                    "group": "context",
                    "context_only": True,
                },
            ) for step in compaction["history"]]

            history.append(compaction["step"])

            trajectories.append(Trajectory(
                name="compaction_training",
                task=self.task,
                steps=history,
                reward=outcome_reward,
            ))

        # The trajectories containing the scoring steps are included thirdly.
        if not validating:
            self.token_chain.reset()
            for compaction in compactions:
                scoring_steps: List[Step] = []
                replayed_messages: List[Dict] = list(compaction["head"])

                prompt_ids = self.token_chain.encode(replayed_messages)
                completion_ids = []
                for index, entry in enumerate(compaction["waitlist"]):
                    step = entry["action_step"]
                    if index:
                        previous_entry = compaction["waitlist"][index - 1]
                        previous_step = previous_entry["action_step"]
                        previous_output = previous_step.model_output
                        previous_tokens = len(previous_output.prompt_ids + previous_output.completion_ids)
                        prompt_ids.extend(step.model_output.prompt_ids[previous_tokens:])
                        replayed_messages.append(previous_entry["user_message"])
                    completion_ids = list(step.model_output.completion_ids)
                    replayed_messages.append(entry["assistant_message"])
                    scoring_steps.append(Step(
                        chat_completions=self._fold_messages(replayed_messages),
                        thought=step.thought,
                        action=step.action,
                        model_output=ModelOutput(
                            prompt_ids=list(prompt_ids),
                            completion_ids=completion_ids,
                            logprobs=[0.0] * len(completion_ids),
                            prompt_length=len(prompt_ids),
                            completion_length=len(completion_ids),
                        ),
                        metadata={
                            "group": "scoring",
                            "target": compaction["source_id"],
                        },
                    ))
                    prompt_ids.extend(completion_ids)

                trajectories.append(Trajectory(
                    name="compaction_evaluation",
                    task=self.task,
                    steps=scoring_steps,
                    reward=0.0,
                ))

        # The episode is returned for training.
        episode = Episode(
            id=uid,
            task=self.task,
            is_correct=True,
            trajectories=trajectories,
            metrics=metrics,
        )
        return episode
