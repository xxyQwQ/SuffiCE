"""Token-in-token-out for a workflow that keeps one growing conversation.

Rendering the chat and encoding it on every call hands the model its own past
turns back in canonical tokenisation, while it sampled them token by token and
need not have written them canonically: ``encode(decode(ids))`` can split the
same text differently. The prompt then stops extending the previous
prompt + completion, and the transform opens a new row whose prompt is the whole
history, cut from the left down to ``data.max_prompt_length``.
:class:`TokenChain` keeps the sampled ids instead and encodes only what was
appended after them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

if TYPE_CHECKING:
    from rllm.engine.rollout import ModelOutput, RolloutEngine


class TokenChain:
    """The token ids of one context segment, extended rather than re-encoded.

    ``chain_ids`` is what the model was sent and sampled through the last
    committed call, and ``chain_text`` is the rendered chat those ids stand for.
    A chat whose rendering starts with ``chain_text`` is sent as ``chain_ids``
    plus the encoded remainder. Any other chat -- the first call, a rebuilt
    context, a window that has started sliding -- is encoded whole, which is what
    every call did before.

    Encoding the remainder on its own equals encoding it in place only because
    ``chain_text`` ends on the turn-close special token, which the tokenizer
    splits on before it merges anything. So the chain is kept only for a parser
    that closes an assistant turn with a single token (its ``eot_token``) and
    replays a turn as ``generation prompt + text + close``, and only on an engine
    that generates from token ids. Anywhere else the prefix test fails or the
    chain is never started, and every call takes the engine's own path.
    """

    def __init__(self, rollout_engine: RolloutEngine):
        self.rollout_engine = rollout_engine
        self.chat_parser = getattr(rollout_engine, "chat_parser", None)
        self.tokenizer = getattr(rollout_engine, "tokenizer", None)
        self.accumulate_reasoning = getattr(rollout_engine, "accumulate_reasoning", False)
        self.close_text, self.close_id = self._resolve_close()
        self.enabled = self.close_id is not None and getattr(rollout_engine, "supports_token_in_token_out", False)
        self.reset()

    def _resolve_close(self) -> Tuple[Optional[str], Optional[int]]:
        close_text = (getattr(self.chat_parser, "eot_token", None) or "").strip()
        if not close_text or self.tokenizer is None:
            return None, None
        close_ids = self.tokenizer.encode(close_text, add_special_tokens=False)
        if len(close_ids) != 1:
            return None, None
        return close_text, close_ids[0]

    def reset(self) -> None:
        """Forget the segment, so the next chat is encoded whole."""
        self.chain_ids: List[int] = []
        self.chain_text: str = ""

    def _render(self, messages: List[Dict]) -> str:
        return self.chat_parser.parse(
            messages,
            is_first_msg=True,
            add_generation_prompt=True,
            accumulate_reasoning=self.accumulate_reasoning,
        )

    def _encode(self, text: str) -> List[int]:
        if self.chain_text and text.startswith(self.chain_text):
            return self.chain_ids + self.tokenizer.encode(text[len(self.chain_text):], add_special_tokens=False)
        return self.tokenizer.encode(text, add_special_tokens=False)

    def encode(self, messages: List[Dict]) -> List[int]:
        """The token ids this chat is sent as."""
        return self._encode(self._render(messages))

    def count(self, messages: List[Dict]) -> int:
        """How many tokens this chat is sent as, which is what a budget has to be charged."""
        return len(self.encode(messages))

    async def generate(self, messages: List[Dict], commit: bool = True, **kwargs) -> ModelOutput:
        """One generation, sent as :meth:`encode` would send it.

        The chain is extended through the reply unless ``commit`` is off, which is
        for a call that branches off the conversation -- a summary whose request
        replaces the latest observation -- so the turns after it still extend the
        turn before it.
        """
        engine = self.rollout_engine
        if not self.enabled or any(message.get("images") for message in messages):
            return await engine.get_model_response(messages, **kwargs)

        text = self._render(messages)
        prompt_ids = self._encode(text)
        weight_version = engine.weight_version
        token_output = await engine.get_token_output_from_token_input(prompt_ids, **kwargs)
        model_output = engine.assemble_model_output(prompt_ids, token_output, prompt_ids=prompt_ids)
        model_output.weight_version = weight_version

        if commit:
            completion_ids = list(model_output.completion_ids)
            # A reply the generation cap cut off has no close, but its replay renders one.
            if not completion_ids or completion_ids[-1] != self.close_id:
                completion_ids.append(self.close_id)
            self.chain_ids = prompt_ids + completion_ids
            self.chain_text = text + (model_output.text or "") + self.close_text
        return model_output
