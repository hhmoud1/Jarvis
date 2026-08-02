"""Cloud LLM client (Anthropic Claude).

Streams text directly (rather than doing a non-streaming "does it need a
tool" pass first) so the common case - a plain conversational answer -
starts being spoken as soon as possible. `effort` defaults to "low" since
this is a home voice assistant where snappy responses matter more than
maximum reasoning depth for most requests; bump it in config.yaml for
harder queries if you want deeper reasoning at the cost of latency.
"""
from __future__ import annotations

from typing import Dict, Iterator, List

import anthropic

from .tools import run_tool, to_anthropic_tools

SYSTEM_PROMPT = (
    "You are Jarvis, a helpful, concise home voice assistant. The user is "
    "talking to you through a microphone and your reply will be read aloud, "
    "so keep it natural, warm, and to the point. Use tools when they would "
    "give a more accurate answer than guessing."
)

MAX_TOKENS = 1024


class CloudAnthropicLLM:
    def __init__(
        self,
        api_key: str,
        model: str = "claude-sonnet-5",
        effort: str = "low",
    ) -> None:
        self.client = anthropic.Anthropic(api_key=api_key)
        self.model = model
        self.effort = effort

    def _output_config(self):
        return {"effort": self.effort} if self.effort else None

    def stream_reply(self, messages: List[Dict[str, str]]) -> Iterator[str]:
        chat_messages: List[dict] = list(messages)

        kwargs = dict(
            model=self.model,
            max_tokens=MAX_TOKENS,
            system=SYSTEM_PROMPT,
            messages=chat_messages,
            tools=to_anthropic_tools(),
        )
        output_config = self._output_config()
        if output_config:
            kwargs["output_config"] = output_config

        with self.client.messages.stream(**kwargs) as stream:
            for text in stream.text_stream:
                yield text
            final_message = stream.get_final_message()

        tool_uses = [block for block in final_message.content if block.type == "tool_use"]
        if not tool_uses:
            return

        chat_messages.append({"role": "assistant", "content": final_message.content})
        tool_results = []
        for block in tool_uses:
            result = run_tool(block.name, block.input or {})
            tool_results.append(
                {"type": "tool_result", "tool_use_id": block.id, "content": result}
            )
        chat_messages.append({"role": "user", "content": tool_results})

        with self.client.messages.stream(
            model=self.model,
            max_tokens=MAX_TOKENS,
            system=SYSTEM_PROMPT,
            messages=chat_messages,
        ) as stream:
            for text in stream.text_stream:
                yield text
