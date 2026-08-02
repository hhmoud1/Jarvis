"""Local LLM client (Ollama, Qwen3.5-9B).

Uses `robit/qwen3.5-9b-r7-research:q4km` by default rather than the plain
`qwen3.5:9b` tag - the plain tag has reported tool-call XML
parsing/template-rendering bugs in Ollama, while this community fine-tune
ships the correct `RENDERER qwen3.5` + `PARSER qwen3.5` config needed for
reliable tool calling and thinking mode via Ollama's `/api/chat`.
"""
from __future__ import annotations

from typing import Dict, Iterator, List

import ollama

from .tools import run_tool, to_ollama_tools

SYSTEM_PROMPT = (
    "You are Jarvis, a helpful, concise home voice assistant running "
    "locally on the user's MacBook. The user is talking to you through a "
    "microphone and your reply will be read aloud, so keep answers short "
    "and conversational. Use tools when they would give a more accurate "
    "answer than guessing."
)


class LocalOllamaLLM:
    def __init__(self, model: str, host: str = "http://127.0.0.1:11434") -> None:
        self.model = model
        self.client = ollama.Client(host=host)

    def stream_reply(self, messages: List[Dict[str, str]]) -> Iterator[str]:
        """Yields response text as it's generated.

        Qwen3.5's tool_calls arrive as a complete field on a chunk (not
        incremental deltas), so we watch for them while streaming: if the
        model calls a tool, we run it and make a follow-up streaming call
        with the tool result instead of speaking anything from that first
        pass.
        """
        chat_messages: List[dict] = [{"role": "system", "content": SYSTEM_PROMPT}, *messages]

        pending_tool_calls = []
        for chunk in self.client.chat(
            model=self.model,
            messages=chat_messages,
            tools=to_ollama_tools(),
            stream=True,
            think=True,
        ):
            message = chunk["message"]
            tool_calls = message.get("tool_calls")
            if tool_calls:
                pending_tool_calls.extend(tool_calls)
                continue

            text = message.get("content") or ""
            if text:
                yield text

        if not pending_tool_calls:
            return

        chat_messages.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [tc.model_dump() for tc in pending_tool_calls],
            }
        )
        for call in pending_tool_calls:
            fn = call["function"]
            result = run_tool(fn["name"], fn.get("arguments") or {})
            chat_messages.append({"role": "tool", "content": result, "name": fn["name"]})

        for chunk in self.client.chat(
            model=self.model,
            messages=chat_messages,
            stream=True,
            think=True,
        ):
            text = chunk["message"].get("content") or ""
            if text:
                yield text
