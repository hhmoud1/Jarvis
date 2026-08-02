"""Tool/function registry shared by both the local (Ollama) and cloud
(Anthropic) LLM clients.

Qwen3.5's native tool calling is the whole reason this file exists rather
than just being free-text Q&A - start with one real, working tool
(`get_current_time`) and add more here as Jarvis grows (weather, smart-home
control, etc). Each provider has its own tool-schema format, so the specs
below are declared once in a neutral shape and adapted per-provider by
`to_ollama_tools()` / `to_anthropic_tools()`.
"""
from __future__ import annotations

import datetime
from typing import Any, Callable, Dict, List


def _get_current_time(timezone: str = "local") -> str:
    return datetime.datetime.now().strftime("%A, %B %d, %Y at %I:%M %p")


TOOL_REGISTRY: Dict[str, Callable[..., str]] = {
    "get_current_time": _get_current_time,
}

TOOL_SPECS: List[Dict[str, Any]] = [
    {
        "name": "get_current_time",
        "description": "Get the current local date and time on the hub machine.",
        "parameters": {
            "type": "object",
            "properties": {
                "timezone": {
                    "type": "string",
                    "description": "IANA timezone name, or 'local' for the hub's local time.",
                }
            },
            "required": [],
        },
    },
]


def run_tool(name: str, arguments: Dict[str, Any]) -> str:
    fn = TOOL_REGISTRY.get(name)
    if fn is None:
        return f"Unknown tool: {name}"
    try:
        return fn(**arguments)
    except Exception as exc:  # defensive: never let a bad tool call crash the pipeline
        return f"Tool '{name}' failed: {exc}"


def to_ollama_tools() -> List[Dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": spec["name"],
                "description": spec["description"],
                "parameters": spec["parameters"],
            },
        }
        for spec in TOOL_SPECS
    ]


def to_anthropic_tools() -> List[Dict[str, Any]]:
    return [
        {
            "name": spec["name"],
            "description": spec["description"],
            "input_schema": spec["parameters"],
        }
        for spec in TOOL_SPECS
    ]
