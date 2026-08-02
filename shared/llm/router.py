"""Local-vs-cloud routing.

v1 is a simple, fast heuristic (no extra model call needed): short,
conversational, "basic query" style questions stay on the local Qwen3.5-9B
model; anything that smells like it needs current information, deep
reasoning, or long-form output gets escalated to Claude.

Since Qwen3.5-9B has native tool calling, a natural v2 upgrade here is to
give the local model an `escalate_to_cloud` tool and let it decide for
itself mid-conversation, instead of (or in addition to) this keyword/length
heuristic. Keeping that as a documented next step rather than building it
now keeps the first working version simple to reason about and debug.
"""
from __future__ import annotations

_CLOUD_KEYWORDS = (
    "today",
    "latest",
    "news",
    "current",
    "right now",
    "search",
    "look up",
    "lookup",
    "write me",
    "write a",
    "code",
    "debug",
    "explain in detail",
    "compare",
    "research",
    "analyze",
    "essay",
    "summarize this",
    "use the cloud",
    "ask claude",
)

MAX_LOCAL_WORDS = 40


def should_use_cloud(user_text: str) -> bool:
    text = user_text.lower()
    if any(keyword in text for keyword in _CLOUD_KEYWORDS):
        return True
    if len(text.split()) > MAX_LOCAL_WORDS:
        return True
    return False
