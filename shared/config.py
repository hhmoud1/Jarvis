"""Configuration loading for both the Mac hub and the Pi-local fallback service.

Both deployments share the same pipeline code (see `shared/pipeline.py`) and
just flip different flags/values here: the hub enables the local Ollama LLM
and a larger local Whisper model, while the fallback service (running on the
Pi itself, for when the Mac hub is asleep/away) disables the local LLM so
every request goes straight to Claude, and uses a smaller local Whisper model
since it's running on Pi CPU rather than the Mac.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml
from dotenv import load_dotenv


@dataclass
class AppConfig:
    # Satellites to connect out to, e.g.:
    #   satellites:
    #     - name: bedroom
    #       uri: "tcp://jarvis-bedroom.local:10600"
    # (wyoming-satellite listens; we dial in - see shared/server.py for why.)
    satellites: List[Dict[str, str]] = field(default_factory=list)

    # Heartbeat listener so satellite/supervisor.py can tell whether this
    # deployment is up and reachable (only meaningful for the Mac hub - the
    # Pi-local fallback service doesn't need this, it's the process being
    # started/stopped, not the one being health-checked).
    heartbeat_host: str = "0.0.0.0"
    heartbeat_port: int = 10750

    # Speech-to-text
    local_stt_enabled: bool = True
    whisper_model_size: str = "small"
    whisper_device: str = "auto"
    whisper_compute_type: str = "default"

    # Local LLM (Ollama)
    local_llm_enabled: bool = True
    ollama_host: str = "http://127.0.0.1:11434"
    ollama_model: str = "robit/qwen3.5-9b-r7-research:q4km"

    # Cloud LLM (Anthropic Claude)
    anthropic_api_key: Optional[str] = None
    anthropic_model: str = "claude-sonnet-5"
    anthropic_effort: str = "low"

    # Cloud TTS (ElevenLabs)
    elevenlabs_api_key: Optional[str] = None
    elevenlabs_voice_id: Optional[str] = None
    elevenlabs_model_id: str = "eleven_turbo_v2_5"

    # Local TTS fallback (Piper) - matches wyoming-satellite's default snd
    # format (22050 Hz, 16-bit, mono), so no resampling is needed either way.
    piper_model_path: Optional[str] = None
    piper_binary: str = "piper"
    tts_rate: int = 22050

    # Conversation memory
    memory_db_path: str = "hub/data/conversations.db"
    memory_max_turns: int = 12

    @classmethod
    def load(cls, config_path: str) -> "AppConfig":
        """Load config from a YAML file, then layer environment variables
        (from a .env file at the repo root, if present) on top for secrets.
        """
        repo_root = Path(__file__).resolve().parent.parent
        load_dotenv(repo_root / ".env")

        data: Dict[str, Any] = {}
        path = Path(config_path)
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}

        config = cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})

        config.anthropic_api_key = os.environ.get("ANTHROPIC_API_KEY", config.anthropic_api_key)
        config.elevenlabs_api_key = os.environ.get("ELEVENLABS_API_KEY", config.elevenlabs_api_key)
        config.elevenlabs_voice_id = os.environ.get("ELEVENLABS_VOICE_ID", config.elevenlabs_voice_id)
        config.ollama_host = os.environ.get("OLLAMA_HOST", config.ollama_host)

        return config
