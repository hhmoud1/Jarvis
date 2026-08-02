"""Ties STT -> memory -> router -> LLM -> TTS together.

This one pipeline class backs both deployments described in the plan:

- Mac hub: local_stt_enabled=True (bigger Whisper model), local_llm_enabled=True
  (Qwen3.5-9B via Ollama), routing between local and cloud per query.
- Pi-local fallback service: local_stt_enabled=True (tiny/base Whisper model,
  light enough for Pi CPU), local_llm_enabled=False so every query goes
  straight to Claude - this is what keeps Jarvis working when the Mac hub is
  asleep or away, per the resilience requirement from planning.

Which backends actually get constructed is entirely config-driven (see
`shared/config.py`), so `hub/run.py` and `satellite/fallback_service/run.py`
just point this at two different config files.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Iterator, List, Optional

from .config import AppConfig
from .llm.cloud_anthropic import CloudAnthropicLLM
from .llm.local_ollama import LocalOllamaLLM
from .llm.router import should_use_cloud
from .memory import ConversationMemory
from .stt.whisper_local import LocalWhisperSTT
from .tts.elevenlabs_tts import ElevenLabsTTS
from .tts.piper_tts import PiperTTS

_LOGGER = logging.getLogger(__name__)

# Split streamed text into sentences as soon as a sentence-ending punctuation
# mark is seen, so TTS can start on sentence 1 while the LLM is still
# generating sentence 2+.
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+")


@dataclass
class TtsAudio:
    audio: bytes
    rate: int
    width: int
    channels: int


class JarvisPipeline:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.memory = ConversationMemory(config.memory_db_path, max_turns=config.memory_max_turns)

        self.stt: Optional[LocalWhisperSTT] = None
        if config.local_stt_enabled:
            self.stt = LocalWhisperSTT(
                model_size=config.whisper_model_size,
                device=config.whisper_device,
                compute_type=config.whisper_compute_type,
            )

        self.local_llm: Optional[LocalOllamaLLM] = None
        if config.local_llm_enabled:
            self.local_llm = LocalOllamaLLM(model=config.ollama_model, host=config.ollama_host)

        self.cloud_llm: Optional[CloudAnthropicLLM] = None
        if config.anthropic_api_key:
            self.cloud_llm = CloudAnthropicLLM(
                api_key=config.anthropic_api_key,
                model=config.anthropic_model,
                effort=config.anthropic_effort,
            )

        self.cloud_tts: Optional[ElevenLabsTTS] = None
        if config.elevenlabs_api_key and config.elevenlabs_voice_id:
            self.cloud_tts = ElevenLabsTTS(
                api_key=config.elevenlabs_api_key,
                voice_id=config.elevenlabs_voice_id,
                model_id=config.elevenlabs_model_id,
            )

        self.local_tts: Optional[PiperTTS] = None
        if config.piper_model_path:
            self.local_tts = PiperTTS(
                model_path=config.piper_model_path,
                piper_binary=config.piper_binary,
                sample_rate=config.tts_rate,
            )

        if self.local_llm is None and self.cloud_llm is None:
            raise RuntimeError("No LLM backend configured (need Ollama and/or ANTHROPIC_API_KEY)")
        if self.cloud_tts is None and self.local_tts is None:
            raise RuntimeError("No TTS backend configured (need ELEVENLABS_API_KEY or piper_model_path)")

    # -- Speech-to-text ----------------------------------------------------

    def transcribe(self, audio_bytes: bytes, rate: int) -> str:
        if self.stt is None:
            raise RuntimeError("No STT backend configured for this deployment")
        return self.stt.transcribe_pcm16(audio_bytes, rate=rate)

    # -- LLM ---------------------------------------------------------------

    def generate_reply_sentences(self, session_id: str, user_text: str) -> Iterator[str]:
        """Streams complete sentences of Jarvis's reply as they become ready,
        and records the full turn in conversation memory once done.
        """
        history = self.memory.get_recent_messages(session_id)
        messages = history + [{"role": "user", "content": user_text}]

        use_cloud = self.local_llm is None or should_use_cloud(user_text)
        if use_cloud and self.cloud_llm is not None:
            _LOGGER.info("[%s] routing to cloud LLM (Claude)", session_id)
            token_stream = self.cloud_llm.stream_reply(messages)
        elif self.local_llm is not None:
            _LOGGER.info("[%s] routing to local LLM (Qwen3.5-9B)", session_id)
            token_stream = self.local_llm.stream_reply(messages)
        else:
            _LOGGER.info("[%s] local LLM unavailable, falling back to cloud", session_id)
            token_stream = self.cloud_llm.stream_reply(messages)

        full_reply: List[str] = []
        buffer = ""
        for token in token_stream:
            buffer += token
            full_reply.append(token)
            while True:
                match = _SENTENCE_BOUNDARY.search(buffer)
                if not match:
                    break
                sentence, buffer = buffer[: match.start() + 1], buffer[match.end() :]
                sentence = sentence.strip()
                if sentence:
                    yield sentence

        if buffer.strip():
            yield buffer.strip()

        self.memory.add_message(session_id, "user", user_text)
        self.memory.add_message(session_id, "assistant", "".join(full_reply).strip())

    # -- Text-to-speech ------------------------------------------------------

    def synthesize(self, text: str) -> TtsAudio:
        if self.cloud_tts is not None:
            try:
                audio = self.cloud_tts.synthesize_pcm16(text)
                return TtsAudio(audio=audio, rate=self.config.tts_rate, width=2, channels=1)
            except Exception:
                _LOGGER.exception("Cloud TTS failed, falling back to local Piper")

        if self.local_tts is not None:
            audio = self.local_tts.synthesize_pcm16(text)
            return TtsAudio(audio=audio, rate=self.local_tts.sample_rate, width=2, channels=1)

        raise RuntimeError("No TTS backend available (cloud failed and no local Piper fallback configured)")
