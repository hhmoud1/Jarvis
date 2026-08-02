"""Local speech-to-text using faster-whisper.

Runs on the Mac hub (larger model, e.g. "small"/"medium") and, in the
Pi-local fallback deployment, on the Pi itself with a smaller model (e.g.
"tiny"/"base") so the assistant keeps working even when the Mac is
unreachable.
"""
from __future__ import annotations

import numpy as np
from faster_whisper import WhisperModel

EXPECTED_RATE = 16000


class LocalWhisperSTT:
    def __init__(
        self,
        model_size: str = "small",
        device: str = "auto",
        compute_type: str = "default",
    ) -> None:
        self._model = WhisperModel(model_size, device=device, compute_type=compute_type)

    def transcribe_pcm16(self, audio_bytes: bytes, rate: int = EXPECTED_RATE) -> str:
        if not audio_bytes:
            return ""

        if rate != EXPECTED_RATE:
            raise ValueError(
                f"LocalWhisperSTT expects {EXPECTED_RATE}Hz audio, got {rate}Hz. "
                "Convert with wyoming.audio.AudioChunkConverter before calling."
            )

        audio = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0

        segments, _info = self._model.transcribe(
            audio,
            language="en",
            beam_size=5,
            # End-of-utterance is already handled by our own VAD (shared/vad.py)
            # before this is ever called, so we don't need whisper's VAD too.
            vad_filter=False,
        )
        return " ".join(segment.text.strip() for segment in segments).strip()
