"""Server-side end-of-utterance detection.

A `wyoming-satellite` running local wake-word detection (our setup) does not
send an `AudioStop` on its own - it just keeps streaming microphone audio
after the wake word until *we* tell it the turn is over (by sending back a
`Transcript`). So the hub is responsible for deciding when the user has
stopped talking. We use the same Silero VAD model `wyoming-satellite` itself
uses, just running here on the received audio instead of on the satellite.

`pysilero_vad` requires *exactly* 512 samples (1024 bytes of 16kHz 16-bit
mono PCM) per call - not the 1024-*sample* chunks wyoming-satellite's mic
service sends by default - so this buffers incoming audio and evaluates it
in fixed 512-sample windows regardless of how it arrives.
"""
from __future__ import annotations

from pysilero_vad import SileroVoiceActivityDetector

_WINDOW_SAMPLES = 512
_WINDOW_BYTES = _WINDOW_SAMPLES * 2  # 16-bit mono
_WINDOW_MS = _WINDOW_SAMPLES / 16000 * 1000  # audio is always 16kHz by the time it gets here


class UtteranceDetector:
    def __init__(
        self,
        threshold: float = 0.5,
        min_speech_ms: float = 250.0,
        end_silence_ms: float = 900.0,
        max_utterance_ms: float = 15_000.0,
    ) -> None:
        self._vad = SileroVoiceActivityDetector()
        self.threshold = threshold
        self.min_speech_ms = min_speech_ms
        self.end_silence_ms = end_silence_ms
        self.max_utterance_ms = max_utterance_ms
        self._buffer = bytearray()
        self.reset()

    def reset(self) -> None:
        self._vad.reset()
        self._buffer.clear()
        self._speech_ms = 0.0
        self._silence_ms = 0.0
        self._total_ms = 0.0
        self._heard_speech = False

    def process(self, chunk: bytes) -> bool:
        """Feed a chunk of 16-bit mono 16kHz PCM audio (any length).

        Returns True once the utterance is considered finished (speech
        followed by enough silence, or a hard max-duration safety cap).
        """
        self._buffer.extend(chunk)

        done = False
        while len(self._buffer) >= _WINDOW_BYTES:
            window = bytes(self._buffer[:_WINDOW_BYTES])
            del self._buffer[:_WINDOW_BYTES]
            if self._process_window(window):
                done = True

        return done

    def _process_window(self, window: bytes) -> bool:
        is_speech = self._vad(window) >= self.threshold
        self._total_ms += _WINDOW_MS

        if is_speech:
            self._speech_ms += _WINDOW_MS
            self._silence_ms = 0.0
            if self._speech_ms >= self.min_speech_ms:
                self._heard_speech = True
        elif self._heard_speech:
            self._silence_ms += _WINDOW_MS

        if self._heard_speech and self._silence_ms >= self.end_silence_ms:
            return True

        return self._total_ms >= self.max_utterance_ms
