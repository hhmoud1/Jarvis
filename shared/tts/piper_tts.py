"""Local text-to-speech via Piper - the offline fallback used when the
cloud TTS call fails or there's no internet connection.

Requires the `piper` binary and a downloaded `.onnx` voice model (see
README for setup). Most Piper voices synthesize at 22050Hz, matching
wyoming-satellite's default `snd` playback format.
"""
from __future__ import annotations

import subprocess

DEFAULT_SAMPLE_RATE = 22050


class PiperTTS:
    def __init__(
        self,
        model_path: str,
        piper_binary: str = "piper",
        sample_rate: int = DEFAULT_SAMPLE_RATE,
    ) -> None:
        self.model_path = model_path
        self.piper_binary = piper_binary
        self.sample_rate = sample_rate

    def synthesize_pcm16(self, text: str) -> bytes:
        proc = subprocess.run(
            [self.piper_binary, "--model", self.model_path, "--output-raw"],
            input=text.encode("utf-8"),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )
        return proc.stdout
