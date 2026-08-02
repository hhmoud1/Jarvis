"""Cloud text-to-speech via ElevenLabs (primary TTS backend).

Requests raw 22050Hz/16-bit/mono PCM directly (no MP3 decoding needed)
because that matches wyoming-satellite's default `snd` playback format, so
the audio can be forwarded to the satellite's speaker as-is.
"""
from __future__ import annotations

from elevenlabs import ElevenLabs

PCM_OUTPUT_FORMAT = "pcm_22050"


class ElevenLabsTTS:
    def __init__(
        self,
        api_key: str,
        voice_id: str,
        model_id: str = "eleven_turbo_v2_5",
    ) -> None:
        self.client = ElevenLabs(api_key=api_key)
        self.voice_id = voice_id
        self.model_id = model_id

    def synthesize_pcm16(self, text: str) -> bytes:
        chunks = self.client.text_to_speech.convert(
            voice_id=self.voice_id,
            text=text,
            model_id=self.model_id,
            output_format=PCM_OUTPUT_FORMAT,
        )
        return b"".join(chunks)
