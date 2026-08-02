"""Wyoming client that connects OUT to one or more `wyoming-satellite`
instances and plays the role Home Assistant's Assist pipeline normally
plays for them (we're deliberately not running Home Assistant - see the
plan's "Option C": borrow the satellite plumbing, write our own brain).

IMPORTANT, and easy to get backwards (I did, first pass): `wyoming-satellite`
itself runs a Wyoming *server* (see `wyoming_satellite/__main__.py`, which
calls `AsyncServer.from_uri(args.uri)` and waits for a connection) - it is
whoever plays the "hub" role that must *dial in* as a client. That's exactly
what makes the resilience/fallback story simple: both the Mac hub and the
Pi-local fallback service independently try to hold a client connection to
the same satellite address, `wyoming-satellite` only lets one controller be
connected at a time (rejects a second concurrent one), and `supervisor.py`
just starts/stops the fallback service based on whether the Mac hub is
reachable - nothing about the satellite's own config ever needs to change.

Protocol flow this implements, grounded in reading `wyoming_satellite`'s own
source (`WakeStreamingSatellite` in `wyoming_satellite/satellite.py`) rather
than guessed from docs:

1. On connect, we send `RunSatellite` - this tells the satellite it's safe to
   start listening for its (locally-running) wake word.
2. When the satellite's wake word fires, it sends us `RunPipeline` and then
   streams raw `AudioChunk` events *continuously* - critically, it does NOT
   send its own `AudioStop`, because there's no local VAD in this mode. So
   *we* decide when the user stopped talking, using Silero VAD
   (`shared/vad.py`).
3. Once we detect end-of-speech, we run STT, send back a `Transcript` (this
   also signals the satellite to stop streaming and go back to listening for
   the wake word), then run the LLM and TTS and stream the spoken reply back
   as `AudioStart`/`AudioChunk`*/`AudioStop`, which the satellite forwards
   straight to its speaker.
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import List

from wyoming.asr import Transcript
from wyoming.audio import AudioChunk, AudioChunkConverter, AudioStart, AudioStop
from wyoming.client import AsyncClient
from wyoming.event import Event
from wyoming.pipeline import RunPipeline
from wyoming.satellite import RunSatellite

from .pipeline import JarvisPipeline
from .vad import UtteranceDetector

_LOGGER = logging.getLogger(__name__)

# Matches wyoming-satellite's MicSettings/WakeSettings defaults.
INPUT_RATE = 16000
INPUT_WIDTH = 2
INPUT_CHANNELS = 1

# How many bytes of synthesized audio to send per AudioChunk event.
TTS_CHUNK_SAMPLES = 1024

RECONNECT_SECONDS = 5


@dataclass
class SatelliteTarget:
    name: str
    uri: str


class SatelliteSession:
    """Owns one persistent client connection to one satellite."""

    def __init__(self, pipeline: JarvisPipeline, target: SatelliteTarget) -> None:
        self.pipeline = pipeline
        self.target = target
        self.session_id = target.name
        self._converter = AudioChunkConverter(rate=INPUT_RATE, width=INPUT_WIDTH, channels=INPUT_CHANNELS)
        self._audio_buffer = bytearray()
        self._in_utterance = False
        self._utterance_detector = UtteranceDetector()

    async def run_forever(self) -> None:
        """Reconnect loop - keeps trying to hold the satellite connection.

        If another client (e.g. the Pi-local fallback service) is currently
        holding it, our connection attempts will keep getting dropped until
        supervisor.py decides to let us take over.
        """
        while True:
            try:
                await self._run_once()
            except asyncio.CancelledError:
                raise
            except (ConnectionError, OSError) as exc:
                _LOGGER.warning("[%s] cannot reach satellite (%s), retrying in %ss", self.target.name, exc, RECONNECT_SECONDS)
            except Exception:
                _LOGGER.exception("[%s] session error, retrying in %ss", self.target.name, RECONNECT_SECONDS)
            await asyncio.sleep(RECONNECT_SECONDS)

    async def _run_once(self) -> None:
        client = AsyncClient.from_uri(self.target.uri)
        await client.connect()
        _LOGGER.info("[%s] connected to satellite at %s", self.target.name, self.target.uri)
        try:
            await client.write_event(RunSatellite().event())
            while True:
                event = await client.read_event()
                if event is None:
                    _LOGGER.warning("[%s] satellite disconnected", self.target.name)
                    return
                await self._handle_event(client, event)
        finally:
            await client.disconnect()

    async def _handle_event(self, client: AsyncClient, event: Event) -> None:
        if RunPipeline.is_type(event.type):
            self._audio_buffer.clear()
            self._utterance_detector.reset()
            self._in_utterance = True
            return

        if AudioChunk.is_type(event.type):
            if not self._in_utterance:
                return

            chunk = self._converter.convert(AudioChunk.from_event(event))
            self._audio_buffer.extend(chunk.audio)

            if self._utterance_detector.process(chunk.audio):
                await self._finish_utterance(client)
            return

        if AudioStop.is_type(event.type):
            if self._in_utterance:
                await self._finish_utterance(client)
            return

    async def _finish_utterance(self, client: AsyncClient) -> None:
        self._in_utterance = False
        audio_bytes = bytes(self._audio_buffer)
        self._audio_buffer.clear()

        if not audio_bytes:
            await client.write_event(Transcript(text="").event())
            return

        try:
            text = await asyncio.to_thread(self.pipeline.transcribe, audio_bytes, INPUT_RATE)
        except Exception:
            _LOGGER.exception("[%s] STT failed", self.target.name)
            await client.write_event(Transcript(text="").event())
            return

        _LOGGER.info("[%s] heard: %s", self.target.name, text)
        # Sending Transcript is what tells the satellite this turn is over
        # and it should go back to listening for the wake word.
        await client.write_event(Transcript(text=text).event())

        if not text.strip():
            return

        try:
            for sentence in self.pipeline.generate_reply_sentences(self.session_id, text):
                _LOGGER.info("[%s] jarvis: %s", self.target.name, sentence)
                await self._speak(client, sentence)
        except Exception:
            _LOGGER.exception("[%s] reply generation failed", self.target.name)

    async def _speak(self, client: AsyncClient, sentence: str) -> None:
        try:
            tts_audio = await asyncio.to_thread(self.pipeline.synthesize, sentence)
        except Exception:
            _LOGGER.exception("[%s] TTS failed for sentence: %s", self.target.name, sentence)
            return

        await client.write_event(
            AudioStart(rate=tts_audio.rate, width=tts_audio.width, channels=tts_audio.channels).event()
        )

        chunk_size = tts_audio.width * tts_audio.channels * TTS_CHUNK_SAMPLES
        for start in range(0, len(tts_audio.audio), chunk_size):
            piece = tts_audio.audio[start : start + chunk_size]
            await client.write_event(
                AudioChunk(
                    rate=tts_audio.rate,
                    width=tts_audio.width,
                    channels=tts_audio.channels,
                    audio=piece,
                ).event()
            )

        await client.write_event(AudioStop().event())


async def serve(pipeline: JarvisPipeline, targets: List[SatelliteTarget]) -> None:
    if not targets:
        raise RuntimeError("No satellites configured - add at least one to config.yaml")

    sessions = [SatelliteSession(pipeline, target) for target in targets]
    await asyncio.gather(*(session.run_forever() for session in sessions))
