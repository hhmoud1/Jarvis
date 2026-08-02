"""Mock `wyoming-satellite` for testing `shared/server.py`'s client logic
end-to-end, without any real Pi or microphone.

Runs a tiny Wyoming server (exactly like the real wyoming-satellite does -
see shared/server.py's docstring for why it's the satellite that listens).
Once the hub connects and sends RunSatellite, it feeds the hub a WAV file's
audio as the "spoken command", then saves whatever audio the hub sends back
as its reply.

Usage:

    # Terminal 1 - point the hub at this mock instead of a real Pi:
    #   in hub/config.yaml, set satellites[0].uri to "tcp://127.0.0.1:10600"
    .venv/bin/python -m hub.run

    # Terminal 2:
    .venv/bin/python -m cli.mock_satellite --wav some_16khz_mono_speech.wav
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import sys
import wave
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from wyoming.asr import Transcript  # noqa: E402
from wyoming.audio import AudioChunk, AudioStop, wav_to_chunks  # noqa: E402
from wyoming.event import Event  # noqa: E402
from wyoming.pipeline import PipelineStage, RunPipeline  # noqa: E402
from wyoming.satellite import RunSatellite  # noqa: E402
from wyoming.server import AsyncEventHandler, AsyncServer  # noqa: E402

_LOGGER = logging.getLogger(__name__)


class MockSatelliteHandler(AsyncEventHandler):
    def __init__(self, wav_path: Path, output_path: Path, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.wav_path = wav_path
        self.output_path = output_path
        self._reply_frames = []
        self._reply_format = None

    async def handle_event(self, event: Event) -> bool:
        if RunSatellite.is_type(event.type):
            _LOGGER.info("Hub is ready - streaming test utterance from %s", self.wav_path)
            await self._stream_utterance()
            return True

        if Transcript.is_type(event.type):
            _LOGGER.info("Transcript from hub: %r", Transcript.from_event(event).text)
            return True

        if AudioChunk.is_type(event.type):
            chunk = AudioChunk.from_event(event)
            self._reply_format = (chunk.rate, chunk.width, chunk.channels)
            self._reply_frames.append(chunk.audio)
            return True

        if AudioStop.is_type(event.type):
            self._save_reply()
            return True

        return True

    async def _stream_utterance(self) -> None:
        await self.write_event(
            RunPipeline(start_stage=PipelineStage.ASR, end_stage=PipelineStage.TTS).event()
        )

        with wave.open(str(self.wav_path), "rb") as wav_file:
            for wav_event in wav_to_chunks(wav_file, samples_per_chunk=1024):
                await self.write_event(wav_event.event())
                await asyncio.sleep(0.01)  # pace it a little, like a real mic would

        # A couple seconds of silence so the server's VAD notices speech ended.
        for _ in range(30):
            await self.write_event(
                AudioChunk(rate=16000, width=2, channels=1, audio=bytes(2048)).event()
            )
            await asyncio.sleep(0.05)

        _LOGGER.info("Finished streaming utterance, waiting for reply...")

    def _save_reply(self) -> None:
        if not self._reply_frames or self._reply_format is None:
            return

        rate, width, channels = self._reply_format
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(self.output_path), "wb") as out:
            out.setnchannels(channels)
            out.setsampwidth(width)
            out.setframerate(rate)
            out.writeframes(b"".join(self._reply_frames))

        _LOGGER.info("Saved Jarvis's reply audio to %s", self.output_path)
        self._reply_frames = []


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wav", required=True, help="16kHz mono WAV file to use as the test utterance")
    parser.add_argument("--uri", default="tcp://0.0.0.0:10600")
    parser.add_argument("--output", default=str(REPO_ROOT / "cli" / "output" / "mock_reply.wav"))
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    server = AsyncServer.from_uri(args.uri)
    _LOGGER.info("Mock satellite listening on %s - point hub/config.yaml at this address", args.uri)

    def handler_factory(reader, writer):
        return MockSatelliteHandler(Path(args.wav), Path(args.output), reader, writer)

    await server.run(handler_factory)


if __name__ == "__main__":
    asyncio.run(main())
