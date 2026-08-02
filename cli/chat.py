"""Quick manual test harness for the AI pipeline - no satellite, no
Wyoming networking, no microphone required. Exercises exactly the same
`JarvisPipeline` the hub uses, just driven by typed text instead of audio.

Usage (from the repo root):

    .venv/bin/python -m cli.chat
    .venv/bin/python -m cli.chat --config hub/config.yaml
    .venv/bin/python -m cli.chat --no-speak   # skip TTS, just print replies

Type a message and press enter; type 'quit' to exit. Each reply sentence is
synthesized and saved as cli/output/reply_XX.wav so you can listen to it.
"""
from __future__ import annotations

import argparse
import logging
import sys
import wave
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from shared.config import AppConfig  # noqa: E402
from shared.pipeline import JarvisPipeline  # noqa: E402


def _save_wav(path: Path, audio: bytes, rate: int, width: int, channels: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(channels)
        wav_file.setsampwidth(width)
        wav_file.setframerate(rate)
        wav_file.writeframes(audio)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(REPO_ROOT / "hub" / "config.yaml"))
    parser.add_argument("--session", default="cli-test")
    parser.add_argument("--no-speak", action="store_true", help="Skip TTS, just print text")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    config = AppConfig.load(args.config)
    config.memory_db_path = str(REPO_ROOT / config.memory_db_path)
    pipeline = JarvisPipeline(config)

    output_dir = REPO_ROOT / "cli" / "output"
    reply_index = 0

    print("Jarvis CLI test chat. Type 'quit' to exit.\n")
    while True:
        try:
            user_text = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if not user_text:
            continue
        if user_text.lower() in ("quit", "exit"):
            break

        for sentence in pipeline.generate_reply_sentences(args.session, user_text):
            print(f"jarvis> {sentence}")

            if args.no_speak:
                continue

            try:
                tts_audio = pipeline.synthesize(sentence)
            except Exception as exc:
                print(f"  (TTS failed: {exc})")
                continue

            reply_index += 1
            wav_path = output_dir / f"reply_{reply_index:02d}.wav"
            _save_wav(wav_path, tts_audio.audio, tts_audio.rate, tts_audio.width, tts_audio.channels)
            print(f"  (saved audio to {wav_path})")


if __name__ == "__main__":
    main()
