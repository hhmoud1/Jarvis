"""Entrypoint for the Pi-local fallback brain.

Runs directly on the Pi (started/stopped by satellite/supervisor.py via
systemd) and connects to the local satellite over loopback, so Jarvis keeps
working even when the Mac hub is asleep or off the network. Everything here
is cloud (Claude + ElevenLabs), except a tiny local Whisper model for STT.

Usage (on the Pi, from the install directory):

    .venv/bin/python -m fallback_service.run
"""
from __future__ import annotations

import asyncio
import logging
import sys
from pathlib import Path

INSTALL_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(INSTALL_DIR))

from shared.config import AppConfig  # noqa: E402
from shared.pipeline import JarvisPipeline  # noqa: E402
from shared.server import SatelliteTarget, serve  # noqa: E402


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    config = AppConfig.load(str(INSTALL_DIR / "fallback_service" / "config.yaml"))
    config.memory_db_path = str(INSTALL_DIR / config.memory_db_path)

    pipeline = JarvisPipeline(config)
    targets = [SatelliteTarget(name=s["name"], uri=s["uri"]) for s in config.satellites]

    asyncio.run(serve(pipeline, targets))


if __name__ == "__main__":
    main()
