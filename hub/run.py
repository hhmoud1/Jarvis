"""Entrypoint for the Mac hub.

Usage (from the repo root):

    .venv/bin/python -m hub.run

Requires Ollama running locally with the configured model pulled, e.g.:

    ollama pull robit/qwen3.5-9b-r7-research:q4km
"""
from __future__ import annotations

import asyncio
import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from shared.config import AppConfig  # noqa: E402
from shared.heartbeat import run_heartbeat_server  # noqa: E402
from shared.pipeline import JarvisPipeline  # noqa: E402
from shared.server import SatelliteTarget, serve  # noqa: E402


async def _main() -> None:
    config = AppConfig.load(str(REPO_ROOT / "hub" / "config.yaml"))
    config.memory_db_path = str(REPO_ROOT / config.memory_db_path)

    pipeline = JarvisPipeline(config)
    targets = [SatelliteTarget(name=s["name"], uri=s["uri"]) for s in config.satellites]

    await asyncio.gather(
        serve(pipeline, targets),
        run_heartbeat_server(config.heartbeat_host, config.heartbeat_port),
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    asyncio.run(_main())


if __name__ == "__main__":
    main()
