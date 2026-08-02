#!/usr/bin/env python3
"""Resilience supervisor - runs on the Pi.

Because `wyoming-satellite` is the one running a listening server (see
`shared/server.py`'s big comment for why), it never needs to know about
"the hub" vs "the fallback" at all - both are just clients trying to connect
to it, and it only lets one of them hold the connection at a time.

So the fallback story is simple: this supervisor just checks whether the Mac
hub is reachable (via the tiny heartbeat listener in `shared/heartbeat.py`)
and starts/stops the `jarvis-fallback` systemd unit accordingly:

  - Hub reachable    -> stop jarvis-fallback (so the hub can hold the
                        satellite connection uncontested)
  - Hub unreachable  -> start jarvis-fallback (so Jarvis keeps working;
                        the fallback service dials the local satellite over
                        loopback)

When the hub comes back, stopping the fallback drops its connection to the
satellite, which frees it up for the hub's own reconnect loop (it retries
every few seconds) to take over again.
"""
from __future__ import annotations

import asyncio
import logging
import os
import subprocess

_LOGGER = logging.getLogger(__name__)

HUB_HOST = os.environ.get("HUB_HOST", "jarvis-hub.local")
HUB_HEARTBEAT_PORT = int(os.environ.get("HUB_HEARTBEAT_PORT", "10750"))
CHECK_INTERVAL_SECONDS = float(os.environ.get("CHECK_INTERVAL_SECONDS", "10"))
CONNECT_TIMEOUT_SECONDS = 3.0
FALLBACK_SERVICE = "jarvis-fallback.service"


async def _hub_is_reachable() -> bool:
    try:
        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(HUB_HOST, HUB_HEARTBEAT_PORT),
            timeout=CONNECT_TIMEOUT_SECONDS,
        )
    except (OSError, asyncio.TimeoutError):
        return False

    writer.close()
    try:
        await writer.wait_closed()
    except Exception:
        pass
    return True


def _systemctl(action: str, service: str) -> None:
    try:
        subprocess.run(["systemctl", action, service], check=True, capture_output=True)
    except FileNotFoundError:
        _LOGGER.warning("systemctl not found (not running on the Pi?) - skipping %s %s", action, service)
    except subprocess.CalledProcessError as exc:
        _LOGGER.warning("systemctl %s %s failed: %s", action, service, exc.stderr.decode(errors="ignore"))


def _is_active(service: str) -> bool:
    result = subprocess.run(
        ["systemctl", "is-active", "--quiet", service],
        capture_output=True,
    )
    return result.returncode == 0


async def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    _LOGGER.info(
        "Watching hub heartbeat at tcp://%s:%s every %ss",
        HUB_HOST, HUB_HEARTBEAT_PORT, CHECK_INTERVAL_SECONDS,
    )

    while True:
        reachable = await _hub_is_reachable()
        fallback_running = _is_active(FALLBACK_SERVICE)

        if reachable and fallback_running:
            _LOGGER.info("Hub is back - stopping %s", FALLBACK_SERVICE)
            _systemctl("stop", FALLBACK_SERVICE)
        elif (not reachable) and (not fallback_running):
            _LOGGER.warning("Hub unreachable - starting %s", FALLBACK_SERVICE)
            _systemctl("start", FALLBACK_SERVICE)

        await asyncio.sleep(CHECK_INTERVAL_SECONDS)


if __name__ == "__main__":
    asyncio.run(main())
