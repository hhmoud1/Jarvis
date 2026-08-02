"""Tiny TCP heartbeat listener, run alongside the hub.

The hub itself has no listening port otherwise (it's a Wyoming *client* that
dials out to satellites - see `shared/server.py`), so `satellite/supervisor.py`
needs something on a known port to probe for "is the Mac hub currently up
and on the network." That's all this is: accept a connection, close it.
"""
from __future__ import annotations

import asyncio
import logging

_LOGGER = logging.getLogger(__name__)


async def _handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    del reader
    writer.close()


async def run_heartbeat_server(host: str, port: int) -> None:
    server = await asyncio.start_server(_handle, host=host, port=port)
    _LOGGER.info("Heartbeat listener on tcp://%s:%s", host, port)
    async with server:
        await server.serve_forever()
