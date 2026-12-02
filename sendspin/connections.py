"""Connection handling shared by the headless apps."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable, Coroutine
from typing import TYPE_CHECKING, Any

from aiohttp import ClientError, web
from aiosendspin.client import ClientListener
from aiosendspin.noise.driver import HandshakeAbortedError

from sendspin.utils import STABLE_CONNECTION_S, create_task

if TYPE_CHECKING:
    from aiosendspin.client import SendspinClient

logger = logging.getLogger(__name__)


class ClientConnections:
    """Keep a client connected, by dialing a server or by admitting servers that dial in."""

    def __init__(
        self, client: SendspinClient, on_disconnect: Callable[[], Coroutine[Any, Any, None]]
    ) -> None:
        """Call on_disconnect when the connected server drops or another server takes over."""
        self._client = client
        self._on_disconnect = on_disconnect
        self._admission_timeout_logged = False

    async def dial(self, url: str) -> None:
        """Connect to ``url`` and reconnect with backoff until cancelled."""
        error_backoff = 1.0
        max_backoff = 300.0

        while True:
            try:
                await self._client.connect(url)
                logger.info("Connected to %s", url)
                connected_at = time.monotonic()

                # Wait for disconnect
                disconnect_event: asyncio.Event = asyncio.Event()
                unsubscribe = self._client.add_disconnect_listener(disconnect_event.set)
                await disconnect_event.wait()
                unsubscribe()
                uptime = time.monotonic() - connected_at

                # Connection dropped
                logger.info("Disconnected from server")
                await self._on_disconnect()

                if uptime < STABLE_CONNECTION_S:
                    logger.warning(
                        "Connection closed %.1fs after connecting, retrying in %.0fs. "
                        "Another player with the same client id may be connected.",
                        uptime,
                        error_backoff,
                    )
                    await asyncio.sleep(error_backoff)
                    error_backoff = min(error_backoff * 2, max_backoff)
                else:
                    error_backoff = 1.0

                logger.info("Reconnecting to %s", url)

            except (
                TimeoutError,
                OSError,
                ClientError,
                RuntimeError,
                HandshakeAbortedError,
            ) as e:
                # Retry only the connection-failure set aiosendspin's own
                # client uses (HandshakeAbortedError, OSError, RuntimeError,
                # TimeoutError). RuntimeError covers "server activation
                # rejected" / "connection closed before admission". Anything
                # outside this set is a genuine bug and is left to propagate,
                # so the daemon exits non-zero and the shipped systemd unit
                # (Restart=on-failure) restarts it instead of the process
                # dying silently with exit code 0.
                logger.warning(
                    "Connection error (%s), retrying in %.0fs",
                    type(e).__name__,
                    error_backoff,
                )

                await asyncio.sleep(error_backoff)
                error_backoff = min(error_backoff * 2, max_backoff)

    async def listen(self, *, port: int, client_name: str, host: str) -> None:
        """Advertise the client via mDNS and accept server connections until cancelled."""
        logger.info(
            "Listening for server connections on port %d (mDNS: _sendspin._tcp.local.)",
            port,
        )
        self._client.add_disconnect_listener(self._on_listener_disconnect)
        listener = ClientListener(
            client_id=self._client.identity.peer_id,
            on_connection=self._handle_server_connection,
            port=port,
            client_name=client_name,
            host=host,
        )
        await listener.start()
        try:
            # Keep running until cancelled
            while True:
                await asyncio.sleep(3600)
        finally:
            await self._client.disconnect()
            await listener.stop()

    def _on_listener_disconnect(self) -> None:
        create_task(self._on_disconnect())

    async def _handle_server_connection(self, ws: web.WebSocketResponse) -> None:
        """Hand an incoming server connection to the client and follow its admission.

        ``attach_websocket`` brings the connection up and arbitrates it against the
        current one. It returns early when the connection is rejected or fails bring-up;
        once admitted, it blocks until the connection closes. aiosendspin reports no
        event when an admitted connection displaces another, so a new ``server_info``
        object on the client is what shows this connection got in. The old server's
        audio is dropped then, before the new server can start a stream.
        """
        logger.info("Server connected")
        client = self._client

        previous = client.server_info
        attach_task = create_task(client.attach_websocket(ws))
        while not attach_task.done():
            current = client.server_info
            if current is not None and current is not previous:
                break
            await asyncio.sleep(0.01)
        else:
            self._log_unadmitted_connection(attach_task)
            return

        # Reaching here means the connection was admitted: re-arm the
        # first-time info log so a later wedged spell is visible again.
        self._admission_timeout_logged = False
        assert current is not None
        activities = [a.value for a in client.activities]
        if previous is not None:
            logger.info("Switching to server '%s' (activities=%s)", current.name, activities)
            await self._on_disconnect()
        else:
            logger.info("Admitted server '%s' (activities=%s)", current.name, activities)

        try:
            await attach_task
            logger.info("Server '%s' disconnected", current.name)
        except Exception:
            logger.exception("Error while connection was active")

    def _log_unadmitted_connection(self, attach_task: asyncio.Task[None]) -> None:
        """Report an incoming connection that was rejected or never completed admission."""
        exc = attach_task.exception()
        if exc is not None:
            logger.warning("Handshake with server failed: %s", exc)
            return
        # Rejections and admission timeouts recur on every reconnect while a server
        # keeps redialing, so log the first at info (an unadmitted connection would
        # otherwise be fully silent) and repeats at debug. The flag resets once a
        # connection is admitted.
        log = logger.debug if self._admission_timeout_logged else logger.info
        log(
            "Incoming connection was not admitted (rejected for another server, "
            "handshake timed out or was aborted); waiting for a retry."
        )
        self._admission_timeout_logged = True
