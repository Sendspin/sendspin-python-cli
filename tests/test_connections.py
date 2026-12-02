from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from types import SimpleNamespace

import pytest

from sendspin.connections import ClientConnections


class _FakeDisconnectHandler:
    def __init__(self) -> None:
        self.disconnects = 0

    async def handle_disconnect(self) -> None:
        self.disconnects += 1


class _FakeAdmissionClient:
    """Stands in for SendspinClient's admission: a new server_info object means admitted."""

    def __init__(self, *, current: SimpleNamespace | None, admit: bool) -> None:
        self.server_info = current
        self.activities: list[SimpleNamespace] = []
        self._admit = admit
        self.close = asyncio.Event()

    async def attach_websocket(self, ws: object) -> None:
        if not self._admit:
            return  # rejected under the admission rules, or bring-up failed
        self.server_info = SimpleNamespace(name="New Server")
        self.activities = [SimpleNamespace(value="pairing")]
        await self.close.wait()


def _make(client: _FakeAdmissionClient) -> tuple[ClientConnections, _FakeDisconnectHandler]:
    handler = _FakeDisconnectHandler()
    return ClientConnections(client, handler.handle_disconnect), handler  # type: ignore[arg-type]


async def _connect(connections: ClientConnections, client: _FakeAdmissionClient) -> None:
    """Run one incoming connection until it is admitted (then close it) or turned away."""
    task = asyncio.create_task(connections._handle_server_connection(None))  # type: ignore[arg-type]
    for _ in range(100):
        if (
            task.done()
            or client.server_info is not None
            and client.server_info.name == "New Server"
        ):
            break
        await asyncio.sleep(0.01)
    await asyncio.sleep(0.05)
    client.close.set()
    await task


def test_displacing_connection_drops_old_server_audio() -> None:
    """aiosendspin fires no event on displacement, so the app resets audio itself."""
    client = _FakeAdmissionClient(current=SimpleNamespace(name="Old Server"), admit=True)
    connections, handler = _make(client)

    asyncio.run(_connect(connections, client))

    assert handler.disconnects == 1


def test_first_admitted_connection_keeps_audio() -> None:
    client = _FakeAdmissionClient(current=None, admit=True)
    connections, handler = _make(client)

    asyncio.run(_connect(connections, client))

    assert handler.disconnects == 0


def test_rejected_connection_logs_once_at_info_and_keeps_audio(
    caplog: pytest.LogCaptureFixture,
) -> None:
    client = _FakeAdmissionClient(current=SimpleNamespace(name="Old Server"), admit=False)
    connections, handler = _make(client)

    with caplog.at_level(logging.DEBUG, logger="sendspin.connections"):
        asyncio.run(_connect(connections, client))
        asyncio.run(_connect(connections, client))

    assert handler.disconnects == 0
    levels = [r.levelno for r in caplog.records if "was not admitted" in r.getMessage()]
    assert levels == [logging.INFO, logging.DEBUG]


class _ScriptedClient:
    """Client whose connections each last the next uptime, then stops the loop."""

    def __init__(self, uptimes: list[float], clock: list[float]) -> None:
        self._uptimes = uptimes
        self._clock = clock

    async def connect(self, _url: str) -> None:
        if not self._uptimes:
            raise asyncio.CancelledError

    def add_disconnect_listener(self, callback: Callable[[], None]) -> Callable[[], None]:
        self._clock[0] += self._uptimes.pop(0)
        asyncio.get_running_loop().call_soon(callback)
        return lambda: None


def test_reconnect_backs_off_only_after_short_connections(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = [0.0]
    monkeypatch.setattr("sendspin.connections.time", SimpleNamespace(monotonic=lambda: clock[0]))

    async def slow_cleanup() -> None:
        clock[0] += 15.0

    connections = ClientConnections(
        _ScriptedClient([0.0, 0.0, 60.0, 0.0], clock),  # type: ignore[arg-type]
        slow_cleanup,
    )
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(connections.dial("ws://server/sendspin"))

    assert sleeps == [1.0, 2.0, 1.0]
