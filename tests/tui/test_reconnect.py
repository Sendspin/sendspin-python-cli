from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Coroutine
from pathlib import Path
from types import SimpleNamespace

import pytest
from aiosendspin.models.types import MediaCommand
from aiosendspin.noise import Identity, InMemoryClientPairingStore
from aiosendspin.noise.driver import HandshakeAbortedError

from sendspin.discovery import DiscoveredServer
from sendspin.settings import ClientSettings
from sendspin.tui.app import AppArgs, SendspinApp


class _ScriptedClient:
    """Client whose connections each last the next uptime, then stops the loop."""

    def __init__(self, uptimes: list[float], clock: list[float]) -> None:
        self._uptimes = uptimes
        self._clock = clock
        self.urls: list[str] = []

    async def connect(self, url: str) -> None:
        if not self._uptimes:
            raise asyncio.CancelledError
        self.urls.append(url)

    def add_disconnect_listener(self, callback: Callable[[], None]) -> Callable[[], None]:
        self._clock[0] += self._uptimes.pop(0)
        asyncio.get_running_loop().call_soon(callback)
        return lambda: None


class _FailingClient:
    """Client whose connection attempts raise the next error, then stops the loop."""

    def __init__(self, errors: list[Exception]) -> None:
        self._errors = errors
        self.urls: list[str] = []

    async def connect(self, url: str) -> None:
        self.urls.append(url)
        if not self._errors:
            raise asyncio.CancelledError
        raise self._errors.pop(0)


class _FakeDiscovery:
    """mDNS that announces the given server during each wait, or lets the wait time out."""

    def __init__(self) -> None:
        self.announces: DiscoveredServer | None = None
        self._servers: list[DiscoveredServer] = []

    def get_servers(self) -> list[DiscoveredServer]:
        return list(self._servers)

    async def wait_for_server(self) -> DiscoveredServer:
        if self.announces is None:
            raise TimeoutError
        self._servers.append(self.announces)
        return self.announces


class _SlowCleanupAudioHandler:
    def __init__(self, clock: list[float]) -> None:
        self._clock = clock

    async def handle_disconnect(self) -> None:
        self._clock[0] += 15.0


class _FakeUI:
    def __init__(self) -> None:
        self.on_disconnected: Callable[[str], None] = lambda _message: None
        self.on_event: Callable[[str], None] = lambda _message: None

    def add_event(self, message: str) -> None:
        self.on_event(message)

    def set_disconnected(self, message: str) -> None:
        self.on_disconnected(message)

    def __getattr__(self, _name: str) -> Callable[..., None]:
        return lambda *_args, **_kwargs: None


def _make_app(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, uptimes: list[float]
) -> tuple[SendspinApp, _ScriptedClient, _FakeUI]:
    args = AppArgs(
        audio_device=SimpleNamespace(index=0, name="Fake Device"),
        identity=Identity.generate(),
        pairing_store=InMemoryClientPairingStore(),
        client_name="Test Client",
        settings=ClientSettings(_settings_file=tmp_path / "settings.json"),
        url="ws://server-a/sendspin",
        use_mpris=False,
    )
    app = SendspinApp(args)
    discovery = _FakeDiscovery()
    app._discovery = discovery
    app._connection_manager._discovery = discovery
    clock = [0.0]
    client = _ScriptedClient(uptimes, clock)
    app._client = client
    app._audio_handler = _SlowCleanupAudioHandler(clock)
    ui = _FakeUI()
    app._ui = ui
    monkeypatch.setattr("sendspin.tui.app.time", SimpleNamespace(monotonic=lambda: clock[0]))
    return app, client, ui


def test_reconnect_backs_off_only_after_short_connections(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, _client, _ui = _make_app(tmp_path, monkeypatch, [0.0, 0.0, 60.0, 0.0])
    waits: list[float] = []

    async def fake_wait_for(awaitable: Coroutine[object, None, object], timeout: float) -> None:
        awaitable.close()
        waits.append(timeout)
        raise TimeoutError

    monkeypatch.setattr(asyncio, "wait_for", fake_wait_for)

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(app._connection_loop())

    assert waits == [1.0, 2.0, 1.0]


def _record_waits(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    waits: list[float] = []

    async def fake_sleep(delay: float) -> None:
        waits.append(delay)

    async def fake_wait_for(awaitable: Awaitable[object], timeout: float) -> object:
        waits.append(timeout)
        return await awaitable

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    monkeypatch.setattr(asyncio, "wait_for", fake_wait_for)
    return waits


def test_handshake_and_runtime_errors_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, _client, _ui = _make_app(tmp_path, monkeypatch, [])
    app._client = _FailingClient([HandshakeAbortedError(), RuntimeError("connection closed")])
    waits = _record_waits(monkeypatch)

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(app._connection_loop())

    assert len(waits) == 2


def test_failed_attempts_double_the_backoff_without_mdns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, _client, _ui = _make_app(tmp_path, monkeypatch, [])
    app._client = _FailingClient([OSError(), OSError(), OSError()])
    waits = _record_waits(monkeypatch)

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(app._connection_loop())

    assert waits == [1.0, 2.0, 4.0]


def test_server_reappearing_on_mdns_ends_the_wait_and_resets_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, _client, _ui = _make_app(tmp_path, monkeypatch, [])
    app._client = _FailingClient([OSError(), OSError()])
    app._connection_manager._error_backoff = 64.0
    app._discovery.announces = DiscoveredServer.from_url("A", "ws://server-a/sendspin")
    waits = _record_waits(monkeypatch)

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(app._connection_loop())

    assert waits == [64.0, 1.0]


def test_server_switch_during_backoff_connects_without_waiting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, client, ui = _make_app(tmp_path, monkeypatch, [0.0, 60.0])
    manager = app._connection_manager
    manager._error_backoff = 300.0
    server_b = DiscoveredServer.from_url("B", "ws://server-b/sendspin")

    def select_server_b(message: str) -> None:
        if message.startswith("Connection closed"):
            asyncio.get_running_loop().call_soon(manager.set_pending_server, server_b)

    ui.on_disconnected = select_server_b

    async def run() -> None:
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(app._connection_loop(), 5.0)

    asyncio.run(run())

    assert client.urls == ["ws://server-a/sendspin", "ws://server-b/sendspin"]


def test_server_switch_during_error_backoff_connects_without_waiting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, _client, ui = _make_app(tmp_path, monkeypatch, [])
    client = _FailingClient([OSError()])
    app._client = client
    manager = app._connection_manager
    manager._error_backoff = 300.0
    server_b = DiscoveredServer.from_url("B", "ws://server-b/sendspin")

    async def silent_mdns() -> DiscoveredServer:
        await asyncio.Event().wait()
        raise AssertionError

    app._discovery.wait_for_server = silent_mdns

    def select_server_b(message: str) -> None:
        if message.startswith("Connection error"):
            asyncio.get_running_loop().call_soon(manager.set_pending_server, server_b)

    ui.on_event = select_server_b

    async def run() -> None:
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(app._connection_loop(), 5.0)

    asyncio.run(run())

    assert client.urls == ["ws://server-a/sendspin", "ws://server-b/sendspin"]
    assert manager.get_error_backoff() == 1.0


def test_disconnect_clears_supported_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, _client, _ui = _make_app(tmp_path, monkeypatch, [])
    app._state.supported_commands = {MediaCommand.PLAY, MediaCommand.SWITCH}

    asyncio.run(app._handle_disconnect("Connection lost"))

    assert app._state.supported_commands == set()
