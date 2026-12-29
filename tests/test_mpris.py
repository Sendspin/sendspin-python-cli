"""The players with and without the optional MPRIS extra."""

from __future__ import annotations

import logging
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from aiosendspin.client import SendspinClient
from aiosendspin.models.player import SupportedAudioFormat
from aiosendspin.models.types import ArtworkSource, AudioCodec, PictureFormat, Roles
from aiosendspin.noise import Identity, InMemoryClientPairingStore

from sendspin.daemon.daemon import DaemonArgs, SendspinDaemon
from sendspin.settings import ClientSettings
from sendspin.tui.app import AppArgs, SendspinApp


class _FakeMpris:
    def __init__(self, client: SendspinClient) -> None:
        self.client = client
        self.running = False

    def start(self) -> None:
        self.running = True

    def stop(self) -> None:
        self.running = False


def _install_mpris(monkeypatch: pytest.MonkeyPatch, *, available: bool) -> None:
    module = ModuleType("aiosendspin_mpris")
    module.MPRIS_AVAILABLE = available
    module.SendspinMpris = _FakeMpris
    monkeypatch.setitem(sys.modules, "aiosendspin_mpris", module)


def _uninstall_mpris(monkeypatch: pytest.MonkeyPatch) -> None:
    # None makes Python raise ModuleNotFoundError on import.
    monkeypatch.setitem(sys.modules, "aiosendspin_mpris", None)


def _connect_daemon(tmp_path: Path, *, use_mpris: bool = True) -> SendspinDaemon:
    daemon = SendspinDaemon(
        DaemonArgs(
            audio_device=SimpleNamespace(index=0, name="Fake"),
            identity=Identity.generate(),
            pairing_store=InMemoryClientPairingStore(),
            client_name="Player",
            settings=ClientSettings(_settings_file=tmp_path / "settings.json"),
            preferred_format=_FORMAT,
            force_preferred_format=True,
            use_mpris=use_mpris,
        )
    )
    daemon._audio_handler = _AUDIO_HANDLER
    daemon._attach_client(daemon._create_client())
    return daemon


def _connect_tui(tmp_path: Path, *, use_mpris: bool = True) -> SendspinApp:
    app = SendspinApp(
        AppArgs(
            audio_device=SimpleNamespace(index=0, name="Fake"),
            identity=Identity.generate(),
            pairing_store=InMemoryClientPairingStore(),
            client_name="Player",
            settings=ClientSettings(_settings_file=tmp_path / "settings.json"),
            use_mpris=use_mpris,
        )
    )
    app._audio_handler = _AUDIO_HANDLER
    app._supported_formats = [_FORMAT]
    app._supports_artwork = False
    app._client = app._create_client()
    app._attach_client()
    return app


_FORMAT = SupportedAudioFormat(codec=AudioCodec.PCM, channels=2, sample_rate=48000, bit_depth=16)
_AUDIO_HANDLER = SimpleNamespace(
    volume=50, muted=False, attach_client=lambda _: None, detach_client=lambda: None
)
_CONNECT = [_connect_daemon, _connect_tui]


@pytest.fixture(autouse=True)
def _fake_format_detection(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "sendspin.daemon.daemon.detect_supported_audio_formats", lambda _: [_FORMAT]
    )


def test_players_import_without_the_mpris_extra() -> None:
    code = (
        "import sys; sys.modules['aiosendspin_mpris'] = None; "
        "import sendspin.daemon.daemon, sendspin.tui.app"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)

    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("connect", _CONNECT)
async def test_player_runs_without_the_mpris_extra(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture, connect
) -> None:
    _uninstall_mpris(monkeypatch)

    with caplog.at_level(logging.INFO):
        player = connect(tmp_path)

    assert player._mpris is None
    assert not caplog.records


@pytest.mark.parametrize("connect", _CONNECT)
async def test_player_starts_mpris_when_installed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, connect
) -> None:
    _install_mpris(monkeypatch, available=True)

    player = connect(tmp_path)

    assert player._mpris is not None
    assert player._mpris.running
    assert player._mpris.client is player._client


@pytest.mark.parametrize("connect", _CONNECT)
@pytest.mark.parametrize(("available", "use_mpris"), [(True, False), (False, True)])
async def test_player_leaves_mpris_off_when_disabled_or_unsupported(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, connect, available: bool, use_mpris: bool
) -> None:
    _install_mpris(monkeypatch, available=available)

    assert connect(tmp_path, use_mpris=use_mpris)._mpris is None


async def test_daemon_only_takes_extra_roles_for_mpris(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install_mpris(monkeypatch, available=True)
    assert _connect_daemon(tmp_path)._client.roles == [
        Roles.PLAYER,
        Roles.METADATA,
        Roles.CONTROLLER,
        Roles.ARTWORK,
    ]

    _uninstall_mpris(monkeypatch)
    assert _connect_daemon(tmp_path)._client.roles == [Roles.PLAYER]


async def test_daemon_requests_album_art_for_mpris(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    created: dict[str, object] = {}

    def create(**kwargs: object) -> SendspinClient:
        created.update(kwargs)
        return SendspinClient(**kwargs)

    monkeypatch.setattr("sendspin.daemon.daemon.SendspinClient", create)

    _install_mpris(monkeypatch, available=True)
    _connect_daemon(tmp_path)
    (channel,) = created["artwork_state"].channels
    assert channel.source is ArtworkSource.ALBUM
    assert channel.format is PictureFormat.JPEG

    _connect_daemon(tmp_path, use_mpris=False)
    assert created["artwork_state"] is None

    _uninstall_mpris(monkeypatch)
    _connect_daemon(tmp_path)
    assert created["artwork_state"] is None
