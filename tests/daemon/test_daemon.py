from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest
from aiosendspin.models.player import SupportedAudioFormat
from aiosendspin.models.types import (
    ArtworkSource,
    AudioCodec,
    PictureFormat,
    PlayerCommand,
    Roles,
)
from aiosendspin.noise import Identity, InMemoryClientPairingStore

from sendspin.daemon.daemon import DaemonArgs, SendspinDaemon
from sendspin.settings import ClientSettings


class _FakeAudioHandler:
    def __init__(self, *, volume: int, muted: bool) -> None:
        self.volume = volume
        self.muted = muted
        self.calls: list[tuple[int, bool]] = []
        self.disconnects = 0

    def set_volume(self, volume: int, *, muted: bool) -> None:
        self.calls.append((volume, muted))
        self.volume = volume
        self.muted = muted

    async def handle_disconnect(self) -> None:
        self.disconnects += 1


def _make_daemon(tmp_path: Path, *, settings_volume: int, settings_muted: bool) -> SendspinDaemon:
    settings = ClientSettings(
        _settings_file=tmp_path / "settings.json",
        player_volume=settings_volume,
        player_muted=settings_muted,
    )
    args = DaemonArgs(
        audio_device=SimpleNamespace(index=0, name="Fake Device"),
        identity=Identity.generate(),
        pairing_store=InMemoryClientPairingStore(),
        client_name="Test Client",
        settings=settings,
        use_mpris=False,
    )
    return SendspinDaemon(args)


def test_volume_command_uses_audio_handler_muted_state_for_external_volume(tmp_path: Path) -> None:
    daemon = _make_daemon(tmp_path, settings_volume=25, settings_muted=True)
    daemon._audio_handler = _FakeAudioHandler(volume=41, muted=False)

    payload = SimpleNamespace(
        player=SimpleNamespace(command=PlayerCommand.VOLUME, volume=67, mute=None)
    )

    daemon._handle_server_command(payload)

    assert daemon._audio_handler.calls == [(67, False)]


def test_mute_command_uses_audio_handler_volume_state_for_external_volume(tmp_path: Path) -> None:
    daemon = _make_daemon(tmp_path, settings_volume=12, settings_muted=False)
    daemon._audio_handler = _FakeAudioHandler(volume=53, muted=False)

    payload = SimpleNamespace(
        player=SimpleNamespace(command=PlayerCommand.MUTE, volume=None, mute=True)
    )

    daemon._handle_server_command(payload)

    assert daemon._audio_handler.calls == [(53, True)]


def test_set_output_delay_updates_applied_tracker(tmp_path: Path) -> None:
    daemon = _make_daemon(tmp_path, settings_volume=25, settings_muted=False)
    daemon._audio_handler = _FakeAudioHandler(volume=25, muted=False)
    daemon._output_delay_ms = 500.0
    # aiosendspin auto-applies before the callback fires, so the client already
    # reports the new value.
    daemon._client = SimpleNamespace(output_delay_ms=200.0)  # type: ignore[assignment]

    payload = SimpleNamespace(
        player=SimpleNamespace(
            command=PlayerCommand.SET_OUTPUT_DELAY,
            volume=None,
            mute=None,
            output_delay_ms=200,
        )
    )

    # `settings.update` schedules a debounced save via asyncio; wrap in a loop.
    async def run() -> None:
        daemon._handle_server_command(payload)

    asyncio.run(run())

    assert daemon._output_delay_ms == 200.0
    assert daemon._settings.output_delay_ms == 200.0


@pytest.mark.parametrize(
    ("stored", "expected"),
    [(None, "legacy-server"), ("current-server", "current-server")],
)
def test_last_playback_server_is_seeded_from_settings(
    tmp_path: Path, stored: str | None, expected: str
) -> None:
    """The settings value moves into the pairing store, without overwriting a newer one."""
    daemon = _make_daemon(tmp_path, settings_volume=25, settings_muted=False)
    daemon._settings.last_played_server_id = "legacy-server"
    store = daemon._args.pairing_store

    async def run() -> str | None:
        if stored is not None:
            await store.set_last_playback_server_id(stored)
        await daemon._seed_last_playback_server()
        return await store.get_last_playback_server_id()

    assert asyncio.run(run()) == expected


_FLAC_96K = SupportedAudioFormat(codec=AudioCodec.FLAC, channels=2, sample_rate=96000, bit_depth=24)
_PCM_48K = SupportedAudioFormat(codec=AudioCodec.PCM, channels=2, sample_rate=48000, bit_depth=16)
_PCM_44K = SupportedAudioFormat(codec=AudioCodec.PCM, channels=2, sample_rate=44100, bit_depth=16)


@pytest.mark.parametrize(
    ("force", "expected"),
    [(True, [_PCM_48K]), (False, [_PCM_48K, _FLAC_96K, _PCM_44K])],
)
def test_create_client_advertises_preferred_format(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    force: bool,
    expected: list[SupportedAudioFormat],
) -> None:
    daemon = _make_daemon(tmp_path, settings_volume=25, settings_muted=False)
    daemon._args.preferred_format = _PCM_48K
    daemon._args.force_preferred_format = force
    daemon._audio_handler = _FakeAudioHandler(volume=25, muted=False)
    monkeypatch.setattr(
        "sendspin.daemon.daemon.detect_supported_audio_formats",
        lambda _device: [_FLAC_96K, _PCM_48K, _PCM_44K],
    )
    created: dict[str, object] = {}
    monkeypatch.setattr(
        "sendspin.daemon.daemon.SendspinClient", lambda **kwargs: created.update(kwargs)
    )

    daemon._create_client()

    assert created["player_support"].supported_formats == expected


@pytest.mark.parametrize("use_mpris", [True, False])
def test_create_client_requests_album_art_for_mpris(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, use_mpris: bool
) -> None:
    daemon = _make_daemon(tmp_path, settings_volume=25, settings_muted=False)
    daemon._args.use_mpris = use_mpris
    daemon._audio_handler = _FakeAudioHandler(volume=25, muted=False)
    monkeypatch.setattr("sendspin.daemon.daemon.MPRIS_AVAILABLE", True)
    monkeypatch.setattr(
        "sendspin.daemon.daemon.detect_supported_audio_formats", lambda _device: [_PCM_48K]
    )
    created: dict[str, object] = {}
    monkeypatch.setattr(
        "sendspin.daemon.daemon.SendspinClient", lambda **kwargs: created.update(kwargs)
    )

    daemon._create_client()

    assert (Roles.ARTWORK in created["roles"]) is use_mpris
    if use_mpris:
        channel = created["artwork_state"].channels[0]
        assert channel.source is ArtworkSource.ALBUM
        assert channel.format is PictureFormat.JPEG
    else:
        assert created["artwork_state"] is None
