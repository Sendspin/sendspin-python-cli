"""Tests for CLI startup."""

from __future__ import annotations

import errno
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

from sendspin import cli


async def test_read_only_settings_dir_explains_the_systemd_fix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    identity_path = tmp_path / "identity-daemon.json"

    async def fail_read_only(*_args: object) -> None:
        raise OSError(errno.EROFS, "Read-only file system", str(identity_path))

    monkeypatch.setattr(cli, "get_client_identity", fail_read_only)
    args = cli.parse_args(["daemon", "--settings-dir", str(tmp_path)])

    with pytest.raises(cli.CLIError, match="ProtectHome=read-only") as exc_info:
        await cli._run_client_mode(args)

    assert str(identity_path) in str(exc_info.value)


async def test_unreachable_pulseaudio_explains_the_fix(monkeypatch: pytest.MonkeyPatch) -> None:
    class PortAudioError(Exception):
        pass

    class UnloadableAudioDevices(ModuleType):
        def __getattr__(self, name: str) -> object:
            raise PortAudioError(
                "Error initializing PortAudio: Unanticipated host error [PaErrorCode -9999]: "
                "'PulseAudio_Initialize: Can't connect to server'"
            )

    monkeypatch.setitem(
        sys.modules, "sendspin.audio_devices", UnloadableAudioDevices("sendspin.audio_devices")
    )
    args = cli.parse_args(["daemon"])

    with pytest.raises(cli.CLIError, match="can't connect to a PulseAudio server"):
        await cli._run_client_mode(args)


@pytest.mark.parametrize("max_volume", ["60", 150])
async def test_invalid_max_volume_setting_stops_startup(tmp_path: Path, max_volume: object) -> None:
    (tmp_path / "settings-daemon.json").write_text(json.dumps({"max_volume": max_volume}))
    args = cli.parse_args(["daemon", "--settings-dir", str(tmp_path)])

    with pytest.raises(cli.CLIError, match="max_volume"):
        await cli._run_client_mode(args)


@pytest.mark.parametrize("keep_device_open", ["10", -1, True])
async def test_invalid_keep_device_open_setting_stops_startup(
    tmp_path: Path, keep_device_open: object
) -> None:
    (tmp_path / "settings-daemon.json").write_text(
        json.dumps({"keep_device_open": keep_device_open})
    )
    args = cli.parse_args(["daemon", "--settings-dir", str(tmp_path)])

    with pytest.raises(cli.CLIError, match="keep_device_open"):
        await cli._run_client_mode(args)
