"""Tests for CLI startup."""

from __future__ import annotations

import errno
import json
from pathlib import Path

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


@pytest.mark.parametrize("max_volume", ["60", 150])
async def test_invalid_max_volume_setting_stops_startup(tmp_path: Path, max_volume: object) -> None:
    (tmp_path / "settings-daemon.json").write_text(json.dumps({"max_volume": max_volume}))
    args = cli.parse_args(["daemon", "--settings-dir", str(tmp_path)])

    with pytest.raises(cli.CLIError, match="max_volume"):
        await cli._run_client_mode(args)
