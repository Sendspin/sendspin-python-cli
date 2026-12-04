from __future__ import annotations

import asyncio
from typing import Any

import pytest
import readchar
from aiosendspin.models.types import MediaCommand

from sendspin.tui.app import AppState
from sendspin.tui.keyboard import CommandHandler, read_key


class _FakeClient:
    def __init__(self) -> None:
        self.calls: list[tuple[MediaCommand, dict[str, Any]]] = []

    async def send_group_command(self, command: MediaCommand, **kwargs: Any) -> None:
        self.calls.append((command, kwargs))


def test_read_key_completes_mouse_report(monkeypatch: pytest.MonkeyPatch) -> None:
    """readchar 4 stops at the "<" of a mouse report."""
    rest = iter("0;23;12M")
    monkeypatch.setattr(readchar, "readkey", lambda: "\x1b[<")
    monkeypatch.setattr(readchar, "readchar", lambda: next(rest))

    assert read_key() == "\x1b[<0;23;12M"


def test_seek_clamps_to_seek_max_ms() -> None:
    """A click on the bar end may land past seek_max_ms, which aiosendspin rejects."""
    client = _FakeClient()
    handler = CommandHandler(
        get_client=lambda: client,  # type: ignore[arg-type,return-value]
        state=AppState(supported_commands={MediaCommand.SEEK}, seek_max_ms=179_500),
        audio_handler=None,  # type: ignore[arg-type]
        ui=None,  # type: ignore[arg-type]
        settings=None,  # type: ignore[arg-type]
    )

    asyncio.run(handler.seek_absolute(180_000))

    assert client.calls == [(MediaCommand.SEEK, {"position_ms": 179_500})]
