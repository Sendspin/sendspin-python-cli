"""Tests for the visualizer types the TUI records from the server."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from aiosendspin.models.artwork import StreamStartArtwork, StreamStartArtworkChannel
from aiosendspin.models.core import StreamStartMessage, StreamStartPayload
from aiosendspin.models.player import StreamStartPlayer
from aiosendspin.models.types import ArtworkSource, AudioCodec, PictureFormat

from sendspin.tui.app import AppState, SendspinApp
from sendspin.tui.ui import SendspinUI


@pytest.mark.parametrize(
    "payload",
    [
        StreamStartPayload(
            artwork=StreamStartArtwork(
                channels=[
                    StreamStartArtworkChannel(
                        source=ArtworkSource.ALBUM, format=PictureFormat.JPEG, width=256, height=256
                    )
                ]
            )
        ),
        StreamStartPayload(
            player=StreamStartPlayer(
                codec=AudioCodec.PCM, sample_rate=48000, channels=2, bit_depth=16
            )
        ),
    ],
    ids=["artwork", "player"],
)
def test_stream_start_without_visualizer_keeps_types(payload: StreamStartPayload) -> None:
    ui = SendspinUI(0.0, visualizer_enabled=True)
    ui.set_visualizer_types(frozenset({"beat", "peak"}))

    SendspinApp._handle_stream_start(
        SimpleNamespace(_ui=ui),  # type: ignore[arg-type]
        StreamStartMessage(payload=payload),
    )

    assert ui.state.visualizer_types == {"beat", "peak"}


def test_disconnect_clears_types() -> None:
    ui = SendspinUI(0.0, visualizer_enabled=True)
    ui.set_visualizer_types(frozenset({"beat", "peak"}))

    async def handle_disconnect() -> None:
        pass

    app = SimpleNamespace(
        _ui=ui,
        _audio_handler=SimpleNamespace(handle_disconnect=handle_disconnect),
        _visualizer_handler=None,
        _clear_visualizer_timelines=lambda: None,
        _state=AppState(),
    )
    asyncio.run(SendspinApp._handle_disconnect(app, "Connection lost"))  # type: ignore[arg-type]

    assert ui.state.visualizer_types == frozenset()
