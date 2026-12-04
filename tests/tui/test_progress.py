"""Tests for the TUI track progress bar."""

from __future__ import annotations

import io
from collections.abc import Callable

from aiosendspin.models.types import PlaybackStateType
from rich.console import Console

from sendspin.tui.ui import SendspinUI


def _ui(progress_ms: int, duration_ms: int, position_ms: Callable[[], int | None]) -> SendspinUI:
    ui = SendspinUI(0.0, visualizer_enabled=False)
    ui._console = Console(file=io.StringIO(), width=80, height=30)
    ui.set_playback_state(PlaybackStateType.PLAYING)
    ui.set_progress(progress_ms, duration_ms)
    ui.set_track_position_source(position_ms)
    return ui


def _render_progress(ui: SendspinUI) -> str:
    return "".join(seg.text for seg in ui._console.render(ui._build_progress_bar()))


def test_progress_bar_shows_position_from_source() -> None:
    """The bar draws the source's position, not the last received progress."""
    ui = _ui(progress_ms=60_000, duration_ms=180_000, position_ms=lambda: 90_000)
    assert "01:30 / 03:00" in _render_progress(ui)


def test_unknown_duration_keeps_counting() -> None:
    ui = _ui(progress_ms=0, duration_ms=0, position_ms=lambda: 83_000)
    text = _render_progress(ui)
    assert "01:23 / --:--" in text
    assert "[" not in text
    assert ui._needs_playback_refresh()


def test_position_holds_when_source_has_none() -> None:
    """After a disconnect the bar stays at the last position instead of jumping back."""
    position: list[int | None] = [120_000]
    ui = _ui(progress_ms=0, duration_ms=180_000, position_ms=lambda: position[0])
    _render_progress(ui)
    position[0] = None
    assert "02:00 / 03:00" in _render_progress(ui)


def test_paused_panel_follows_drawn_position() -> None:
    position = [10_000]
    ui = _ui(progress_ms=0, duration_ms=180_000, position_ms=lambda: position[0])
    ui.set_playback_state(PlaybackStateType.STOPPED)

    def render_layout() -> str:
        return "".join(seg.text for seg in ui._console.render(ui._build_layout()))

    render_layout()
    render_layout()
    position[0] = 20_000
    assert "00:20 / 03:00" in render_layout()
