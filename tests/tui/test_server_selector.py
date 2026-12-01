"""Tests for the TUI server selector."""

from __future__ import annotations

import io

from rich.console import Console

from sendspin.discovery import DiscoveredServer
from sendspin.tui.ui import SendspinUI


def test_server_selector_shows_renamed_server_at_same_url() -> None:
    ui = SendspinUI(0.0, visualizer_enabled=False)
    ui._console = Console(file=io.StringIO(), width=80, height=30)
    url = "ws://192.168.1.10:8927/sendspin"

    def render(name: str) -> str:
        ui.show_server_selector([DiscoveredServer.from_url(name, url)])
        return "".join(seg.text for seg in ui._console.render(ui._build_layout()))

    render("Last connected")
    assert "Living Room" in render("Living Room")
