from __future__ import annotations

import io
import re

import pytest
from aiosendspin.models.types import PlaybackStateType
from rich.console import Console

from sendspin.tui.ui import SendspinUI


@pytest.mark.parametrize("width", [70, 120])
def test_click_maps_onto_drawn_bar(width: int) -> None:
    """Clicks hit the bar where it is drawn, in both the narrow and the wide layout."""
    ui = SendspinUI(0.0, visualizer_enabled=False)
    ui._console = Console(file=io.StringIO(), width=width, height=60)
    ui.set_playback_state(PlaybackStateType.PLAYING)
    ui.set_progress(60_000, 180_000)

    lines = [
        "".join(seg.text for seg in line)
        for line in ui._console.render_lines(ui._build_layout(), pad=False)
    ]
    row = next(i for i, line in enumerate(lines) if re.match(r"│ \[[=>-]", line))
    start = lines[row].index("[") + 1
    end = lines[row].index("]") - 1

    assert ui.progress_position_at(start, row) == 0
    width = end - start + 1
    assert ui.progress_position_at(end, row) == (width - 1) * 180_000 // width
    assert ui.progress_position_at(start - 1, row) is None
    assert ui.progress_position_at(start, row - 1) is None
    assert ui.progress_position_at(start, row + 1) is None
