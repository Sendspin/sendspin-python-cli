from __future__ import annotations

import pytest
import readchar

from sendspin.tui.keyboard import read_key


def test_read_key_completes_shift_arrow(monkeypatch: pytest.MonkeyPatch) -> None:
    """readchar 4 returns Shift+Left cut short after its ";"."""
    rest = iter("2D")
    monkeypatch.setattr(readchar, "readkey", lambda: "\x1b[1;")
    monkeypatch.setattr(readchar, "readchar", lambda: next(rest))

    assert read_key() == "\x1b[1;2D"
