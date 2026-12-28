"""Tests for the Core Audio channel layout reader in coreaudio.py."""

from __future__ import annotations

import struct
import sys

import pytest
import sounddevice

from sendspin.coreaudio import output_channel_labels, parse_channel_labels

# The layouts macOS reports for an 8-channel HDMI output and for built-in stereo speakers.
_HDMI_LAYOUT = bytes.fromhex(
    "000000000000000008000000"
    "0100000000000000000000000000000000000000"
    "0200000000000000000000000000000000000000"
    "0400000000000000000000000000000000000000"
    "0300000000000000000000000000000000000000"
    "0500000000000000000000000000000000000000"
    "0600000000000000000000000000000000000000"
    "2100000000000000000000000000000000000000"
    "2200000000000000000000000000000000000000"
)
_BUILT_IN_LAYOUT = bytes.fromhex(
    "000000000000000002000000"
    "ffffffff00000000000000000000000000000000"
    "ffffffff00000000000000000000000000000000"
)
_STEREO_TAG = (101 << 16) | 2


@pytest.mark.parametrize(
    ("layout", "labels"),
    [
        pytest.param(_HDMI_LAYOUT, (1, 2, 4, 3, 5, 6, 33, 34), id="hdmi"),
        pytest.param(_BUILT_IN_LAYOUT, (0xFFFFFFFF, 0xFFFFFFFF), id="built-in"),
        pytest.param(_HDMI_LAYOUT[:-1], None, id="truncated-description"),
        pytest.param(_HDMI_LAYOUT[:8], None, id="truncated-header"),
        pytest.param(struct.pack("=I", _STEREO_TAG) + _HDMI_LAYOUT[4:], None, id="other-tag"),
    ],
)
def test_parse_channel_labels(layout: bytes, labels: tuple[int, ...] | None) -> None:
    assert parse_channel_labels(layout) == labels


def test_unknown_device_has_no_labels() -> None:
    assert output_channel_labels("No such device") is None


@pytest.mark.skipif(sys.platform != "darwin", reason="needs Core Audio")
def test_default_output_device_can_be_read() -> None:
    try:
        name = sounddevice.query_devices(kind="output")["name"]
    except sounddevice.PortAudioError:
        pytest.skip("no output device")

    labels = output_channel_labels(name)

    assert labels is None or all(isinstance(label, int) for label in labels)
