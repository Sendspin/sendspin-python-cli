"""Tests for ALSA device resolution in audio_devices.py."""

from __future__ import annotations

import logging
from unittest.mock import patch

import pytest
import sounddevice
from aiosendspin.models.player import SupportedAudioFormat
from aiosendspin.models.types import AudioCodec

import sendspin.audio_devices as _mod
from sendspin.audio_devices import (
    AudioDevice,
    _check_format,
    _try_alsa_device,
    detect_supported_audio_formats,
    list_openable_alsa_devices,
    resolve_audio_device,
    warn_if_no_required_format,
)


def test_try_alsa_device_returns_device_when_portaudio_accepts():
    """Device recognized by PortAudio is returned with queried info."""
    info = {
        "name": "jsm_speaker_left",
        "max_output_channels": 128,
        "default_samplerate": 48000.0,
    }
    with (
        patch.object(sounddevice, "check_output_settings"),
        patch.object(sounddevice, "query_devices", return_value=info),
    ):
        result = _try_alsa_device("jsm_speaker_left")

    assert result is not None
    assert result.alsa_device_name == "jsm_speaker_left"
    assert result.output_channels == 128
    assert result.sample_rate == 48000.0


def test_try_alsa_device_returns_none_on_portaudio_error():
    """PortAudioError from check_output_settings means device can't be opened."""
    with patch.object(
        sounddevice,
        "check_output_settings",
        side_effect=sounddevice.PortAudioError("err", -1, ""),
    ):
        assert _try_alsa_device("nonexistent") is None


def test_resolve_audio_device_refuses_listed_alsa_name_portaudio_cannot_open(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A name from aplay -L that sounddevice can't match fails at startup, not at stream open."""
    monkeypatch.setattr(_mod.sys, "platform", "linux")
    with (
        patch.object(_mod, "query_devices", return_value=[]),
        patch.object(
            sounddevice,
            "check_output_settings",
            side_effect=ValueError("No output device matching 'default:CARD=S4'"),
        ),
        patch.object(
            _mod, "list_alsa_devices", return_value=[("default:CARD=S4", "Sound Blaster")]
        ),
        pytest.raises(ValueError, match="not in PortAudio's device list"),
    ):
        resolve_audio_device("default:CARD=S4")


def test_resolve_audio_device_names_every_match_of_an_ambiguous_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A name matching several PortAudio devices fails with the matches, not "not found"."""
    monkeypatch.setattr(_mod.sys, "platform", "linux")
    ambiguous = ValueError(
        "Multiple output devices found for 'hw:0,3':\n"
        "[1] sof-hda-dsp: HDMI 1 (hw:0,3), ALSA\n"
        "[4] sof-hda-dsp: - (hw:0,31), ALSA"
    )
    with (
        patch.object(_mod, "query_devices", return_value=[]),
        patch.object(sounddevice, "check_output_settings", side_effect=ambiguous),
        patch.object(_mod, "list_alsa_devices", return_value=[]),
        pytest.raises(ValueError, match="matches several devices") as excinfo,
    ):
        resolve_audio_device("hw:0,3")

    assert "[1] sof-hda-dsp: HDMI 1 (hw:0,3), ALSA" in str(excinfo.value)
    assert "[4] sof-hda-dsp: - (hw:0,31), ALSA" in str(excinfo.value)


def test_list_openable_alsa_devices_drops_names_portaudio_cannot_open() -> None:
    """The ALSA section of the device list only offers names --audio-device accepts."""

    def check_output_settings(*, device: str) -> None:
        if device != "pipewire":
            raise ValueError(f"No output device matching {device!r}")

    info = {"name": "pipewire", "max_output_channels": 64, "default_samplerate": 44100.0}
    alsa_list = [("pipewire", "PipeWire Sound Server"), ("default:CARD=S4", "Sound Blaster")]
    with (
        patch.object(sounddevice, "check_output_settings", side_effect=check_output_settings),
        patch.object(sounddevice, "query_devices", return_value=info),
        patch.object(_mod, "list_alsa_devices", return_value=alsa_list),
    ):
        assert list_openable_alsa_devices() == [("pipewire", "PipeWire Sound Server")]


def test_try_alsa_device_uses_safe_defaults_when_query_fails():
    """PortAudio accepts the device but can't query info → safe defaults."""
    with (
        patch.object(sounddevice, "check_output_settings"),
        patch.object(
            sounddevice,
            "query_devices",
            side_effect=sounddevice.PortAudioError("err", -1, ""),
        ),
    ):
        result = _try_alsa_device("jsm_speaker_left")

    assert result is not None
    assert result.output_channels == 2
    assert result.sample_rate == 48000.0


def _alsa_only_device() -> AudioDevice:
    """A device opened by its ALSA name."""
    return AudioDevice(
        index=None,
        name="hw:CARD=sndrpihifiberry,DEV=0",
        output_channels=2,
        sample_rate=48000.0,
        is_default=False,
        alsa_device_name="hw:CARD=sndrpihifiberry,DEV=0",
    )


def test_check_format_reports_unsupported_for_unknown_device_name():
    """A ValueError from sounddevice counts as an unsupported format, not a fatal error."""
    with patch.object(
        sounddevice,
        "check_output_settings",
        side_effect=ValueError("No output device matching"),
    ):
        assert _check_format(_alsa_only_device(), 48000, 2, "int16") is False


def test_detect_supported_audio_formats_falls_back_for_alsa_only_device():
    """Startup must not raise for a device PortAudio cannot probe."""
    with patch.object(
        sounddevice,
        "check_output_settings",
        side_effect=ValueError("No output device matching"),
    ):
        formats = detect_supported_audio_formats(_alsa_only_device())

    assert formats, "expected safe-default formats for an unprobeable device"


def test_detect_supported_audio_formats_checks_complete_combinations():
    """Only advertise formats supported at the requested rate, depth, and channels."""

    def check_output_settings(
        *, device: int | str, samplerate: int, channels: int, dtype: str
    ) -> None:
        if (samplerate, channels, dtype) != (96000, 2, "int24"):
            raise ValueError("unsupported format")

    with patch.object(sounddevice, "check_output_settings", side_effect=check_output_settings):
        formats = detect_supported_audio_formats(_alsa_only_device())

    assert [(fmt.codec, fmt.sample_rate, fmt.bit_depth, fmt.channels) for fmt in formats] == [
        (_mod.AudioCodec.FLAC, 96000, 24, 2),
        (_mod.AudioCodec.PCM, 96000, 24, 2),
    ]


@pytest.mark.parametrize(
    ("fmt", "warns"),
    [
        (
            SupportedAudioFormat(codec=AudioCodec.PCM, channels=2, sample_rate=48000, bit_depth=24),
            True,
        ),
        (
            SupportedAudioFormat(
                codec=AudioCodec.FLAC, channels=2, sample_rate=48000, bit_depth=24
            ),
            False,
        ),
    ],
)
def test_warn_if_no_required_format(
    caplog: pytest.LogCaptureFixture, fmt: SupportedAudioFormat, warns: bool
) -> None:
    """Only a list without any format every server must support logs a warning."""
    with caplog.at_level(logging.WARNING, logger="sendspin.audio_devices"):
        warn_if_no_required_format([fmt])

    assert bool(caplog.records) == warns
