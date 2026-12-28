"""Tests for ALSA device resolution in audio_devices.py."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from unittest.mock import patch

import pytest
import sounddevice
from aiosendspin.models.player import SupportedAudioFormat
from aiosendspin.models.types import AudioCodec

import sendspin.audio_devices as _mod
from sendspin.cli import _resolve_preferred_format
from sendspin.audio_devices import (
    AudioDevice,
    _check_format,
    _try_alsa_device,
    detect_supported_audio_formats,
    list_openable_alsa_devices,
    output_channel_order,
    parse_audio_format,
    resolve_audio_device,
    validate_audio_format,
    warn_if_no_required_format,
)


@contextmanager
def _host_api(name: str) -> Iterator[None]:
    """Make every device belong to this PortAudio host API."""
    with (
        patch.object(sounddevice, "query_devices", return_value={"hostapi": 3}),
        patch.object(sounddevice, "query_hostapis", return_value={"name": name}),
    ):
        yield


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
    ("max_channels", "offered"),
    [(1, [1]), (2, [2, 1]), (6, [2, 1, 6]), (8, [2, 1, 6, 8])],
)
def test_detect_supported_audio_formats_offers_the_channels_the_device_takes(
    max_channels: int, offered: list[int]
) -> None:
    """5.1 and 7.1 come after every stereo and mono format, and only when the device takes them."""

    def check_output_settings(
        *, device: int | str, samplerate: int, channels: int, dtype: str
    ) -> None:
        assert channels <= max_channels
        if (samplerate, dtype) != (48000, "int24"):
            raise ValueError("unsupported format")

    device = AudioDevice(
        index=0, name="Fake", output_channels=max_channels, sample_rate=48000.0, is_default=True
    )
    with (
        _host_api("ALSA"),
        patch.object(sounddevice, "check_output_settings", side_effect=check_output_settings),
    ):
        formats = detect_supported_audio_formats(device)

    low = [channels for channels in offered if channels <= 2]
    high = [channels for channels in offered if channels > 2]
    assert [(fmt.codec, fmt.channels) for fmt in formats] == [
        (codec, channels)
        for group in (low, high)
        for codec in (AudioCodec.FLAC, AudioCodec.PCM)
        for channels in group
    ]


@pytest.mark.parametrize(
    ("host_api", "channels", "order"),
    [
        ("ALSA", 2, None),
        ("ALSA", 6, (0, 1, 4, 5, 2, 3)),
        ("ALSA", 8, (0, 1, 4, 5, 2, 3, 6, 7)),
        ("Windows WASAPI", 8, None),
    ],
)
def test_output_channel_order(host_api: str, channels: int, order: tuple[int, ...] | None) -> None:
    """ALSA devices take 5.1 and 7.1 in another order than the stream has."""
    with _host_api(host_api):
        assert output_channel_order(_alsa_only_device(), channels) == order


_HDMI_LABELS = (1, 2, 4, 3, 5, 6, 33, 34)
_UNKNOWN_LABEL = 0xFFFFFFFF


@pytest.mark.parametrize(
    ("labels", "channels", "order"),
    [
        pytest.param(_HDMI_LABELS, 6, (0, 1, 3, 2, 4, 5), id="hdmi-5.1"),
        pytest.param(_HDMI_LABELS, 8, (0, 1, 3, 2, 6, 7, 4, 5), id="hdmi-7.1"),
        pytest.param(_HDMI_LABELS, 2, None, id="stereo"),
        pytest.param((1, 2, 3, 4, 5, 6), 6, None, id="stream-order-5.1"),
        pytest.param((1, 2, 3, 4, 33, 34, 5, 6), 8, None, id="stream-order-7.1"),
        pytest.param((_UNKNOWN_LABEL,) * 8, 6, None, id="unknown-labels"),
        pytest.param((1, 2, 4, 3, 33, 34, 5, 6), 6, None, id="surrounds-out-of-reach"),
        pytest.param((1, 2, 4, 3, 5, 6), 8, None, id="too-few-channels"),
        pytest.param(None, 6, None, id="no-layout"),
    ],
)
def test_output_channel_order_follows_the_core_audio_labels(
    monkeypatch: pytest.MonkeyPatch,
    labels: tuple[int, ...] | None,
    channels: int,
    order: tuple[int, ...] | None,
) -> None:
    """Each stream channel plays on the device channel with its label, if all have one."""
    device = AudioDevice(
        index=1, name="Receiver", output_channels=8, sample_rate=48000.0, is_default=False
    )
    monkeypatch.setattr(_mod, "output_channel_labels", {"Receiver": labels}.__getitem__)
    with _host_api("Core Audio"):
        assert output_channel_order(device, channels) == order


@pytest.mark.parametrize(
    ("host_api", "name", "offered", "order"),
    [
        ("PulseAudio", "Default Sink", {1, 2}, None),
        ("ALSA", "pulse", {1, 2, 6, 8}, (0, 1, 4, 5, 2, 3)),
    ],
)
def test_pulseaudio_takes_surround_only_through_alsa(
    host_api: str, name: str, offered: set[int], order: tuple[int, ...] | None
) -> None:
    """PortAudio's own PulseAudio devices accept 5.1 and 7.1, but don't play them right."""
    device = AudioDevice(
        index=0, name=name, output_channels=32, sample_rate=48000.0, is_default=True
    )
    with _host_api(host_api), patch.object(sounddevice, "check_output_settings"):
        formats = detect_supported_audio_formats(device)
        accepted = {
            channels
            for channels in (1, 2, 6, 8)
            if validate_audio_format(parse_audio_format(f"flac:48000:24:{channels}"), device)
        }
        channel_order = output_channel_order(device, 6)

    assert {fmt.channels for fmt in formats} == offered
    assert accepted == offered
    assert channel_order == order


@pytest.mark.parametrize("channels", [6, 8])
def test_explicit_surround_format_is_refused_on_a_native_pulseaudio_device(channels: int) -> None:
    device = AudioDevice(
        index=0, name="Sink", output_channels=32, sample_rate=48000.0, is_default=True
    )
    with (
        _host_api("PulseAudio"),
        patch.object(sounddevice, "check_output_settings"),
        pytest.raises(ValueError, match="is not supported by device 'Sink'"),
    ):
        _resolve_preferred_format(f"flac:48000:24:{channels}", device)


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


@pytest.mark.parametrize("channels", [1, 2, 6, 8])
def test_parse_audio_format_accepts_the_documented_channel_counts(channels: int) -> None:
    assert parse_audio_format(f"flac:48000:24:{channels}") == SupportedAudioFormat(
        codec=AudioCodec.FLAC, channels=channels, sample_rate=48000, bit_depth=24
    )


@pytest.mark.parametrize("channels", [-1, 0, 3, 4, 5, 7, 9])
def test_parse_audio_format_rejects_other_channel_counts(channels: int) -> None:
    with pytest.raises(ValueError, match=f"Unsupported channel count '{channels}'"):
        parse_audio_format(f"pcm:48000:16:{channels}")
