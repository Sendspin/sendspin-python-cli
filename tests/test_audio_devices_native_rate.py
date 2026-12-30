"""Tests for native sample rate preference in detect_supported_audio_formats."""

from __future__ import annotations

from unittest.mock import patch

import sounddevice

from sendspin.audio_devices import AudioDevice, detect_supported_audio_formats


def _device(sample_rate: float) -> AudioDevice:
    """A stereo output device PortAudio accepts at every rate."""
    return AudioDevice(
        index=0, name="Fake", output_channels=2, sample_rate=sample_rate, is_default=True
    )


def _accept_stereo_int24(*, device: int | str, samplerate: int, channels: int, dtype: str) -> None:
    if (channels, dtype) != (2, "int24"):
        raise ValueError("unsupported format")


def test_detect_supported_audio_formats_prefers_the_native_sample_rate() -> None:
    """A 44100 Hz device must offer 44100 Hz first, not the hardcoded 48000 Hz."""

    with patch.object(sounddevice, "check_output_settings", side_effect=_accept_stereo_int24):
        formats = detect_supported_audio_formats(_device(44100.0))

    rates = [fmt.sample_rate for fmt in formats]
    assert rates[0] == 44100, "native 44100 Hz must be offered before 48000 Hz"
    assert rates.index(44100) < rates.index(48000)


def test_detect_supported_audio_formats_keeps_48000_first_for_a_48000_device() -> None:
    """A 48000 Hz device keeps the existing order."""

    with patch.object(sounddevice, "check_output_settings", side_effect=_accept_stereo_int24):
        formats = detect_supported_audio_formats(_device(48000.0))

    assert [fmt.sample_rate for fmt in formats][0] == 48000
