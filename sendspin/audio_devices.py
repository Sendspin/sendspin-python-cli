"""Audio device resolution, format detection, and ALSA device listing."""

from __future__ import annotations

import logging
import subprocess
import sys
from dataclasses import dataclass

import sounddevice
from aiosendspin.models.player import SupportedAudioFormat
from aiosendspin.models.types import AudioCodec

from sendspin.coreaudio import output_channel_labels

logger = logging.getLogger(__name__)

SOUNDDEVICE_DTYPE_MAP: dict[int, str] = {
    16: "int16",
    24: "int24",
    32: "int32",
}

# For each device channel, the channel of a Sendspin stream it plays. Sendspin orders channels
# like FLAC: FL, FR, FC, LFE, then the surrounds. ALSA puts the first surround pair before FC.
_ALSA_CHANNEL_ORDERS: dict[int, tuple[int, ...]] = {
    6: (0, 1, 4, 5, 2, 3),
    8: (0, 1, 4, 5, 2, 3, 6, 7),
}

# The Core Audio label of each channel of a Sendspin stream: left, right, center, LFE, then for
# 5.1 the surround pair, and for 7.1 the rear surround pair and the (side) surround pair.
_CORE_AUDIO_STREAM_LABELS: dict[int, tuple[int, ...]] = {
    6: (1, 2, 3, 4, 5, 6),
    8: (1, 2, 3, 4, 33, 34, 5, 6),
}


@dataclass(slots=True)
class AudioDevice:
    """Represents an audio output device.

    Attributes:
        index: PortAudio device index, or None for string-named devices.
        name: Human-readable device name.
        output_channels: Number of output channels supported.
        sample_rate: Default sample rate in Hz.
        is_default: Whether this is the system default output device.
        alsa_device_name: Raw ALSA device name for direct access (e.g. dmix
            plugin devices). When set, this is used instead of index to open
            the device via sounddevice.
    """

    index: int | None
    name: str
    output_channels: int
    sample_rate: float
    is_default: bool
    alsa_device_name: str | None = None

    def __post_init__(self) -> None:
        if self.index is None and self.alsa_device_name is None:
            raise ValueError("AudioDevice must have an index or alsa_device_name")

    @property
    def device_id(self) -> int | str:
        """Return the identifier to pass to sounddevice APIs."""
        if self.alsa_device_name is not None:
            return self.alsa_device_name
        assert self.index is not None  # guaranteed by __post_init__
        return self.index


def query_devices() -> list[AudioDevice]:
    """Query all available audio output devices.

    Returns:
        List of AudioDevice objects for devices with output channels.
    """
    devices = sounddevice.query_devices()
    default_output = int(sounddevice.default.device[1])

    result: list[AudioDevice] = []
    for i in range(len(devices)):
        dev = devices[i]
        if dev["max_output_channels"] > 0:
            result.append(
                AudioDevice(
                    index=i,
                    name=str(dev["name"]),
                    output_channels=int(dev["max_output_channels"]),
                    sample_rate=float(dev["default_samplerate"]),
                    is_default=(i == default_output),
                )
            )
    return result


@dataclass(slots=True)
class InputDevice:
    """Represents an audio input (capture) device."""

    index: int
    name: str
    input_channels: int
    sample_rate: float
    is_default: bool


def query_input_devices() -> list[InputDevice]:
    """Query all available audio input (capture) devices."""
    devices = sounddevice.query_devices()
    default_input = int(sounddevice.default.device[0])

    result: list[InputDevice] = []
    for i in range(len(devices)):
        dev = devices[i]
        if dev["max_input_channels"] > 0:
            result.append(
                InputDevice(
                    index=i,
                    name=str(dev["name"]),
                    input_channels=int(dev["max_input_channels"]),
                    sample_rate=float(dev["default_samplerate"]),
                    is_default=(i == default_input),
                )
            )
    return result


def _check_format(device: AudioDevice, rate: int, channels: int, dtype: str) -> bool:
    """Check if a specific audio format is supported by the device."""
    try:
        sounddevice.check_output_settings(
            device=device.device_id,
            samplerate=rate,
            channels=channels,
            dtype=dtype,
        )
        # PortAudio's own PulseAudio devices use libpulse's default channel map, which has no
        # 5.1 or 7.1. They accept those channel counts anyway.
        return channels <= 2 or _host_api_name(device) != "PulseAudio"
    except (sounddevice.PortAudioError, ValueError):
        # sounddevice raises ValueError when the name matches no PortAudio device.
        return False


def _host_api_name(device: AudioDevice) -> str:
    """Return the name of the PortAudio host API that opens the device."""
    host_api = sounddevice.query_devices(device.device_id, "output")["hostapi"]
    return str(sounddevice.query_hostapis(host_api)["name"])


def detect_supported_audio_formats(
    device: AudioDevice,
) -> list[SupportedAudioFormat]:
    """Detect supported audio formats by testing each combination.

    Returns formats for both PCM (raw) and FLAC (compressed) codecs. FLAC formats
    are preferred and listed first since they reduce bandwidth. FLAC decoding is
    done client-side before playback. All stereo and mono formats come before the 5.1 and
    7.1 formats, so a server that takes the first format never sends 5.1 or 7.1.

    Args:
        device: Audio device to check formats against.

    Returns:
        List of supported audio formats: stereo and mono, then 5.1 and 7.1, each with
        FLAC formats first (preferred).
    """
    default_rates = [48000, 44100, 96000, 192000]
    # Prefer the device's native rate so a 44100 Hz output is not resampled to 48000 Hz.
    native_rate = round(device.sample_rate)
    sample_rates = (
        [native_rate, *(rate for rate in default_rates if rate != native_rate)]
        if native_rate > 0
        else default_rates
    )
    bit_depths = [24, 16]
    supported: list[SupportedAudioFormat] = []

    for channel_counts in ([2, 1], [6, 8]):
        supported_combinations = [
            (rate, depth, channels)
            for depth in bit_depths
            for rate in sample_rates
            for channels in channel_counts
            if channels <= device.output_channels
            and _check_format(device, rate, channels, SOUNDDEVICE_DTYPE_MAP[depth])
        ]

        # Build formats for both FLAC (preferred) and PCM
        # FLAC is preferred as it reduces bandwidth while maintaining lossless quality
        for codec in (AudioCodec.FLAC, AudioCodec.PCM):
            for rate, depth, channels in supported_combinations:
                supported.append(
                    SupportedAudioFormat(
                        codec=codec, channels=channels, sample_rate=rate, bit_depth=depth
                    )
                )

    if not supported:
        logger.warning("Could not detect supported formats, using safe defaults")
        supported = [
            SupportedAudioFormat(
                codec=AudioCodec.FLAC, channels=2, sample_rate=44100, bit_depth=16
            ),
            SupportedAudioFormat(codec=AudioCodec.PCM, channels=2, sample_rate=44100, bit_depth=16),
        ]

    logger.info("Detected %d supported audio formats (FLAC + PCM)", len(supported))
    return supported


def _is_required_format(fmt: SupportedAudioFormat) -> bool:
    """Return whether the Sendspin spec requires every server to produce this format."""
    if fmt.sample_rate not in (44100, 48000) or fmt.channels not in (1, 2):
        return False
    if fmt.codec == AudioCodec.FLAC:
        return fmt.bit_depth in (16, 24)
    return fmt.codec == AudioCodec.PCM and fmt.bit_depth == 16


def warn_if_no_required_format(formats: list[SupportedAudioFormat]) -> None:
    """Log a warning when no format in the list is one every server must support."""
    if any(_is_required_format(fmt) for fmt in formats):
        return
    logger.warning(
        "None of the advertised audio formats (%s) is one every Sendspin server supports, "
        "so some servers may send no audio. Every server supports flac at 16 or 24 bit "
        "and pcm at 16 bit, at 44100 or 48000 Hz with 1 or 2 channels",
        ", ".join(
            f"{fmt.codec.value}:{fmt.sample_rate}:{fmt.bit_depth}:{fmt.channels}" for fmt in formats
        ),
    )


def parse_audio_format(format_str: str) -> SupportedAudioFormat:
    """Parse an audio format string into a SupportedAudioFormat.

    Format: ``codec:sample_rate:bit_depth:channels``
    Example: ``flac:48000:24:2``

    Args:
        format_str: The format string to parse.

    Returns:
        A SupportedAudioFormat matching the specification.

    Raises:
        ValueError: If the format string is invalid.
    """
    parts = format_str.lower().split(":")
    if len(parts) != 4:
        raise ValueError(
            f"Invalid audio format '{format_str}'. "
            "Expected format: codec:sample_rate:bit_depth:channels (e.g., flac:48000:24:2)"
        )

    codec_str, rate_str, depth_str, channels_str = parts

    if codec_str == "flac":
        codec = AudioCodec.FLAC
    elif codec_str == "pcm":
        codec = AudioCodec.PCM
    else:
        raise ValueError(f"Unknown codec '{codec_str}'. Supported codecs: flac, pcm")

    try:
        sample_rate = int(rate_str)
    except ValueError:
        raise ValueError(f"Invalid sample rate '{rate_str}'. Expected an integer.") from None

    try:
        bit_depth = int(depth_str)
    except ValueError:
        raise ValueError(f"Invalid bit depth '{depth_str}'. Expected an integer.") from None

    try:
        channels = int(channels_str)
    except ValueError:
        raise ValueError(f"Invalid channel count '{channels_str}'. Expected an integer.") from None
    if channels not in (1, 2, 6, 8):
        raise ValueError(
            f"Unsupported channel count '{channels}'. Supported: 1 (mono), 2 (stereo), 6 (5.1), 8 (7.1)"
        )

    return SupportedAudioFormat(
        codec=codec, channels=channels, sample_rate=sample_rate, bit_depth=bit_depth
    )


def validate_audio_format(fmt: SupportedAudioFormat, device: AudioDevice) -> bool:
    """Validate that an audio format's PCM dimensions are supported by the device.

    Checks the complete format against the audio device.

    Args:
        fmt: The audio format to validate.
        device: Audio device to check formats against.

    Returns:
        True if the device supports the format dimensions.
    """
    dtype = SOUNDDEVICE_DTYPE_MAP.get(fmt.bit_depth)
    if dtype is None:
        return False

    return _check_format(device, fmt.sample_rate, fmt.channels, dtype)


def output_channel_order(device: AudioDevice, channels: int) -> tuple[int, ...] | None:
    """Return the order in which a device takes the channels of a stream.

    Args:
        device: Audio device the stream plays on.
        channels: Channel count of the stream.

    Returns:
        For each device channel, the index of the stream channel it plays, or None when
        the device takes the channels in stream order.
    """
    if channels <= 2:
        return None
    host_api = _host_api_name(device)
    if host_api == "ALSA":
        return _ALSA_CHANNEL_ORDERS.get(channels)
    if host_api == "Core Audio":
        return _core_audio_channel_order(device, channels)
    return None


def _core_audio_channel_order(device: AudioDevice, channels: int) -> tuple[int, ...] | None:
    """Return the channel order of a Core Audio device, or None for stream order."""
    stream_labels = _CORE_AUDIO_STREAM_LABELS.get(channels)
    if stream_labels is None:
        return None
    # The stream opens only the first channels of a device that has more.
    device_labels = (output_channel_labels(device.name) or ())[:channels]
    if device_labels == stream_labels or sorted(device_labels) != sorted(stream_labels):
        return None
    return tuple(stream_labels.index(label) for label in device_labels)


def list_alsa_devices() -> list[tuple[str, str]]:
    """List ALSA PCM devices from ``aplay -L``.

    Returns a list of (device_name, description) tuples for output devices.
    Returns an empty list if aplay is not available.
    """
    try:
        result = subprocess.run(
            ["aplay", "-L"],  # noqa: S607
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return []

    if result.returncode != 0:
        return []

    devices: list[tuple[str, str]] = []
    lines = result.stdout.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        # Device names start at column 0, descriptions are indented
        if line and not line[0].isspace():
            name = line.strip()
            description = ""
            if i + 1 < len(lines) and lines[i + 1].startswith("    "):
                description = lines[i + 1].strip()
            devices.append((name, description))
        i += 1

    return devices


def list_openable_alsa_devices() -> list[tuple[str, str]]:
    """List the ``aplay -L`` devices that PortAudio can open by name."""
    openable: list[tuple[str, str]] = []
    for name, description in list_alsa_devices():
        try:
            if _try_alsa_device(name) is not None:
                openable.append((name, description))
        except ValueError:
            continue
    return openable


def resolve_input_device(device_arg: str | None) -> InputDevice:
    """Resolve an input device by index or name prefix."""
    devices = query_input_devices()
    if device_arg is None:
        device = next((device for device in devices if device.is_default), None)
    elif device_arg.isnumeric():
        device = next((device for device in devices if device.index == int(device_arg)), None)
    else:
        device = next((device for device in devices if device.name.startswith(device_arg)), None)

    if device is None:
        raise ValueError(f"Audio input device '{device_arg or 'default'}' not found.")
    return device


def resolve_audio_device(device_arg: str | None) -> AudioDevice:
    """Resolve audio device from a CLI argument.

    Args:
        device_arg: Device specifier (index number, name prefix, raw ALSA device
            name, or None for default).

    Returns:
        The resolved AudioDevice.

    Raises:
        ValueError: If the device cannot be found or the name is ambiguous.
    """
    devices = query_devices()

    # Find device by: default, index, or name prefix
    if device_arg is None:
        device = next((d for d in devices if d.is_default), None)
    elif device_arg.isnumeric():
        device_id = int(device_arg)
        device = next((d for d in devices if d.index == device_id), None)
    else:
        device = next((d for d in devices if d.name.startswith(device_arg)), None)

    if device is None:
        if device_arg is None:
            raise ValueError("Default audio device not found.")

        # On Linux, try opening as a raw ALSA device name (e.g. dmix plugin)
        if sys.platform.startswith("linux"):
            device = _try_alsa_device(device_arg)
            if device is None and device_arg in {name for name, _ in list_alsa_devices()}:
                raise ValueError(
                    f"Audio device '{device_arg}' is in 'aplay -L' but not in PortAudio's "
                    "device list, so it can't be opened. "
                    "Use a numbered device from 'sendspin audio-devices list'."
                )

        if device is None:
            raise ValueError(f"Audio device '{device_arg}' not found.")

    logger.info("Using audio device %s: %s", device.device_id, device.name)
    return device


def _try_alsa_device(name: str) -> AudioDevice | None:
    """Try to open a raw ALSA device by name.

    This allows using ALSA names that PortAudio lists only inside a longer
    device name, such as hw:1,0 for "USB Audio (hw:1,0)".

    Returns:
        An AudioDevice if the ALSA device could be opened, None otherwise.

    Raises:
        ValueError: If the name matches several PortAudio devices.
    """
    try:
        sounddevice.check_output_settings(device=name)
    except sounddevice.PortAudioError:
        return None
    except ValueError as e:
        # sounddevice raises ValueError for names that match no PortAudio device or several.
        if not str(e).startswith("Multiple"):
            return None
        matches = str(e).partition("\n")[2]
        raise ValueError(
            f"Audio device '{name}' matches several devices:\n{matches}\n"
            "Use the number in brackets instead."
        ) from None

    # Try to query device info from PortAudio
    try:
        info = sounddevice.query_devices(name, "output")
        channels = int(info["max_output_channels"])
        sample_rate = float(info["default_samplerate"])
    except (sounddevice.PortAudioError, ValueError):
        # PortAudio can't enumerate this device — use safe defaults.
        # The actual format is negotiated with the server later.
        channels = 2
        sample_rate = 48000.0

    return AudioDevice(
        index=None,
        name=name,
        output_channels=channels,
        sample_rate=sample_rate,
        is_default=False,
        alsa_device_name=name,
    )
