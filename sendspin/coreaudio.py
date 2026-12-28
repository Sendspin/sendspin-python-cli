"""Channel layout of macOS audio output devices, read from Core Audio."""

from __future__ import annotations

import ctypes
import struct

_CORE_AUDIO = "/System/Library/Frameworks/CoreAudio.framework/CoreAudio"
_CORE_FOUNDATION = "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation"

_SYSTEM_OBJECT = 1  # kAudioObjectSystemObject
_UTF8 = 0x08000100  # kCFStringEncodingUTF8

# An AudioChannelLayout is a tag, a bitmap and a count, then per channel a label, flags and
# three coordinates.
_LAYOUT_HEADER = struct.Struct("=III")
_CHANNEL_DESCRIPTION = struct.Struct("=II3f")
_USE_CHANNEL_DESCRIPTIONS = 0  # kAudioChannelLayoutTag_UseChannelDescriptions


def output_channel_labels(device_name: str) -> tuple[int, ...] | None:
    """Return the Core Audio label of each output channel of a device.

    Args:
        device_name: Name of the output device, as PortAudio reports it.

    Returns:
        The AudioChannelLabel of each output channel in device order, or None when the
        device or its channel layout can't be read.
    """
    try:
        core_audio = ctypes.CDLL(_CORE_AUDIO)
        core_foundation = ctypes.CDLL(_CORE_FOUNDATION)
    except OSError:
        return None

    devices = _read_property(core_audio, _SYSTEM_OBJECT, b"dev#", b"glob") or b""
    for (device,) in struct.iter_unpack("=I", devices):
        # Only a device with output streams has output channels.
        if not _read_property(core_audio, device, b"stm#", b"outp"):
            continue
        if _read_name(core_audio, core_foundation, device) == device_name:
            layout = _read_property(core_audio, device, b"srnd", b"outp")
            return parse_channel_labels(layout) if layout else None
    return None


def parse_channel_labels(layout: bytes) -> tuple[int, ...] | None:
    """Return the channel labels in the bytes of an AudioChannelLayout.

    Args:
        layout: The raw AudioChannelLayout.

    Returns:
        The AudioChannelLabel of each channel, or None when the layout is incomplete or
        doesn't describe its channels one by one.
    """
    try:
        tag, _bitmap, count = _LAYOUT_HEADER.unpack_from(layout)
        if tag != _USE_CHANNEL_DESCRIPTIONS:
            return None
        return tuple(
            _CHANNEL_DESCRIPTION.unpack_from(
                layout, _LAYOUT_HEADER.size + index * _CHANNEL_DESCRIPTION.size
            )[0]
            for index in range(count)
        )
    except struct.error:
        return None


def _read_property(
    core_audio: ctypes.CDLL, object_id: int, selector: bytes, scope: bytes
) -> bytes | None:
    """Return the raw value of an audio object's property, or None when it can't be read."""
    # An AudioObjectPropertyAddress: selector, scope and element, here the main element.
    address = (ctypes.c_uint32 * 3)(
        int.from_bytes(selector, "big"), int.from_bytes(scope, "big"), 0
    )
    size = ctypes.c_uint32()
    if core_audio.AudioObjectGetPropertyDataSize(object_id, address, 0, None, ctypes.byref(size)):
        return None
    data = ctypes.create_string_buffer(size.value)
    if core_audio.AudioObjectGetPropertyData(object_id, address, 0, None, ctypes.byref(size), data):
        return None
    return data.raw[: size.value]


def _read_name(core_audio: ctypes.CDLL, core_foundation: ctypes.CDLL, device: int) -> str | None:
    """Return the name of an audio device, or None when it can't be read."""
    # The plain C string property cuts off names with non-ASCII characters, so read the CFString.
    value = _read_property(core_audio, device, b"lnam", b"glob")
    if not value:
        return None
    reference = ctypes.c_void_p.from_buffer_copy(value)
    if not reference:
        return None
    name = ctypes.create_string_buffer(1024)
    core_foundation.CFStringGetCString.restype = ctypes.c_bool
    converted = core_foundation.CFStringGetCString(
        reference, name, ctypes.c_long(len(name)), ctypes.c_uint32(_UTF8)
    )
    core_foundation.CFRelease(reference)
    return name.value.decode() if converted else None
