"""Tests for the source streamer command handling and framing."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from aiosendspin.models.core import ServerCommandPayload
from aiosendspin.models.source import SourceCommandServerPayload
from aiosendspin.models.types import AudioCodec, SignalState

from sendspin.audio_devices import InputDevice
from sendspin.source_stream import InputStoppedError, SourceStreamConfig, SourceStreamer


class _FakeCapture:
    def __init__(self) -> None:
        self.starts = 0
        self.stops = 0
        self.frames: list[bytes] = []
        self.timestamps: list[int | None] = []
        self.start_gate: asyncio.Event | None = None
        self.ended = False

    async def start(self) -> None:
        self.starts += 1
        if self.start_gate is not None:
            await self.start_gate.wait()

    async def stop(self) -> None:
        self.stops += 1

    async def feed(self, pcm: bytes, capture_timestamp_us: int | None = None) -> None:
        if self.ended:
            raise RuntimeError("Source stream is not active")
        self.frames.append(pcm)
        self.timestamps.append(capture_timestamp_us)


class _FakeConnection:
    def __init__(self) -> None:
        self.signals: list[SignalState] = []
        self.refuse_next = False

    async def send_source_signal(self, signal: SignalState) -> None:
        if self.refuse_next:
            self.refuse_next = False
            raise RuntimeError("Source role is not active")
        self.signals.append(signal)


class _FakeClient:
    """Records the source-related calls a SourceStreamer makes."""

    def __init__(self) -> None:
        self.capture = _FakeCapture()
        self.capture_error: Exception | None = None
        self._admitted_connection = _FakeConnection()

    def create_source_capture(self, _audio_format: object) -> _FakeCapture:
        if self.capture_error is not None:
            raise self.capture_error
        return self.capture

    def now_us(self) -> int:
        # Each frame is fed 27 ms after the previous one, later than its 20 ms length.
        return 5_000_000 + len(self.capture.frames) * 27_000


def _config(*, codec: AudioCodec = AudioCodec.PCM) -> SourceStreamConfig:
    return SourceStreamConfig(
        codec=codec,
        input_kind="sine",
        device=None,
        sample_rate=48000,
        channels=2,
        signal_threshold_db=-50.0,
    )


def _make() -> tuple[SourceStreamer, _FakeClient]:
    client = _FakeClient()
    return SourceStreamer(client, _config()), client  # type: ignore[arg-type]


async def test_begin_stream_announces_format_and_starts() -> None:
    """Beginning a stream sends client_stream/start and marks streaming active."""
    streamer, client = _make()
    await streamer._begin_stream()  # noqa: SLF001
    assert client.capture.starts == 1
    assert streamer._streaming.is_set()  # noqa: SLF001


async def test_end_stream_sends_end_and_stops() -> None:
    """Ending a stream sends client_stream/end and clears streaming."""
    streamer, client = _make()
    await streamer._begin_stream()  # noqa: SLF001
    await streamer._end_stream()  # noqa: SLF001
    assert client.capture.stops == 1
    assert not streamer._streaming.is_set()  # noqa: SLF001


async def test_send_frame_streams_only_when_active() -> None:
    """Frames are streamed only after the stream has begun."""
    streamer, client = _make()
    pcm = b"\x01\x02\x03\x04" * 16

    await streamer._send_frame(pcm)  # noqa: SLF001  (not started yet)
    assert client.capture.frames == []

    await streamer._begin_stream()  # noqa: SLF001
    await streamer._send_frame(pcm)  # noqa: SLF001
    assert client.capture.frames == [pcm]


async def test_frame_after_the_server_ended_the_stream_is_dropped() -> None:
    """A frame fed between a server stop and the stop callback doesn't end capture."""
    streamer, client = _make()
    await streamer._begin_stream()  # noqa: SLF001
    client.capture.ended = True

    await streamer._send_frame(b"\x01\x02\x03\x04" * 16)  # noqa: SLF001

    assert client.capture.frames == []


async def test_sine_frames_are_stamped_back_to_back() -> None:
    """Sine frames carry contiguous capture times even when the loop wakes late."""
    streamer, client = _make()
    await streamer._begin_stream()  # noqa: SLF001
    task = asyncio.create_task(streamer._stream_sine())  # noqa: SLF001
    while len(client.capture.frames) < 5:
        await asyncio.sleep(0)
    task.cancel()

    stamps = client.capture.timestamps[:5]
    assert [b - a for a, b in zip(stamps, stamps[1:])] == [20_000] * 4  # type: ignore[operator]


async def test_line_in_frames_carry_their_capture_time() -> None:
    """Input blocks are stamped with the time they reached the input, not when they are sent."""
    streamer, client = _make()
    stamps = iter([1_000, 51_000])
    client.now_us = lambda: next(stamps)  # type: ignore[method-assign]
    times = iter(
        [
            SimpleNamespace(currentTime=5.0, inputBufferAdcTime=0.0),
            SimpleNamespace(currentTime=5.05, inputBufferAdcTime=5.02),
        ]
    )

    class _FakeStream:
        def __init__(self, *, callback: Callable[..., None], **_kwargs: object) -> None:
            self._callback = callback

        def __enter__(self) -> _FakeStream:
            for _ in range(2):
                self._callback(b"\x01\x00" * 4, 2, next(times), None)
            return self

        def __exit__(self, *_exc: object) -> None:
            return None

    await streamer._begin_stream()  # noqa: SLF001
    with (
        patch("sounddevice.RawInputStream", _FakeStream),
        patch(
            "sendspin.audio_devices.resolve_input_device",
            return_value=InputDevice(0, "Line In", 2, 48000.0, True),
        ),
    ):
        task = asyncio.create_task(streamer._stream_linein())  # noqa: SLF001
        while len(client.capture.frames) < 2:
            await asyncio.sleep(0)
        task.cancel()

    assert client.capture.timestamps == [1_000, 21_000]


async def test_input_that_stops_delivering_audio_ends_capture() -> None:
    """A device that stops calling back, as after unplugging it, ends the capture loop."""
    streamer, _client = _make()

    class _SilentStream:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def __enter__(self) -> _SilentStream:
            return self

        def __exit__(self, *_exc: object) -> None:
            return None

    with (
        patch("sounddevice.RawInputStream", _SilentStream),
        patch(
            "sendspin.audio_devices.resolve_input_device",
            return_value=InputDevice(0, "Line In", 2, 48000.0, True),
        ),
        patch("sendspin.source_stream._INPUT_TIMEOUT_S", 0.01),
        pytest.raises(InputStoppedError, match="Line In"),
    ):
        await streamer._stream_linein()  # noqa: SLF001


async def test_start_the_sdk_rejects_ends_capture() -> None:
    """A capture format the SDK rejects ends the capture loop instead of leaving it silent."""
    streamer, client = _make()
    client.capture_error = ValueError("unsupported format")
    await streamer._begin_stream()  # noqa: SLF001

    with pytest.raises(ValueError, match="unsupported format"):
        await streamer._send_frame(b"\x01\x02\x03\x04")  # noqa: SLF001


def _loud(ms: int) -> bytes:
    return b"\x00\x40" * 96 * ms  # 48 kHz stereo, well above -50 dBFS


def _silence(ms: int) -> bytes:
    return b"\x00\x00" * 96 * ms


async def test_signal_starts_after_half_a_second_and_ends_after_five() -> None:
    """Short sounds and short pauses don't change the reported signal."""
    streamer, client = _make()
    absent, present = SignalState.ABSENT, SignalState.PRESENT

    for pcm, expected in (
        (_silence(20), [absent]),
        (_loud(400), [absent]),
        (_loud(100), [absent, present]),
        (_silence(4900), [absent, present]),
        (_loud(20), [absent, present]),
        (_silence(5000), [absent, present, absent]),
    ):
        streamer._maybe_report_signal(pcm)  # noqa: SLF001
        await asyncio.sleep(0)
        assert client._admitted_connection.signals == expected


async def test_reports_signal_captured_before_connecting() -> None:
    """A signal that started before the connection reaches the server once connected."""
    streamer, client = _make()
    connection = client._admitted_connection
    client._admitted_connection = None  # type: ignore[assignment]

    streamer._maybe_report_signal(_loud(500))  # noqa: SLF001
    client._admitted_connection = connection
    streamer._maybe_report_signal(_loud(20))  # noqa: SLF001
    await asyncio.sleep(0)

    assert connection.signals == [SignalState.PRESENT]


async def test_retries_signal_the_connection_refused() -> None:
    """A signal refused before the source role is active is sent again."""
    streamer, client = _make()
    connection = client._admitted_connection
    connection.refuse_next = True

    streamer._maybe_report_signal(_loud(500))  # noqa: SLF001
    await asyncio.sleep(0)
    streamer._maybe_report_signal(_loud(20))  # noqa: SLF001
    await asyncio.sleep(0)

    assert connection.signals == [SignalState.PRESENT]


async def test_handle_source_command_dispatches_start_stop() -> None:
    """A server start command begins streaming; a stop command ends it."""
    streamer, client = _make()

    streamer.handle_source_command(
        ServerCommandPayload(source=SourceCommandServerPayload(command="start"))
    )
    await asyncio.sleep(0.05)
    assert streamer._streaming.is_set()  # noqa: SLF001
    assert client.capture.starts == 1

    streamer.handle_source_command(
        ServerCommandPayload(source=SourceCommandServerPayload(command="stop"))
    )
    await asyncio.sleep(0.05)
    assert not streamer._streaming.is_set()  # noqa: SLF001
    assert client.capture.stops == 1


async def test_start_after_the_server_dropped_the_role_streams_again() -> None:
    """A start after the SDK ended the stream on its own opens a new one."""
    streamer, client = _make()
    await streamer._begin_stream()  # noqa: SLF001

    await streamer._begin_stream()  # noqa: SLF001

    assert client.capture.starts == 2
    assert streamer.streaming


async def test_stop_waits_for_in_progress_start() -> None:
    """A quick stop cannot be overtaken by an unfinished start."""
    streamer, client = _make()
    client.capture.start_gate = asyncio.Event()

    start = asyncio.create_task(streamer._begin_stream())  # noqa: SLF001
    await asyncio.sleep(0)
    stop = asyncio.create_task(streamer._end_stream())  # noqa: SLF001
    client.capture.start_gate.set()
    await asyncio.gather(start, stop)

    assert not streamer.streaming
    assert client.capture.stops == 1
