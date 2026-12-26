from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

import pytest
from aiosendspin.models.core import StreamClearMessage, StreamClearPayload
from aiosendspin.models.visualizer import BeatTiming, VisualizerFrame

from sendspin.visualizer_connector import BeatHandler, PeakHandler, VisualizerHandler


class _FakeClient:
    def __init__(self, output_delay_ms: float = 0.0) -> None:
        self.output_delay_ms = output_delay_ms
        self.visualizer_listeners: list[object] = []
        self.stream_start_listeners: list[object] = []
        self.stream_end_listeners: list[object] = []
        self.stream_clear_listeners: list[object] = []

    def compute_play_time(self, timestamp_us: int) -> int:
        return timestamp_us - round(self.output_delay_ms * 1_000)

    def now_us(self) -> int:
        # Far ahead of the timestamps most tests queue, so their frames are due at once.
        return 10_000_000

    def add_visualizer_listener(self, callback: object):
        return self._add(self.visualizer_listeners, callback)

    def add_stream_start_listener(self, callback: object):
        return self._add(self.stream_start_listeners, callback)

    def add_stream_end_listener(self, callback: object):
        return self._add(self.stream_end_listeners, callback)

    def add_stream_clear_listener(self, callback: object):
        return self._add(self.stream_clear_listeners, callback)

    @staticmethod
    def _add(callbacks: list[object], callback: object):
        callbacks.append(callback)
        return lambda: callbacks.remove(callback)


def test_loudness_only_frame_reaches_emitted_spectrum_frame() -> None:
    """Loudness arrives on its own single-type frame and must not be dropped:
    its value rides along on the next emitted spectrum frame."""

    async def exercise() -> None:
        received: list[VisualizerFrame] = []
        handler = VisualizerHandler(on_frame=received.append)
        client = _FakeClient()
        handler.attach_client(client)
        on_data = client.visualizer_listeners[0]

        on_data([VisualizerFrame(timestamp_us=1, loudness=40000)])
        on_data([VisualizerFrame(timestamp_us=2, spectrum=[1, 2, 3])])
        await asyncio.sleep(0.02)  # let the scheduled emission fire

        assert received, "no frame was emitted"
        emitted = received[-1]
        assert emitted.spectrum == [1, 2, 3]
        assert emitted.loudness == 40000

    asyncio.run(exercise())


def test_stream_clear_drops_stale_f_peak() -> None:
    """stream/clear resets the last-seen f_peak so it can't ride into the next stream."""

    async def exercise() -> None:
        received: list[VisualizerFrame] = []
        handler = VisualizerHandler(on_frame=received.append)
        client = _FakeClient()
        handler.attach_client(client)
        on_data = client.visualizer_listeners[0]
        on_clear = client.stream_clear_listeners[0]

        on_data([VisualizerFrame(timestamp_us=1, f_peak_freq=440)])
        on_clear(StreamClearMessage(StreamClearPayload()))
        on_data([VisualizerFrame(timestamp_us=2, spectrum=[1, 2, 3])])
        await asyncio.sleep(0.02)  # let the scheduled emission fire

        emitted = received[-1]
        assert emitted.spectrum == [1, 2, 3]
        assert emitted.f_peak_freq is None

    asyncio.run(exercise())


@pytest.mark.parametrize(
    ("make_handler", "frame"),
    [
        (
            lambda: VisualizerHandler(on_frame=lambda _frame: None),
            VisualizerFrame(timestamp_us=10_300_000, spectrum=[1, 2, 3]),
        ),
        (
            lambda: BeatHandler(on_beat=lambda _beat: None),
            VisualizerFrame(timestamp_us=10_300_000, is_downbeat=False),
        ),
        (
            lambda: PeakHandler(on_peak=lambda _ts, _strength: None),
            VisualizerFrame(timestamp_us=10_300_000, peak_strength=200),
        ),
    ],
    ids=["spectrum", "beat", "peak"],
)
def test_frames_are_scheduled_when_their_audio_is_heard(
    make_handler: Callable[[], Any], frame: VisualizerFrame
) -> None:
    """A frame is due when its audio is heard, not when that audio leaves the port."""

    async def exercise() -> None:
        handler = make_handler()
        client = _FakeClient(output_delay_ms=500)
        handler.attach_client(client)
        client.visualizer_listeners[0]([frame])

        assert handler._timer is not None
        due_in_s = handler._timer.when() - asyncio.get_running_loop().time()
        assert due_in_s == pytest.approx(0.3, abs=0.05)
        handler.detach()

    asyncio.run(exercise())


_HANDLERS = pytest.mark.parametrize(
    ("make_handler", "make_frame", "fires_every_frame"),
    [
        (
            lambda fired: VisualizerHandler(
                on_frame=lambda frame: fired.append(frame.timestamp_us)
            ),
            lambda timestamp_us: VisualizerFrame(timestamp_us=timestamp_us, spectrum=[1, 2, 3]),
            False,
        ),
        (
            lambda fired: BeatHandler(on_beat=lambda beat: fired.append(beat.timestamp_us)),
            lambda timestamp_us: VisualizerFrame(timestamp_us=timestamp_us, is_downbeat=False),
            True,
        ),
        (
            lambda fired: PeakHandler(on_peak=lambda timestamp_us, _: fired.append(timestamp_us)),
            lambda timestamp_us: VisualizerFrame(timestamp_us=timestamp_us, peak_strength=200),
            True,
        ),
    ],
    ids=["spectrum", "beat", "peak"],
)


@_HANDLERS
@pytest.mark.parametrize(
    ("payload", "kept"),
    [
        (StreamClearPayload(roles=["visualizer"], from_timestamp=3), [1, 2]),
        (StreamClearPayload(from_timestamp=3), [1, 2]),
        (StreamClearPayload(roles=["player"], from_timestamp=3), [1, 2, 3, 4]),
        (StreamClearPayload(), []),
    ],
    ids=["from-timestamp", "all-roles-from-timestamp", "other-role", "plain"],
)
def test_stream_clear_keeps_only_the_frames_before_its_timestamp(
    make_handler: Callable[[list[int]], Any],
    make_frame: Callable[[int], VisualizerFrame],
    fires_every_frame: bool,
    payload: StreamClearPayload,
    kept: list[int],
) -> None:
    async def exercise() -> None:
        fired: list[int] = []
        handler = make_handler(fired)
        client = _FakeClient()
        handler.attach_client(client)

        client.visualizer_listeners[0]([make_frame(timestamp_us) for timestamp_us in (1, 2, 3, 4)])
        client.stream_clear_listeners[0](StreamClearMessage(payload))
        assert len(handler._pending) == len(kept)
        await asyncio.sleep(0.02)  # let the scheduled emission fire

        # The spectrum handler shows the newest frame that is due, or a blank one once cleared.
        assert fired == (kept if fires_every_frame else kept[-1:] or [0])

    asyncio.run(exercise())


@pytest.mark.parametrize(
    ("handler_type", "frames", "kept"),
    [
        (
            BeatHandler,
            [VisualizerFrame(timestamp_us=ts, is_downbeat=ts == 1) for ts in (1, 2, 3)],
            [
                BeatTiming(timestamp_us=1, is_downbeat=True),
                BeatTiming(timestamp_us=2, is_downbeat=False),
            ],
        ),
        (
            PeakHandler,
            [VisualizerFrame(timestamp_us=ts, peak_strength=ts * 10) for ts in (1, 2, 3)],
            [(1, 10), (2, 20)],
        ),
    ],
    ids=["beat", "peak"],
)
def test_timestamped_clear_updates_the_shown_schedule(
    handler_type: Any, frames: list[VisualizerFrame], kept: list[object]
) -> None:
    async def exercise() -> None:
        schedules: list[list[object]] = []
        handler = handler_type(lambda *_: None, on_schedule=schedules.append)
        client = _FakeClient()
        handler.attach_client(client)

        client.visualizer_listeners[0](frames)
        client.stream_clear_listeners[0](
            StreamClearMessage(StreamClearPayload(roles=["visualizer"], from_timestamp=3))
        )

        assert schedules[-1] == kept
        handler.detach()

    asyncio.run(exercise())
