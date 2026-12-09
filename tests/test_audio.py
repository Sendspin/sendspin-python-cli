from __future__ import annotations

import time
from types import SimpleNamespace

from aiosendspin.client import AudioFormat, PCMFormat
from aiosendspin.models.types import AudioCodec

import sendspin.audio
from sendspin.audio import AudioPlayer, PlaybackState, _QueuedChunk


class _NoCallbackStatus:
    input_underflow = False
    output_underflow = False

    def __bool__(self) -> bool:
        return False


def test_drop_correction_discards_one_frame_without_repeating_previous() -> None:
    now_us = 0

    def now() -> int:
        return now_us

    player = AudioPlayer(lambda ts: ts, lambda ts: ts, now_us=now)
    player._format = SimpleNamespace(  # noqa: SLF001
        sample_rate=48_000,
        channels=1,
        bit_depth=16,
        frame_size=2,
    )
    player._playback_state = PlaybackState.PLAYING  # noqa: SLF001
    player._drop_every_n_frames = 1  # noqa: SLF001
    player._frames_until_next_drop = 1  # noqa: SLF001
    player._queue.put(  # noqa: SLF001
        _QueuedChunk(
            server_timestamp_us=0,
            audio_data=b"\x01\x00\x02\x00\x03\x00",
        )
    )

    out = bytearray(4)
    player._audio_callback(  # noqa: SLF001
        memoryview(out),
        frames=2,
        time=SimpleNamespace(outputBufferDacTime=0.0),
        status=_NoCallbackStatus(),
    )

    assert bytes(out) == b"\x01\x00\x03\x00"


def test_underflow_skips_to_the_audio_the_dac_plays_now() -> None:
    player = AudioPlayer(lambda ts: ts, lambda ts: ts, now_us=lambda: 10_000_000)
    player._format = SimpleNamespace(  # noqa: SLF001
        sample_rate=1_000,
        channels=1,
        bit_depth=16,
        frame_size=2,
    )
    player._playback_state = PlaybackState.PLAYING  # noqa: SLF001
    player._server_ts_cursor_us = 9_000_000  # noqa: SLF001
    player._queue.put(  # noqa: SLF001
        _QueuedChunk(
            server_timestamp_us=9_000_000,
            audio_data=b"".join(i.to_bytes(2, "little") for i in range(2_000)),
        )
    )

    out = bytearray(4)
    player._audio_callback(  # noqa: SLF001
        memoryview(out),
        frames=2,
        time=SimpleNamespace(outputBufferDacTime=10.0),
        status=SimpleNamespace(input_underflow=False, output_underflow=True),
    )

    assert bytes(out) == (1_000).to_bytes(2, "little") + (1_001).to_bytes(2, "little")


def test_sync_correction_waits_for_startup_grace_period() -> None:
    now_us = 1_000_000

    def now() -> int:
        return now_us

    player = AudioPlayer(lambda ts: ts, lambda ts: ts, now_us=now)
    player._format = SimpleNamespace(sample_rate=48_000)  # noqa: SLF001
    player._playback_started_loop_time_us = now_us  # noqa: SLF001

    player._update_correction_schedule(50_000)  # noqa: SLF001

    assert player._drop_every_n_frames == 0  # noqa: SLF001
    assert player._insert_every_n_frames == 0  # noqa: SLF001


class _FakeOutputStream:
    def __init__(self, **_: object) -> None:
        self.latency = 0.05
        self.started = False

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        return

    def close(self) -> None:
        return


def _pcm_format(sample_rate: int) -> AudioFormat:
    return AudioFormat(AudioCodec.PCM, PCMFormat(sample_rate, 2, 16))


def _record_rates_at_stop(player: AudioPlayer) -> list[int]:
    """Make the current stream's stop slow and record the player's sample rate when it runs."""
    rates: list[int] = []

    def stop() -> None:
        time.sleep(0.02)
        rates.append(player._format.sample_rate)  # noqa: SLF001

    player._stream.stop = stop  # noqa: SLF001
    return rates


def test_set_format_stops_old_stream_and_schedules_a_fresh_start(monkeypatch) -> None:
    monkeypatch.setattr(sendspin.audio.sounddevice, "RawOutputStream", _FakeOutputStream)
    device = SimpleNamespace(device_id=None)
    player = AudioPlayer(lambda ts: ts, lambda ts: ts, now_us=lambda: 0)
    player.set_format(_pcm_format(44_100), device=device)
    rates_at_stop = _record_rates_at_stop(player)
    player._playback_state = PlaybackState.PLAYING  # noqa: SLF001
    player._scheduled_start_loop_time_us = 1_000  # noqa: SLF001

    player.set_format(_pcm_format(96_000), device=device)
    assert rates_at_stop == [44_100]
    player.submit(5_000_000, b"\x00" * 4 * 960)

    assert player._playback_state == PlaybackState.WAITING_FOR_START  # noqa: SLF001
    assert player._first_server_timestamp_us == 5_000_000  # noqa: SLF001


def test_set_format_waits_for_close_after_stream_end(monkeypatch) -> None:
    monkeypatch.setattr(sendspin.audio.sounddevice, "RawOutputStream", _FakeOutputStream)
    device = SimpleNamespace(device_id=None)
    player = AudioPlayer(lambda ts: ts, lambda ts: ts, now_us=lambda: 0)
    player.set_format(_pcm_format(44_100), device=device)
    rates_at_stop = _record_rates_at_stop(player)

    player.close_stream()
    player.set_format(_pcm_format(96_000), device=device)

    assert rates_at_stop == [44_100]


def test_clear_keeps_a_started_stream_running(monkeypatch) -> None:
    monkeypatch.setattr(sendspin.audio.sounddevice, "RawOutputStream", _FakeOutputStream)
    player = AudioPlayer(lambda ts: ts, lambda ts: ts, now_us=lambda: 0)
    player.set_format(_pcm_format(48_000), device=SimpleNamespace(device_id=None))
    calls: list[str] = []
    player._stream.start = lambda: calls.append("start")  # noqa: SLF001
    player._stream.stop = lambda: calls.append("stop")  # noqa: SLF001
    player.submit(1_000_000, b"\x00" * 4 * 480)
    player.start_output()

    player.clear()
    player.submit(2_000_000, b"\x00" * 4 * 480)
    player.start_output()
    player._stream_executor.shutdown(wait=True)  # noqa: SLF001

    assert calls == ["start"]


def test_set_format_after_stream_end_starts_the_new_stream(monkeypatch) -> None:
    monkeypatch.setattr(sendspin.audio.sounddevice, "RawOutputStream", _FakeOutputStream)
    device = SimpleNamespace(device_id=None)
    player = AudioPlayer(lambda ts: ts, lambda ts: ts, now_us=lambda: 0)
    player.set_format(_pcm_format(48_000), device=device)
    player.submit(1_000_000, b"\x00" * 4 * 480)
    player.start_output()

    player.close_stream()
    player.set_format(_pcm_format(48_000), device=device)
    stream = player._stream  # noqa: SLF001
    player.submit(2_000_000, b"\x00" * 4 * 480)
    player.start_output()
    player._stream_executor.shutdown(wait=True)  # noqa: SLF001

    assert stream.started


def test_start_output_starts_stream_below_startup_buffer(monkeypatch) -> None:
    monkeypatch.setattr(sendspin.audio.sounddevice, "RawOutputStream", _FakeOutputStream)
    player = AudioPlayer(lambda ts: ts, lambda ts: ts, now_us=lambda: 0)
    player.set_format(_pcm_format(48_000), device=SimpleNamespace(device_id=None))
    player.submit(1_000_000, b"\x00" * 4 * 480)
    stream = player._stream  # noqa: SLF001

    player.start_output()
    player._stream_executor.shutdown(wait=True)  # noqa: SLF001

    assert stream.started
