"""Stream clears from an aiosendspin server to the audio device of a player."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

import numpy as np
import pytest
from aiosendspin.models.types import AudioCodec
from aiosendspin.server import AudioFormat
from aiosendspin.server.push_stream import PushStream
from player_loopback import (
    SAMPLE_RATE,
    RecordingOutputStream,
    connected_player,
    use_recording_output,
)

import sendspin.daemon.daemon as daemon_module
from sendspin.audio import AudioPlayer
from sendspin.serve.server import SendspinPlayerServer

_ORIGINAL = 1
_REPLACEMENT = 2
_SILENCE = 0


@pytest.fixture(autouse=True)
def _fake_audio_device(monkeypatch: pytest.MonkeyPatch) -> None:
    use_recording_output(monkeypatch)


@pytest.fixture
def exact_output(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the output compare exactly, frame by frame."""
    # The fake device asks for audio from a sleep loop, whose jitter reads as a sync error.
    # Keep the sync correction from dropping or repeating single frames for that.
    monkeypatch.setattr(AudioPlayer, "_CORRECTION_DEADBAND_US", 10**9)


def _audio(source: int, first_frame: int, frames: int) -> bytes:
    """Return audio whose frames each hold their source and their position in the stream."""
    position = np.arange(first_frame, first_frame + frames)
    audio = np.empty((frames, 2), dtype="<i2")
    audio[:, 0] = 1 + (position & 0x3FFF)
    audio[:, 1] = (source << 12) | (position >> 14)
    return audio.tobytes()


def _frames(output: RecordingOutputStream) -> np.ndarray:
    return np.frombuffer(bytes(output.written), dtype="<i2").reshape(-1, 2)


def _played(output: RecordingOutputStream) -> tuple[list[int], list[int]]:
    """Return the source and position of every frame played from the first to the last sound."""
    frames = _frames(output).astype(np.int64)
    sounding = np.flatnonzero(frames.any(axis=1))
    frames = frames[sounding[0] : sounding[-1] + 1]
    sources = frames[:, 1] >> 12
    positions = ((frames[:, 1] & 0xFFF) << 14) | (frames[:, 0] - 1)
    return sources.tolist(), np.where(sources == _SILENCE, -1, positions).tolist()


def _frame_at(timestamp_us: int, stream_start_us: int, sample_rate: int = SAMPLE_RATE) -> int:
    return round((timestamp_us - stream_start_us) * sample_rate / 1_000_000)


async def _start_stream(
    server: SendspinPlayerServer,
    codec: AudioCodec = AudioCodec.PCM,
    sample_rate: int = SAMPLE_RATE,
) -> tuple[PushStream, int, RecordingOutputStream]:
    """Buffer six seconds of original audio and return once the device plays it."""
    audio_format = AudioFormat(sample_rate, 16, 2)
    async with asyncio.timeout(10):
        while not server.connected_clients:
            await asyncio.sleep(0.01)
        [peer] = server.connected_clients
        while (player := peer.role("player@v1")) is None:
            await asyncio.sleep(0.01)
        assert player.set_preferred_format(audio_format, codec)
        stream = peer.group.start_stream()
        stream.prepare_audio(_audio(_ORIGINAL, 0, 6 * sample_rate), audio_format)
        stream_start_us = await stream.commit_audio()
        while not RecordingOutputStream.opened or not any(RecordingOutputStream.opened[0].written):
            await asyncio.sleep(0.05)
    return stream, stream_start_us, RecordingOutputStream.opened[0]


def _buffered_chunk_starts(output: RecordingOutputStream) -> list[int]:
    """Return the server timestamps of the chunks the player holds for the device."""
    queued = list(output.player._queue.queue)
    return [chunk.server_timestamp_us for chunk in queued if chunk.audio_data]


def _replacement_is_buffered(output: RecordingOutputStream) -> bool:
    """Return whether the next audio the player holds for the device is replacement audio."""
    queued = [chunk.audio_data for chunk in list(output.player._queue.queue) if chunk.audio_data]
    return bool(queued) and queued[0][3] >> 4 == _REPLACEMENT


async def _replace_from(
    stream: PushStream, cut_us: int, stream_start_us: int, sample_rate: int = SAMPLE_RATE
) -> None:
    """Cut the stream at a timestamp and commit three seconds of replacement audio from it."""
    assert await stream.clear_from(cut_us)
    cut_frame = _frame_at(cut_us, stream_start_us, sample_rate)
    stream.prepare_audio(
        _audio(_REPLACEMENT, cut_frame, 3 * sample_rate), AudioFormat(sample_rate, 16, 2)
    )
    assert await stream.commit_audio() == cut_us


async def _play_until(server: SendspinPlayerServer, timestamp_us: int) -> None:
    """Wait until the device has played the audio up to a server timestamp."""
    await asyncio.sleep((timestamp_us - server.clock.now_us()) / 1_000_000 + 0.3)


def _assert_switched_seamlessly(
    output: RecordingOutputStream, switch_frame: int, played_until_frame: int
) -> None:
    """Check that the original audio played up to a frame and the replacement from there on."""
    sources, positions = _played(output)
    first = positions[0]
    assert first < switch_frame < played_until_frame <= positions[-1]
    count = played_until_frame - first
    assert positions[:count] == list(range(first, played_until_frame))
    assert sources[:count] == [_ORIGINAL] * (switch_frame - first) + [_REPLACEMENT] * (
        played_until_frame - switch_frame
    )


@pytest.mark.usefixtures("exact_output")
@pytest.mark.parametrize(
    ("codec", "sample_rate"),
    [(AudioCodec.PCM, 48_000), (AudioCodec.FLAC, 48_000), (AudioCodec.FLAC, 44_100)],
)
async def test_timestamped_clear_replaces_buffered_audio_without_a_gap(
    tmp_path: Path, codec: AudioCodec, sample_rate: int
) -> None:
    async with connected_player(tmp_path, 2) as server:
        stream, stream_start_us, output = await _start_stream(server, codec, sample_rate)
        playback_started = output.player._playback_started_loop_time_us
        cut_us = next(
            start
            for start in _buffered_chunk_starts(output)
            if start >= server.clock.now_us() + 1_000_000
        )

        await _replace_from(stream, cut_us, stream_start_us, sample_rate)
        await _play_until(server, cut_us + 500_000)
        stream.stop()

    cut_frame = _frame_at(cut_us, stream_start_us, sample_rate)
    _assert_switched_seamlessly(output, cut_frame, cut_frame + sample_rate // 2)
    assert output.player._playback_started_loop_time_us == playback_started != 0


@pytest.mark.usefixtures("exact_output")
async def test_timestamped_clear_beyond_the_buffered_audio_keeps_all_of_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A player that buffers about a second has the server hold the rest back.
    player_support = daemon_module.ClientHelloPlayerSupport
    monkeypatch.setattr(
        daemon_module,
        "ClientHelloPlayerSupport",
        lambda **kwargs: player_support(**{**kwargs, "buffer_capacity": 200_000}),
    )

    async with connected_player(tmp_path, 2) as server:
        stream, stream_start_us, output = await _start_stream(server)
        buffered = _buffered_chunk_starts(output)
        cut_us = buffered[-1] + 40 * (buffered[-1] - buffered[-2])

        await _replace_from(stream, cut_us, stream_start_us)
        await _play_until(server, cut_us + 500_000)
        stream.stop()

    cut_frame = _frame_at(cut_us, stream_start_us)
    _assert_switched_seamlessly(output, cut_frame, cut_frame + SAMPLE_RATE // 2)


@pytest.mark.usefixtures("exact_output")
@pytest.mark.parametrize("sample_rate", [48_000, 44_100])
async def test_audio_the_device_already_took_plays_on_after_a_timestamped_clear(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sample_rate: int
) -> None:
    # The device takes audio half a second before it plays, more than the lead of a cut.
    monkeypatch.setattr(RecordingOutputStream, "output_latency", 0.5)

    async with connected_player(tmp_path, 2) as server:
        stream, stream_start_us, output = await _start_stream(server, sample_rate=sample_rate)
        chunk_starts = _buffered_chunk_starts(output)
        await asyncio.sleep(0.4)
        # Hold the device, so that what it took stays the same until the replacement arrived.
        output.hold()
        try:
            taken = chunk_starts.index(_buffered_chunk_starts(output)[0])
            assert taken >= 6
            taken_until_us, cut_us = chunk_starts[taken], chunk_starts[taken - 6]
            await _replace_from(stream, cut_us, stream_start_us, sample_rate)
            async with asyncio.timeout(5):
                while not _replacement_is_buffered(output):
                    await asyncio.sleep(0.01)
        finally:
            output.release()
        await _play_until(server, taken_until_us)
        stream.stop()

    taken_until_frame = _frame_at(taken_until_us, stream_start_us, sample_rate)
    _assert_switched_seamlessly(output, taken_until_frame, taken_until_frame + sample_rate // 2)


async def test_late_replacement_plays_at_its_own_time(tmp_path: Path) -> None:
    async with connected_player(tmp_path, 2) as server:
        stream, _, output = await _start_stream(server)
        cut_us = next(
            start
            for start in _buffered_chunk_starts(output)
            if start >= server.clock.now_us() + 1_000_000
        )

        assert await stream.clear_from(cut_us)
        # The device ran out of the audio before the cut when the replacement comes.
        await _play_until(server, cut_us)
        stream.prepare_audio(_audio(_REPLACEMENT, 0, SAMPLE_RATE), AudioFormat(SAMPLE_RATE, 16, 2))
        replacement_start_us = await stream.commit_audio()
        device_to_server_us = server.clock.now_us() - time.monotonic() * 1_000_000
        await _play_until(server, replacement_start_us + 500_000)
        stream.stop()

    assert replacement_start_us > cut_us
    sources, positions = _played(output)
    first_sound = int(np.flatnonzero(_frames(output).any(axis=1))[0])
    first_replacement = sources.index(_REPLACEMENT)
    played_at_us = output.played_at(first_sound + first_replacement) * 1_000_000
    due_at_us = replacement_start_us + positions[first_replacement] * 1_000_000 / SAMPLE_RATE
    assert abs(played_at_us + device_to_server_us - due_at_us) < 5_000


@pytest.mark.usefixtures("exact_output")
async def test_plain_clear_drops_all_buffered_audio(tmp_path: Path) -> None:
    async with connected_player(tmp_path, 2) as server:
        stream, stream_start_us, output = await _start_stream(server)
        cleared_at_frame = _frame_at(server.clock.now_us(), stream_start_us)

        stream.clear()
        stream.prepare_audio(_audio(_REPLACEMENT, 0, SAMPLE_RATE), AudioFormat(SAMPLE_RATE, 16, 2))
        await _play_until(server, await stream.commit_audio() + 500_000)
        stream.stop()

    sources, positions = _played(output)
    original = sources.count(_ORIGINAL)
    silence = sources.count(_SILENCE)
    replacement = len(sources) - original - silence
    assert sources == [_ORIGINAL] * original + [_SILENCE] * silence + [_REPLACEMENT] * replacement
    assert silence > 0
    # The audio buffered beyond what the device already took is gone.
    assert positions[original - 1] < cleared_at_frame + SAMPLE_RATE // 4
    first_replacement = positions[-replacement]
    assert positions[-replacement:] == list(
        range(first_replacement, first_replacement + replacement)
    )
    assert replacement > SAMPLE_RATE // 4
