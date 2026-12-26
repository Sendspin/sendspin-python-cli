"""5.1 and 7.1 streams from an aiosendspin server to the audio device of a player."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
import sounddevice
from aiosendspin.models.types import AudioCodec
from aiosendspin.server import AudioFormat
from player_loopback import (
    SAMPLE_RATE,
    RecordingOutputStream,
    connected_player,
    use_recording_output,
)

from sendspin.serve.server import SendspinPlayerServer


@pytest.fixture(autouse=True)
def _fake_audio_device(monkeypatch: pytest.MonkeyPatch) -> None:
    use_recording_output(monkeypatch)


def _channel_value(channel: int, bit_depth: int) -> int:
    """Return the sample value that marks a channel, using every byte of the sample."""
    return channel * (0x0102 if bit_depth == 16 else 0x010203)


async def _play(
    server: SendspinPlayerServer, codec: AudioCodec, bit_depth: int, channels: int
) -> RecordingOutputStream:
    """Play a marked signal in this format and return the device stream it played on."""
    audio_format = AudioFormat(SAMPLE_RATE, bit_depth, channels)
    frame = b"".join(
        _channel_value(channel, bit_depth).to_bytes(bit_depth // 8, "little")
        for channel in range(1, channels + 1)
    )
    already_opened = len(RecordingOutputStream.opened)

    async with asyncio.timeout(10):
        while not server.connected_clients:
            await asyncio.sleep(0.01)
        [peer] = server.connected_clients
        while (player := peer.role("player@v1")) is None:
            await asyncio.sleep(0.01)
        assert player.set_preferred_format(audio_format, codec)
        stream = peer.group.start_stream()
        for _ in range(4):
            stream.prepare_audio(frame * (SAMPLE_RATE // 2), audio_format)
            await stream.commit_audio()
        while not (opened := RecordingOutputStream.opened[already_opened:]) or not any(
            opened[-1].written
        ):
            await asyncio.sleep(0.05)
        await asyncio.sleep(0.2)
        stream.stop()
    [output] = opened
    assert (output.samplerate, output.channels, output.sample_size * 8) == (
        SAMPLE_RATE,
        channels,
        bit_depth,
    )
    return output


@pytest.mark.parametrize(
    ("codec", "bit_depth", "channels", "host_api", "expected"),
    [
        (AudioCodec.PCM, 16, 6, "ALSA", [1, 2, 5, 6, 3, 4]),
        (AudioCodec.FLAC, 16, 6, "ALSA", [1, 2, 5, 6, 3, 4]),
        (AudioCodec.PCM, 24, 6, "ALSA", [1, 2, 5, 6, 3, 4]),
        (AudioCodec.FLAC, 24, 6, "ALSA", [1, 2, 5, 6, 3, 4]),
        (AudioCodec.FLAC, 16, 8, "ALSA", [1, 2, 5, 6, 3, 4, 7, 8]),
        (AudioCodec.PCM, 16, 6, "Core Audio", [1, 2, 3, 4, 5, 6]),
        (AudioCodec.FLAC, 16, 6, "Core Audio", [1, 2, 3, 4, 5, 6]),
    ],
)
async def test_every_channel_plays_on_its_output(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    codec: AudioCodec,
    bit_depth: int,
    channels: int,
    host_api: str,
    expected: list[int],
) -> None:
    monkeypatch.setattr(sounddevice, "query_hostapis", lambda *_: {"name": host_api})

    async with connected_player(tmp_path, channels) as server:
        output = await _play(server, codec, bit_depth, channels)

    assert output.played_frames() == [[_channel_value(n, bit_depth) for n in expected]]


async def test_only_six_channel_audio_is_reordered_when_the_format_changes(tmp_path: Path) -> None:
    async with connected_player(tmp_path, 6) as server:
        outputs = [await _play(server, AudioCodec.PCM, 16, channels) for channels in (6, 2, 6)]

    assert len({id(output.player) for output in outputs}) == 1
    surround = [[_channel_value(n, 16) for n in (1, 2, 5, 6, 3, 4)]]
    stereo = [[_channel_value(n, 16) for n in (1, 2)]]
    assert [output.played_frames() for output in outputs] == [surround, stereo, surround]
