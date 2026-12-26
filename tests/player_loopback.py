"""A player connected to an aiosendspin server over a loopback socket, with a fake audio device."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import numpy as np
import pytest
import sounddevice
from aiohttp.test_utils import TestServer
from aiosendspin.noise import Identity, InMemoryClientPairingStore

from sendspin.audio_connector import AudioStreamHandler
from sendspin.audio_devices import AudioDevice
from sendspin.daemon.daemon import DaemonArgs, SendspinDaemon
from sendspin.serve.server import SendspinPlayerServer
from sendspin.settings import ClientSettings

SAMPLE_RATE = 48_000


class RecordingOutputStream:
    """A PortAudio output stream that records what the player writes, in real time."""

    opened: ClassVar[list[RecordingOutputStream]] = []
    output_latency: ClassVar[float | None] = None
    """Seconds between the device asking for audio and playing it, one block when None."""

    def __init__(
        self, *, samplerate: int, channels: int, dtype: str, blocksize: int, callback, **_
    ) -> None:
        self.opened.append(self)
        self.written = bytearray()
        self.samplerate = samplerate
        self.channels = channels
        self.sample_size = {"int16": 2, "int24": 3}[dtype]
        self.player = callback.__self__
        self._block_duration = blocksize / samplerate
        self.latency = self.output_latency or self._block_duration
        self._blocksize = blocksize
        self._callback = callback
        self._block_dac_times: list[float] = []
        self._asking = threading.Lock()
        self._stopped = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stopped.set()
        if self._thread.is_alive():
            self._thread.join()

    def close(self) -> None:
        return

    def hold(self) -> None:
        """Keep the device from asking for audio until release()."""
        self._asking.acquire()

    def release(self) -> None:
        self._asking.release()

    def _run(self) -> None:
        # Ask on a fixed schedule, as a device clock does: a late block is followed sooner.
        next_ask = time.monotonic()
        while True:
            next_ask += self._block_duration
            if self._stopped.wait(max(0.0, next_ask - time.monotonic())):
                return
            with self._asking:
                block = bytearray(self._blocksize * self.channels * self.sample_size)
                now = time.monotonic()
                self._callback(
                    memoryview(block),
                    self._blocksize,
                    SimpleNamespace(currentTime=now, outputBufferDacTime=now + self.latency),
                    sounddevice.CallbackFlags(),
                )
                self.written.extend(block)
                self._block_dac_times.append(now + self.latency)

    def played_at(self, frame: int) -> float:
        """Return when the device plays a frame it wrote, in seconds on the monotonic clock."""
        block, offset = divmod(frame, self._blocksize)
        return self._block_dac_times[block] + offset / self.samplerate

    def played_frames(self) -> list[list[int]]:
        """Return the distinct frames written, without the silence before the start."""
        samples = np.frombuffer(bytes(self.written), dtype=np.uint8).reshape(-1, self.sample_size)
        padded = np.zeros((len(samples), 4), dtype=np.uint8)
        padded[:, -self.sample_size :] = samples
        frames = padded.view("<i4").reshape(-1, self.channels) >> (32 - 8 * self.sample_size)
        return np.unique(frames[frames.any(axis=1)], axis=0).tolist()


def use_recording_output(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the player open recording output streams instead of a PortAudio device."""
    monkeypatch.setattr(RecordingOutputStream, "opened", [])
    monkeypatch.setattr(sounddevice, "RawOutputStream", RecordingOutputStream)
    monkeypatch.setattr(sounddevice, "check_output_settings", lambda **_: None)
    monkeypatch.setattr(sounddevice, "query_devices", lambda *_: {"hostapi": 0})
    monkeypatch.setattr(sounddevice, "query_hostapis", lambda *_: {"name": "ALSA"})


@asynccontextmanager
async def connected_player(
    tmp_path: Path, max_channels: int
) -> AsyncIterator[SendspinPlayerServer]:
    """Connect the daemon's client and audio handler to a server over a loopback socket."""
    daemon = SendspinDaemon(
        DaemonArgs(
            audio_device=AudioDevice(
                index=0,
                name="Fake",
                output_channels=max_channels,
                sample_rate=SAMPLE_RATE,
                is_default=True,
            ),
            identity=Identity.generate(),
            pairing_store=InMemoryClientPairingStore(),
            client_name="Player",
            settings=ClientSettings(_settings_file=tmp_path / "settings.json"),
            use_mpris=False,
        )
    )
    handler = AudioStreamHandler(daemon._args.audio_device)
    daemon._audio_handler = handler
    client = daemon._create_client()
    await client.set_unpaired_access(enabled=True)
    handler.attach_client(client)

    server = SendspinPlayerServer(
        loop=asyncio.get_running_loop(), identity=Identity.generate(), server_name="Server"
    )
    # Serve the app without start_server(), which would advertise the server over mDNS.
    async with TestServer(server._create_web_application()) as http_server:
        try:
            await client.connect(str(http_server.make_url(server.API_PATH)))
            yield server
        finally:
            await client.disconnect()
            await handler.shutdown()
            await server.close()
