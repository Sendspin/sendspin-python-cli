"""Audio capture and streaming for the Sendspin source role.

``SourceStreamer`` captures 16-bit PCM from a local input (a synthetic sine test
tone or a real line-in/microphone via ``sounddevice``) and feeds an SDK-managed
``SourceCapture``. The server is
the sole initiator of streaming: capture flows to the server only after a
``server/command`` ``start`` and stops on ``stop`` (or disconnect).
"""

from __future__ import annotations

import asyncio
import logging
import math
import struct
import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING

from aiosendspin.models.player import SupportedAudioFormat
from aiosendspin.models.types import AudioCodec, SignalState

from sendspin.source_utils import calc_level
from sendspin.utils import create_task

if TYPE_CHECKING:
    from aiosendspin.client import SendspinClient
    from aiosendspin.client.connection import SendspinConnection
    from aiosendspin.client.source import SourceCapture
    from aiosendspin.models.core import ServerCommandPayload

logger = logging.getLogger(__name__)

_SINE_AMPLITUDE = 0.3


@dataclass(slots=True)
class SourceStreamConfig:
    """Configuration for a source capture session."""

    codec: AudioCodec
    input_kind: str  # "sine" | "linein"
    device: str | None
    sample_rate: int
    channels: int
    frame_ms: int
    sine_hz: float
    signal_threshold_db: float

    @property
    def samples_per_frame(self) -> int:
        """Number of samples per captured frame."""
        return max(1, self.sample_rate * self.frame_ms // 1000)


class SourceStreamer:
    """Captures audio and streams it to the server when the server requests it."""

    def __init__(self, client: SendspinClient, config: SourceStreamConfig) -> None:
        """Initialize the streamer for a client and capture configuration."""
        self._client = client
        self._config = config
        self._streaming = asyncio.Event()
        self._capture: SourceCapture | None = None
        self._last_signal: SignalState | None = None
        self._command_lock = asyncio.Lock()

    async def run(self) -> None:
        """Run the capture loop until cancelled.

        Captured audio flows to the server only while streaming is active (after a
        server ``start`` command); see :meth:`handle_source_command`.
        """
        if self._config.input_kind == "sine":
            await self._stream_sine()
        else:
            await self._stream_linein()

    @property
    def streaming(self) -> bool:
        """Whether the source is currently streaming to the server."""
        return self._streaming.is_set()

    def handle_source_command(self, payload: ServerCommandPayload) -> None:
        """React to a server start/stop command."""
        if payload.source is None:
            return
        logger.info("Received source %s command", payload.source.command)
        if payload.source.command == "start":
            create_task(self._begin_stream())
        elif payload.source.command == "stop":
            create_task(self._end_stream())

    async def reset(self) -> None:
        """Clear streaming state (e.g., on disconnect)."""
        await self._end_stream()
        self._last_signal = None

    async def _begin_stream(self) -> None:
        async with self._command_lock:
            if self._streaming.is_set():
                return
            cfg = self._config
            capture = self._client.create_source_capture(
                SupportedAudioFormat(
                    codec=cfg.codec,
                    sample_rate=cfg.sample_rate,
                    bit_depth=16,
                    channels=cfg.channels,
                )
            )
            await capture.start()
            self._capture = capture
            self._streaming.set()
            logger.info("Source streaming started (%s, %d Hz)", cfg.codec.value, cfg.sample_rate)

    async def _end_stream(self) -> None:
        async with self._command_lock:
            if not self._streaming.is_set():
                return
            self._streaming.clear()
            capture = self._capture
            self._capture = None
            if capture is not None:
                await capture.stop()
            logger.info("Source streaming stopped")

    async def _send_frame(self, pcm: bytes, capture_timestamp_us: int | None = None) -> None:
        """Report the input signal and stream the frame when active."""
        self._maybe_report_signal(pcm)
        async with self._command_lock:
            if not self._streaming.is_set() or self._capture is None:
                return
            await self._capture.feed(pcm, capture_timestamp_us)

    def _maybe_report_signal(self, pcm: bytes) -> None:
        level = calc_level(pcm)
        threshold = 10 ** (self._config.signal_threshold_db / 20)
        signal = SignalState.PRESENT if level >= threshold else SignalState.ABSENT
        connection = self._client._admitted_connection  # noqa: SLF001
        if connection is None or signal == self._last_signal:
            return
        self._last_signal = signal
        create_task(self._send_signal(connection, signal))

    async def _send_signal(self, connection: SendspinConnection, signal: SignalState) -> None:
        try:
            await connection.send_source_signal(signal)
        except RuntimeError:
            # Retried with the next frame, for example once the server activates the source role.
            self._last_signal = None

    async def _stream_sine(self) -> None:
        cfg = self._config
        samples = cfg.samples_per_frame
        phase = 0.0
        increment = 2 * math.pi * cfg.sine_hz / cfg.sample_rate
        start_us = self._client.now_us()
        sent = 0
        while True:
            buffer = bytearray()
            for _ in range(samples):
                value = int(_SINE_AMPLITUDE * math.sin(phase) * 32767)
                phase += increment
                buffer.extend(struct.pack("<h", value) * cfg.channels)
            await self._send_frame(bytes(buffer), start_us + sent * 1_000_000 // cfg.sample_rate)
            sent += samples
            next_frame_us = start_us + sent * 1_000_000 // cfg.sample_rate
            await asyncio.sleep(max(0, next_frame_us - self._client.now_us()) / 1_000_000)

    async def _stream_linein(self) -> None:
        import sounddevice  # noqa: PLC0415

        cfg = self._config
        if cfg.device is not None:
            from sendspin.audio_devices import resolve_input_device  # noqa: PLC0415

            device = resolve_input_device(cfg.device)
            if device.alsa_device_name is not None:
                await self._stream_alsa(device.alsa_device_name)
                return
            device_id: int | str | None = device.device_id
        else:
            device_id = None
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[tuple[bytes, int]] = asyncio.Queue(maxsize=32)

        def _enqueue(data: bytes, capture_us: int) -> None:
            try:
                queue.put_nowait((data, capture_us))
            except asyncio.QueueFull:
                logger.debug("Source capture queue full; dropping frame")

        def _callback(indata: object, _frames: int, _time: object, status: object) -> None:
            if status:
                logger.debug("Input stream status: %s", status)
            data = bytes(indata)  # type: ignore[call-overload]
            loop.call_soon_threadsafe(_enqueue, data, self._client.now_us())

        stream = sounddevice.RawInputStream(
            samplerate=cfg.sample_rate,
            channels=cfg.channels,
            dtype="int16",
            blocksize=cfg.samples_per_frame,
            device=device_id,
            callback=_callback,
        )
        with stream:
            logger.info(
                "Capturing from input device %s (%d Hz, %d ch)",
                cfg.device or "default",
                cfg.sample_rate,
                cfg.channels,
            )
            while True:
                data, capture_us = await queue.get()
                await self._send_frame(data, capture_us)

    async def _stream_alsa(self, device: str) -> None:
        """Capture a raw ALSA PCM directly with arecord."""
        cfg = self._config
        process = await asyncio.create_subprocess_exec(
            "arecord",
            "-q",
            "-D",
            device,
            "-t",
            "raw",
            "-f",
            "S16_LE",
            "-r",
            str(cfg.sample_rate),
            "-c",
            str(cfg.channels),
            "--period-size",
            str(cfg.samples_per_frame),
            stdout=asyncio.subprocess.PIPE,
            stderr=sys.stderr,
        )
        assert process.stdout is not None
        frame_bytes = cfg.samples_per_frame * cfg.channels * 2
        try:
            while True:
                try:
                    data = await process.stdout.readexactly(frame_bytes)
                except asyncio.IncompleteReadError as exc:
                    if exc.partial:
                        logger.warning("Discarding %d trailing ALSA PCM bytes", len(exc.partial))
                    break
                await self._send_frame(data)
            if await process.wait() != 0:
                raise RuntimeError(f"arecord exited with status {process.returncode}")
        finally:
            if process.returncode is None:
                process.terminate()
                await process.wait()
