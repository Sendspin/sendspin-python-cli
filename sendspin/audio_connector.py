"""Audio connector for connecting audio playback to a Sendspin client."""

from __future__ import annotations

import asyncio
import collections
import logging
import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, cast

from aiosendspin.models.core import StreamClearMessage, StreamStartMessage
from aiosendspin.models.types import AudioCodec

from sendspin.audio import AudioPlayer
from sendspin.audio_devices import AudioDevice
from sendspin.decoder import FlacDecoder
from sendspin.utils import create_task

if TYPE_CHECKING:
    from aiosendspin.client import AudioFormat, SendspinClient
    from sendspin.volume_controller import VolumeController


logger = logging.getLogger(__name__)


@dataclass(slots=True)
class _ChunkWorkItem:
    """Audio chunk submission work for the synchronous audio worker."""

    server_timestamp_us: int
    audio_data: bytes | bytearray
    fmt: AudioFormat


@dataclass(slots=True)
class _ClearWorkItem:
    """Queue-clear work for the synchronous audio worker."""

    from_timestamp_us: int | None = None
    """Server timestamp to clear from, or None to clear all queued audio."""


@dataclass(slots=True)
class _SetVolumeWorkItem:
    """Software volume update work for the synchronous audio worker."""

    volume: int
    muted: bool


@dataclass(slots=True)
class _StopWorkItem:
    """Stop signal for the synchronous audio worker."""


@dataclass(slots=True)
class _CloseStreamWorkItem:
    """Close the audio stream and release the audio device on stream end."""


type _AudioWorkItem = (
    _ChunkWorkItem | _ClearWorkItem | _SetVolumeWorkItem | _StopWorkItem | _CloseStreamWorkItem
)


class _AudioSyncWorker:
    """Owns AudioPlayer + decode pipeline on a dedicated thread."""

    def __init__(
        self,
        *,
        audio_device: AudioDevice,
        use_software_volume: bool,
        volume: int,
        muted: bool,
    ) -> None:
        self._audio_device = audio_device
        self._use_software_volume = use_software_volume
        self._initial_volume = volume
        self._initial_muted = muted

        self._queue: queue.Queue[_AudioWorkItem] | None = None
        self._thread: threading.Thread | None = None

    def start(
        self,
        compute_play_time: Callable[[int], int],
        compute_server_time: Callable[[int], int],
        now_us: Callable[[], int] | None = None,
        is_clock_synced: Callable[[], bool] | None = None,
    ) -> None:
        """Start worker thread if needed."""
        if self._thread is not None and self._thread.is_alive():
            return

        self._now_us = now_us
        self._is_clock_synced = is_clock_synced
        self._queue = queue.Queue(maxsize=512)
        self._thread = threading.Thread(
            target=self._run,
            args=(compute_play_time, compute_server_time),
            name="sendspin-audio-worker",
            daemon=True,
        )
        self._thread.start()

    def is_running(self) -> bool:
        """Whether the worker thread is currently alive."""
        return self._thread is not None and self._thread.is_alive()

    def submit_chunk(
        self, server_timestamp_us: int, audio_data: bytes | bytearray, fmt: AudioFormat
    ) -> None:
        """Submit one incoming audio chunk for processing."""
        self._enqueue(_ChunkWorkItem(server_timestamp_us, audio_data, fmt))

    def clear(self, from_timestamp_us: int | None = None) -> None:
        """Clear queued audio on worker, all of it or only from a server timestamp on."""
        self._enqueue(_ClearWorkItem(from_timestamp_us))

    def close_stream(self) -> None:
        """Clear queued audio and close the stream to release the audio device."""
        self._enqueue(_CloseStreamWorkItem())

    def set_volume(self, volume: int, *, muted: bool) -> None:
        """Update software volume and forward to worker if enabled."""
        if self._use_software_volume:
            self._enqueue(_SetVolumeWorkItem(volume=volume, muted=muted))

    async def stop(self) -> None:
        """Stop worker thread and close queue resources."""
        queue_obj = self._queue
        thread = self._thread
        self._queue = None
        self._thread = None

        if queue_obj is None:
            return

        try:
            queue_obj.put_nowait(_StopWorkItem())
        except queue.Full:
            while True:
                try:
                    queue_obj.get_nowait()
                except queue.Empty:
                    break
            try:
                queue_obj.put_nowait(_StopWorkItem())
            except queue.Full:
                logger.warning("Failed to enqueue audio worker stop sentinel")

        if thread is not None and thread.is_alive():
            await asyncio.get_running_loop().run_in_executor(None, thread.join, 1.0)

    def _enqueue(self, item: _AudioWorkItem) -> None:
        """Best-effort enqueue to worker; drops on sustained overload."""
        queue_obj = self._queue
        if queue_obj is None:
            return
        try:
            queue_obj.put_nowait(item)
        except queue.Full:
            logger.warning("Audio worker queue full; dropping %s", type(item).__name__)

    def _run(
        self,
        compute_play_time: Callable[[int], int],
        compute_server_time: Callable[[int], int],
    ) -> None:
        """Worker thread main loop."""
        queue_obj = self._queue
        if queue_obj is None:
            return

        player = AudioPlayer(
            compute_play_time,
            compute_server_time,
            now_us=self._now_us,
            is_clock_synced=self._is_clock_synced,
        )
        current_format: AudioFormat | None = None
        flac_decoder: FlacDecoder | None = None
        software_volume = self._initial_volume
        software_muted = self._initial_muted
        # Chunks received while draining, processed before newer queue items.
        pending_chunks: collections.deque[_ChunkWorkItem] = collections.deque()

        if self._use_software_volume:
            player.set_volume(software_volume, muted=software_muted)

        while True:
            if pending_chunks:
                item: _AudioWorkItem = pending_chunks.popleft()
            else:
                try:
                    item = queue_obj.get()
                except Exception:
                    break

            item_type = type(item)

            if item_type is _StopWorkItem:
                break

            if item_type is _ClearWorkItem:
                self._clear(player, cast(_ClearWorkItem, item), pending_chunks)
                continue

            if item_type is _CloseStreamWorkItem:
                player.close_stream()
                current_format = None  # force set_format() when next track begins
                continue

            if item_type is _SetVolumeWorkItem:
                if self._use_software_volume:
                    volume_item = cast(_SetVolumeWorkItem, item)
                    software_volume = volume_item.volume
                    software_muted = volume_item.muted
                    player.set_volume(software_volume, muted=software_muted)
                continue

            chunk_item = cast(_ChunkWorkItem, item)
            fmt = chunk_item.fmt
            if current_format is None or current_format.pcm_format != fmt.pcm_format:
                # Format changed: drain old-format audio before switching
                # to prevent pitch shift from old PCM played at new sample rate.
                pending_chunks.appendleft(chunk_item)
                player.start_output()
                drained = player.is_drained()
                deadline = time.monotonic() + 60.0
                interrupted = False

                while not drained and time.monotonic() < deadline:
                    try:
                        drain_item = queue_obj.get(timeout=0.01)
                    except queue.Empty:
                        drained = player.is_drained()
                        continue

                    drain_type = type(drain_item)
                    if drain_type is _StopWorkItem:
                        player.stop()
                        return
                    if drain_type is _ClearWorkItem or drain_type is _CloseStreamWorkItem:
                        if drain_type is _CloseStreamWorkItem:
                            player.close_stream()
                            current_format = None
                            pending_chunks.clear()
                        else:
                            self._clear(player, cast(_ClearWorkItem, drain_item), pending_chunks)
                        if pending_chunks:
                            # A clear from a timestamp kept the chunk that changes the format.
                            continue
                        drained = True
                        interrupted = True
                        break
                    if drain_type is _SetVolumeWorkItem:
                        vol = cast(_SetVolumeWorkItem, drain_item)
                        software_volume = vol.volume
                        software_muted = vol.muted
                        player.set_volume(software_volume, muted=software_muted)
                        continue
                    pending_chunks.append(cast(_ChunkWorkItem, drain_item))
                    drained = player.is_drained()

                if not drained:
                    logger.warning("Drain timeout during format switch; forcing clear")
                    player.clear()

                if interrupted:
                    continue

                current_format = fmt
                flac_decoder = None
                player.set_format(fmt, device=self._audio_device)

                if self._use_software_volume:
                    player.set_volume(software_volume, muted=software_muted)
                continue

            if current_format != fmt:
                current_format = fmt
                flac_decoder = None

            payload = chunk_item.audio_data
            if fmt.codec == AudioCodec.FLAC:
                if flac_decoder is None:
                    flac_decoder = FlacDecoder(fmt)
                    pcm_format = fmt.pcm_format
                    logger.info(
                        "Initialized FLAC decoder for %dHz/%d-bit/%dch",
                        pcm_format.sample_rate,
                        pcm_format.bit_depth,
                        pcm_format.channels,
                    )
                payload = flac_decoder.decode(payload)
                if not payload:
                    continue

            player.submit(chunk_item.server_timestamp_us, payload)

        player.stop()

    @staticmethod
    def _clear(
        player: AudioPlayer,
        item: _ClearWorkItem,
        pending_chunks: collections.deque[_ChunkWorkItem],
    ) -> None:
        """Clear the audio queued in the player and the chunks held back by a format switch."""
        from_timestamp_us = item.from_timestamp_us
        if from_timestamp_us is None:
            player.clear()
            pending_chunks.clear()
            return
        player.clear_from(from_timestamp_us)
        while pending_chunks and pending_chunks[-1].server_timestamp_us >= from_timestamp_us:
            pending_chunks.pop()


class AudioStreamHandler:
    """Manages audio playback state and stream lifecycle.

    This handler connects to a SendspinClient and manages audio playback
    by listening for audio chunks, stream start/end events, and handling
    format changes. Supports PCM and FLAC codecs.

    When an external volume controller is provided, the handler routes volume
    changes to it and keeps the software player at full volume.
    """

    def __init__(
        self,
        audio_device: AudioDevice,
        *,
        volume: int = 100,
        muted: bool = False,
        on_event: Callable[[str], None] | None = None,
        on_format_change: Callable[[str | None, int, int, int], None] | None = None,
        on_volume_change: Callable[[int, bool], None] | None = None,
        volume_controller: VolumeController | None = None,
        max_volume: int = 100,
        keep_device_open: int | Literal["always"] = 0,
    ) -> None:
        """Initialize the audio stream handler.

        Args:
            audio_device: Audio device to use for playback.
            volume: Initial volume (0-100).
            muted: Initial muted state.
            on_event: Callback for stream lifecycle events ("start" or "stop").
            on_format_change: Callback for format changes (codec, sample_rate, bit_depth, channels).
            on_volume_change: Callback for volume changes.
            volume_controller: Optional external volume controller backend.
            max_volume: Output volume (1-100) that logical 100% maps to.
            keep_device_open: Seconds the audio device stays open after a stream ends, or "always".
        """
        self._max_volume = max_volume
        self._keep_device_open = keep_device_open
        self._device_close: asyncio.TimerHandle | None = None
        self._audio_device = audio_device
        self._volume = volume
        self._muted = muted
        self._on_event = on_event
        self._on_format_change = on_format_change
        self._on_volume_change = on_volume_change
        self._client: SendspinClient | None = None
        self._current_format: AudioFormat | None = None
        self._stream_active = False

        # Kept for compatibility; playback is managed by _AudioSyncWorker.
        self.audio_player: AudioPlayer | None = None

        self._audio_worker: _AudioSyncWorker | None = None
        self._client_unsubscribers: list[Callable[[], None]] = []

        self._volume_controller: VolumeController | None = volume_controller
        self._pending_external_volume: tuple[int, bool] | None = None
        self._external_volume_task: asyncio.Task[None] | None = None
        self._chunks_dropping = False

    @property
    def volume(self) -> int:
        """Current logical volume (what the server/user sees)."""
        return self._volume

    @property
    def muted(self) -> bool:
        """Current logical muted state (what the server/user sees)."""
        return self._muted

    def _to_output_volume(self, logical: int) -> int:
        """Scale a logical (server-facing) volume to the output volume."""
        return round(logical * self._max_volume / 100)

    def _to_logical_volume(self, output: int) -> int:
        """Scale an output volume back to the logical (server-facing) volume."""
        return min(100, round(output * 100 / self._max_volume))

    async def read_initial_volume(self) -> None:
        """Read the effective initial volume state.

        When an external volume backend is active, reads its output volume/mute
        state, and applies it in the background, capped at the maximum volume,
        when the backend can't read the device or the output is above the
        maximum. Otherwise the constructor values are used as-is.
        """
        if self._volume_controller is None:
            return

        output_volume, self._muted = await self._volume_controller.get_state()
        self._volume = self._to_logical_volume(output_volume)
        if not self._volume_controller.reads_device_state or output_volume > self._max_volume:
            self.set_volume(self._volume, muted=self._muted)

    async def start_volume_monitor(self) -> None:
        """Start external volume monitoring if applicable."""
        if self._volume_controller is not None:
            await self._volume_controller.start_monitoring(self._on_external_volume_change)

    @property
    def uses_external_volume_controller(self) -> bool:
        """Whether this handler is using an external volume controller."""
        return self._volume_controller is not None

    def set_volume(self, volume: int, *, muted: bool) -> None:
        """Set the volume and muted state.

        Routes to the external controller when active, otherwise forwards
        software volume updates to the sync audio worker. Notifies the server
        and fires the on_volume_change callback.

        Args:
            volume: Volume level (0-100).
            muted: Muted state.
        """
        if self._volume_controller is not None:
            self._pending_external_volume = (volume, muted)
            if self._external_volume_task is None or self._external_volume_task.done():
                self._external_volume_task = create_task(self._apply_external_volume())
            return

        if self._audio_worker is not None:
            self._audio_worker.set_volume(self._to_output_volume(volume), muted=muted)

        self._publish_volume_state(volume, muted)

    async def _apply_external_volume(self) -> None:
        """Apply the latest requested volume through the external controller, one at a time."""
        assert self._volume_controller is not None
        while self._pending_external_volume is not None:
            volume, muted = self._pending_external_volume
            self._pending_external_volume = None
            try:
                await self._volume_controller.set_state(self._to_output_volume(volume), muted=muted)
            except Exception:
                logger.exception("Failed to set external volume to %d", volume)
                continue
            self._publish_volume_state(volume, muted)

    def _on_external_volume_change(self, output_volume: int, muted: bool) -> None:
        """Handle an externally observed output volume change."""
        # Keep the current volume when the output matches it, since scaling back may round off.
        if output_volume == self._to_output_volume(self._volume):
            volume = self._volume
        else:
            volume = self._to_logical_volume(output_volume)
        self._publish_volume_state(volume, muted)

    def _publish_volume_state(self, volume: int, muted: bool) -> None:
        """Store and broadcast a new logical volume state if it changed."""
        if self._volume == volume and self._muted == muted:
            return

        self._volume = volume
        self._muted = muted
        self.send_player_volume()
        if self._on_volume_change is not None:
            self._on_volume_change(volume, muted)

    def send_player_volume(self) -> None:
        """Send current player volume/mute state to the server."""
        if self._client is not None and self._client.connected:
            create_task(
                self._client.send_player_state(
                    available=True,
                    volume=self._volume,
                    muted=self._muted,
                )
            )

    def attach_client(self, client: SendspinClient) -> None:
        """Attach to a SendspinClient and register listeners."""
        self.detach_client()
        self._client = client
        self._start_audio_worker(client)

        self._client_unsubscribers = [
            client.add_audio_chunk_listener(self._on_audio_chunk),
            client.add_stream_start_listener(self._on_stream_start),
            client.add_stream_end_listener(self._on_stream_end),
            client.add_stream_clear_listener(self._on_stream_clear),
        ]

    def detach_client(self) -> None:
        """Detach from the current client and unregister audio listeners."""
        for unsubscribe in self._client_unsubscribers:
            unsubscribe()
        self._client_unsubscribers = []
        self._client = None

    def _start_audio_worker(self, client: SendspinClient) -> None:
        """Start sync worker once during attach and fail fast if unavailable."""
        if self._audio_worker is None:
            self._audio_worker = _AudioSyncWorker(
                audio_device=self._audio_device,
                use_software_volume=not self.uses_external_volume_controller,
                volume=self._to_output_volume(self._volume),
                muted=self._muted,
            )

        self._audio_worker.start(
            client.compute_play_time,
            client.compute_server_time,
            client.now_us,
            client.is_time_synchronized,
        )
        if not self._audio_worker.is_running():
            raise RuntimeError("Audio worker failed to start")

    def _clear_audio_worker(self, from_timestamp_us: int | None = None) -> None:
        """Clear worker queue when worker is available, optionally only from a timestamp on."""
        worker = self._audio_worker
        if worker is not None and worker.is_running():
            worker.clear(from_timestamp_us)

    def _on_audio_chunk(
        self,
        server_timestamp_us: int,
        audio_data: bytes | bytearray,
        fmt: AudioFormat,
        send_ahead_us: int,
    ) -> None:
        """Handle incoming audio chunks by enqueueing them to the sync worker."""
        worker = self._audio_worker
        if worker is None or not worker.is_running():
            if not self._chunks_dropping:
                logger.debug("Audio chunks dropping: worker not running")
                self._chunks_dropping = True
            return
        self._chunks_dropping = False

        pcm_format = fmt.pcm_format
        if self._current_format != fmt:
            self._current_format = fmt
            if self._on_format_change is not None:
                self._on_format_change(
                    fmt.codec.value,
                    pcm_format.sample_rate,
                    pcm_format.bit_depth,
                    pcm_format.channels,
                )

        worker.submit_chunk(server_timestamp_us, audio_data, fmt)

    def _on_stream_start(self, message: StreamStartMessage) -> None:
        """Handle stream start by clearing stale audio chunks."""
        if message.payload.player is None:
            return
        assert self._client is not None, "Received stream start but client is not attached"
        if self._audio_worker is None or not self._audio_worker.is_running():
            self._audio_worker = None
            self._start_audio_worker(self._client)

        self._cancel_device_close()
        self._clear_audio_worker()

        if not self._stream_active:
            self._stream_active = True
            if self._on_event:
                self._on_event("start")

    def _on_stream_end(self, roles: list[str] | None) -> None:
        """Handle stream end by releasing the audio device, or holding it open."""
        if roles is not None and "player" not in roles:
            return

        worker = self._audio_worker
        if worker is not None and worker.is_running():
            self._cancel_device_close()
            if self._keep_device_open == 0:
                worker.close_stream()
            else:
                worker.clear()
                if self._keep_device_open != "always":
                    self._device_close = asyncio.get_running_loop().call_later(
                        self._keep_device_open, worker.close_stream
                    )

        if self._stream_active:
            self._stream_active = False
            if self._on_event:
                self._on_event("stop")

    def _cancel_device_close(self) -> None:
        if self._device_close is not None:
            self._device_close.cancel()
            self._device_close = None

    def _on_stream_clear(self, message: StreamClearMessage) -> None:
        """Handle stream clear by clearing audio queue (e.g., for seek operations).

        A clear with a timestamp only drops the audio from that server time on.
        """
        roles = message.payload.roles
        if roles is None or "player" in roles:
            self._clear_audio_worker(message.payload.from_timestamp)

    def clear_queue(self) -> None:
        """Clear the audio queue to prevent desync."""
        self._clear_audio_worker()

    async def handle_disconnect(self) -> None:
        """Reset connection-scoped audio state after a disconnect."""
        self._cancel_device_close()
        if self._stream_active:
            self._stream_active = False
            if self._on_event:
                self._on_event("stop")

        if self._audio_worker is not None:
            await self._audio_worker.stop()
            self._audio_worker = None

        self._current_format = None
        self.audio_player = None

    async def shutdown(self) -> None:
        """Stop audio worker, external volume monitoring, and clear resources."""
        self.detach_client()
        await self.handle_disconnect()

        if self._external_volume_task is not None:
            # Let a queued volume reach the controller, bounded for a stuck backend.
            await asyncio.wait({self._external_volume_task}, timeout=10)
        if self._volume_controller is not None:
            await self._volume_controller.stop_monitoring()
