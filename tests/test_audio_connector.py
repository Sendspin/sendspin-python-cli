from __future__ import annotations

import asyncio
import threading
import time
from types import SimpleNamespace

from aiosendspin.client import AudioFormat, PCMFormat
from aiosendspin.models.core import StreamClearMessage, StreamClearPayload
from aiosendspin.models.types import AudioCodec

import sendspin.audio_connector as audio_connector
from sendspin.audio_connector import AudioStreamHandler
from sendspin.settings import ClientSettings


class _FakeWorker:
    instances: list[_FakeWorker] = []

    def __init__(
        self,
        *,
        audio_device: object,
        use_software_volume: bool,
        volume: int,
        muted: bool,
    ) -> None:
        self.audio_device = audio_device
        self.use_software_volume = use_software_volume
        self.volume = volume
        self.muted = muted
        self.running = False
        self.cleared = False
        self.cleared_from: int | None = None
        self.stream_closed = False
        self.submitted: list[tuple[int, bytes | bytearray, object]] = []
        _FakeWorker.instances.append(self)

    def start(
        self,
        compute_play_time: object,
        compute_server_time: object,
        now_us: object | None = None,
        is_clock_synced: object | None = None,
    ) -> None:
        self.running = True
        self.compute_play_time = compute_play_time
        self.compute_server_time = compute_server_time
        self.now_us = now_us
        self.is_clock_synced = is_clock_synced

    def is_running(self) -> bool:
        return self.running

    def submit_chunk(
        self, server_timestamp_us: int, audio_data: bytes | bytearray, fmt: object
    ) -> None:
        self.submitted.append((server_timestamp_us, audio_data, fmt))

    def clear(self, from_timestamp_us: int | None = None) -> None:
        self.cleared = True
        self.cleared_from = from_timestamp_us

    def close_stream(self) -> None:
        self.stream_closed = True

    def set_volume(self, volume: int, *, muted: bool) -> None:
        self.volume = volume
        self.muted = muted

    async def stop(self) -> None:
        self.running = False


class _FakeClient:
    def __init__(self) -> None:
        self.connected = True
        self.audio_chunk_listeners: list[object] = []
        self.stream_start_listeners: list[object] = []
        self.stream_end_listeners: list[object] = []
        self.stream_clear_listeners: list[object] = []

    def compute_play_time(self, timestamp_us: int) -> int:
        return timestamp_us

    def compute_server_time(self, timestamp_us: int) -> int:
        return timestamp_us

    def now_us(self) -> int:
        return 0

    def is_time_synchronized(self) -> bool:
        return True

    async def send_player_state(self, **_: object) -> None:
        return

    def add_audio_chunk_listener(self, callback: object):
        return self._add_listener(self.audio_chunk_listeners, callback)

    def add_stream_start_listener(self, callback: object):
        return self._add_listener(self.stream_start_listeners, callback)

    def add_stream_end_listener(self, callback: object):
        return self._add_listener(self.stream_end_listeners, callback)

    def add_stream_clear_listener(self, callback: object):
        return self._add_listener(self.stream_clear_listeners, callback)

    @staticmethod
    def _add_listener(callbacks: list[object], callback: object):
        callbacks.append(callback)

        def unsubscribe() -> None:
            callbacks.remove(callback)

        return unsubscribe


class _FakeHookController:
    reads_device_state = False

    def __init__(self, settings: ClientSettings) -> None:
        self.settings = settings
        self.calls: list[tuple[int, bool]] = []

    async def set_state(self, volume: int, *, muted: bool) -> None:
        self.calls.append((volume, muted))

    async def get_state(self) -> tuple[int, bool]:
        return self.settings.player_volume, self.settings.player_muted

    async def start_monitoring(self, callback: object) -> None:
        self.callback = callback

    async def stop_monitoring(self) -> None:
        return


def _make_format() -> SimpleNamespace:
    return SimpleNamespace(
        codec=SimpleNamespace(value="pcm"),
        pcm_format=SimpleNamespace(sample_rate=48_000, bit_depth=16, channels=2),
    )


def test_audio_worker_restarts_on_stream_start_after_disconnect(monkeypatch) -> None:
    monkeypatch.setattr(audio_connector, "_AudioSyncWorker", _FakeWorker)
    _FakeWorker.instances.clear()

    async def exercise() -> None:
        handler = AudioStreamHandler(
            audio_device=SimpleNamespace(index=0, name="Fake Device"),
            volume=10,
            muted=False,
        )
        client = _FakeClient()
        handler.attach_client(client)
        handler.set_volume(37, muted=True)
        await asyncio.sleep(0)

        await handler.handle_disconnect()
        assert len(_FakeWorker.instances) == 1
        assert not _FakeWorker.instances[0].running

        fmt = _make_format()
        # Simulate a player stream/start message (payload.player must be set)
        stream_start = SimpleNamespace(
            payload=SimpleNamespace(player=SimpleNamespace(), visualizer=None)
        )
        handler._on_stream_start(stream_start)

        assert len(_FakeWorker.instances) == 2
        restarted_worker = _FakeWorker.instances[1]
        assert restarted_worker.running
        assert restarted_worker.volume == 37
        assert restarted_worker.muted is True

        handler._on_audio_chunk(123_456, b"payload", fmt, 0)

        assert restarted_worker.submitted == [(123_456, b"payload", fmt)]

    asyncio.run(exercise())


def test_visualizer_stream_start_does_not_clear_audio_worker(monkeypatch) -> None:
    """A visualizer-only stream/start must not touch the audio worker."""
    monkeypatch.setattr(audio_connector, "_AudioSyncWorker", _FakeWorker)
    _FakeWorker.instances.clear()

    async def exercise() -> None:
        handler = AudioStreamHandler(
            audio_device=SimpleNamespace(index=0, name="Fake Device"),
            volume=10,
            muted=False,
        )
        client = _FakeClient()
        handler.attach_client(client)
        await asyncio.sleep(0)

        assert len(_FakeWorker.instances) == 1
        worker = _FakeWorker.instances[0]
        assert worker.running

        # Send a visualizer-only stream/start (no player payload)
        vis_stream_start = SimpleNamespace(
            payload=SimpleNamespace(player=None, visualizer=SimpleNamespace())
        )
        handler._on_stream_start(vis_stream_start)

        # Worker should be untouched — still the same one, still running
        assert len(_FakeWorker.instances) == 1
        assert worker.running

    asyncio.run(exercise())


def test_stream_clear_only_clears_audio_when_it_names_the_player(monkeypatch) -> None:
    monkeypatch.setattr(audio_connector, "_AudioSyncWorker", _FakeWorker)
    _FakeWorker.instances.clear()

    handler = AudioStreamHandler(audio_device=SimpleNamespace(index=0, name="Fake Device"))
    client = _FakeClient()
    handler.attach_client(client)
    on_clear = client.stream_clear_listeners[0]

    on_clear(StreamClearMessage(StreamClearPayload(roles=["visualizer"])))
    assert _FakeWorker.instances[0].cleared is False
    on_clear(StreamClearMessage(StreamClearPayload(roles=["player"])))
    assert _FakeWorker.instances[0].cleared is True


def test_stream_clear_passes_its_timestamp_to_the_audio_worker(monkeypatch) -> None:
    monkeypatch.setattr(audio_connector, "_AudioSyncWorker", _FakeWorker)
    _FakeWorker.instances.clear()

    handler = AudioStreamHandler(audio_device=SimpleNamespace(index=0, name="Fake Device"))
    client = _FakeClient()
    handler.attach_client(client)
    on_clear = client.stream_clear_listeners[0]

    on_clear(StreamClearMessage(StreamClearPayload(roles=["visualizer"], from_timestamp=5_000)))
    assert _FakeWorker.instances[0].cleared is False
    on_clear(StreamClearMessage(StreamClearPayload(from_timestamp=5_000)))
    assert _FakeWorker.instances[0].cleared_from == 5_000


def test_attach_client_replaces_previous_client_listeners(monkeypatch) -> None:
    monkeypatch.setattr(audio_connector, "_AudioSyncWorker", _FakeWorker)
    _FakeWorker.instances.clear()

    handler = AudioStreamHandler(
        audio_device=SimpleNamespace(index=0, name="Fake Device"),
        volume=10,
        muted=False,
    )
    first_client = _FakeClient()
    second_client = _FakeClient()

    handler.attach_client(first_client)
    assert len(first_client.audio_chunk_listeners) == 1
    assert len(first_client.stream_start_listeners) == 1
    assert len(first_client.stream_end_listeners) == 1
    assert len(first_client.stream_clear_listeners) == 1

    handler.attach_client(second_client)

    assert first_client.audio_chunk_listeners == []
    assert first_client.stream_start_listeners == []
    assert first_client.stream_end_listeners == []
    assert first_client.stream_clear_listeners == []
    assert len(second_client.audio_chunk_listeners) == 1
    assert len(second_client.stream_start_listeners) == 1
    assert len(second_client.stream_end_listeners) == 1
    assert len(second_client.stream_clear_listeners) == 1


def test_external_volume_controller_updates_logical_volume(tmp_path) -> None:
    async def exercise() -> None:
        settings = ClientSettings(
            _settings_file=tmp_path / "settings.json",
            player_volume=22,
            player_muted=True,
        )
        changes: list[tuple[int, bool]] = []
        controller = _FakeHookController(settings)
        handler = AudioStreamHandler(
            audio_device=SimpleNamespace(index=0, name="Fake Device"),
            volume=10,
            muted=False,
            on_volume_change=lambda volume, muted: changes.append((volume, muted)),
            volume_controller=controller,
        )

        await handler.read_initial_volume()
        assert handler.volume == 22
        assert handler.muted is True
        assert handler.uses_external_volume_controller is True

        handler.set_volume(41, muted=False)
        await asyncio.sleep(0)

        assert controller.calls == [(22, True), (41, False)]
        assert handler.volume == 41
        assert handler.muted is False
        assert changes == [(41, False)]

    asyncio.run(exercise())


class _ScaledController:
    reads_device_state = True

    def __init__(self, volume: int = 0, muted: bool = False) -> None:
        self.state = (volume, muted)
        self.calls: list[tuple[int, bool]] = []
        self.callback: object = None

    async def set_state(self, volume: int, *, muted: bool) -> None:
        self.calls.append((volume, muted))
        self.state = (volume, muted)

    async def get_state(self) -> tuple[int, bool]:
        return self.state

    async def start_monitoring(self, callback: object) -> None:
        self.callback = callback

    async def stop_monitoring(self) -> None:
        return


def _device() -> SimpleNamespace:
    return SimpleNamespace(index=0, name="Fake Device")


def test_software_volume_is_scaled_by_max_volume(monkeypatch) -> None:
    monkeypatch.setattr(audio_connector, "_AudioSyncWorker", _FakeWorker)
    _FakeWorker.instances.clear()

    async def exercise() -> None:
        changes: list[tuple[int, bool]] = []
        handler = AudioStreamHandler(
            audio_device=_device(),
            volume=50,
            max_volume=60,
            on_volume_change=lambda v, m: changes.append((v, m)),
        )
        handler.attach_client(_FakeClient())
        worker = _FakeWorker.instances[0]

        # Initial worker volume is scaled; server-visible volume is not.
        assert worker.volume == 30
        assert handler.volume == 50

        handler.set_volume(100, muted=False)
        assert worker.volume == 60
        assert handler.volume == 100
        assert changes == [(100, False)]

        handler.set_volume(0, muted=True)
        assert worker.volume == 0
        assert handler.volume == 0

    asyncio.run(exercise())


def test_external_controller_set_and_readback_are_scaled() -> None:
    async def exercise() -> None:
        controller = _ScaledController(volume=30)
        changes: list[tuple[int, bool]] = []
        handler = AudioStreamHandler(
            audio_device=_device(),
            max_volume=60,
            on_volume_change=lambda v, m: changes.append((v, m)),
            volume_controller=controller,
        )

        # Output 30 at max 60 is logical 50.
        await handler.read_initial_volume()
        assert handler.volume == 50

        # Logical command is scaled down for the output; logical state stays as sent.
        handler.set_volume(100, muted=False)
        await asyncio.sleep(0)
        assert controller.calls == [(60, False)]
        assert handler.volume == 100

        handler.set_volume(50, muted=True)
        await asyncio.sleep(0)
        assert controller.calls[-1] == (30, True)
        assert handler.volume == 50
        assert handler.muted is True

        # The controller reporting back our own change keeps the volume the server set.
        await handler.start_volume_monitor()
        handler.set_volume(51, muted=False)
        await asyncio.sleep(0)
        assert controller.calls[-1] == (31, False)
        controller.callback(31, False)  # type: ignore[operator]
        assert handler.volume == 51
        assert changes[-1] == (51, False)

        # External output change is scaled back up to logical volume.
        controller.callback(15, False)  # type: ignore[operator]
        assert handler.volume == 25
        assert handler.muted is False
        assert changes[-1] == (25, False)

    asyncio.run(exercise())


def test_max_volume_boundary_values() -> None:
    async def exercise() -> None:
        # Output above the maximum is clamped on startup and reported as logical 100.
        controller = _ScaledController(volume=90)
        handler = AudioStreamHandler(
            audio_device=_device(), max_volume=60, volume_controller=controller
        )
        await handler.read_initial_volume()
        await asyncio.sleep(0)
        assert controller.calls == [(60, False)]
        assert handler.volume == 100

        # Output above the maximum is never reported above 100.
        await handler.start_volume_monitor()
        controller.callback(100, False)  # type: ignore[operator]
        assert handler.volume == 100

    asyncio.run(exercise())


def test_startup_does_not_write_controller_that_reads_device_state(tmp_path) -> None:
    class _DeviceController(_FakeHookController):
        reads_device_state = True

    async def exercise() -> None:
        settings = ClientSettings(_settings_file=tmp_path / "settings.json", player_volume=22)
        controller = _DeviceController(settings)
        handler = AudioStreamHandler(
            audio_device=SimpleNamespace(index=0, name="Fake Device"),
            volume_controller=controller,
        )

        await handler.read_initial_volume()
        await asyncio.sleep(0)

        assert controller.calls == []

    asyncio.run(exercise())


def test_stream_end_closes_stream_not_just_clears(monkeypatch) -> None:
    """stream_end must fully close the stream (release the device), not just clear."""
    monkeypatch.setattr(audio_connector, "_AudioSyncWorker", _FakeWorker)
    _FakeWorker.instances.clear()

    handler = AudioStreamHandler(
        audio_device=SimpleNamespace(index=0, name="Fake Device"),
        volume=10,
        muted=False,
    )
    client = _FakeClient()
    handler.attach_client(client)

    worker = _FakeWorker.instances[0]
    assert not worker.stream_closed

    handler._on_stream_end(None)

    assert worker.stream_closed, "_on_stream_end must call close_stream(), not just clear()"
    assert not worker.cleared, "_on_stream_end must not call clear() separately"


def _attach_holding_handler(keep_device_open: int | str) -> tuple[AudioStreamHandler, _FakeWorker]:
    _FakeWorker.instances.clear()
    handler = AudioStreamHandler(
        audio_device=SimpleNamespace(index=0, name="Fake Device"),
        keep_device_open=keep_device_open,
    )
    handler.attach_client(_FakeClient())
    return handler, _FakeWorker.instances[0]


def test_stream_start_during_hold_keeps_device_open(monkeypatch) -> None:
    monkeypatch.setattr(audio_connector, "_AudioSyncWorker", _FakeWorker)

    async def exercise() -> None:
        handler, worker = _attach_holding_handler(1)
        handler._on_stream_end(None)
        assert worker.cleared

        handler._on_stream_start(
            SimpleNamespace(payload=SimpleNamespace(player=SimpleNamespace(), visualizer=None))
        )
        await asyncio.sleep(1.1)

        assert not worker.stream_closed

    asyncio.run(exercise())


def test_hold_closes_device_when_it_runs_out(monkeypatch) -> None:
    monkeypatch.setattr(audio_connector, "_AudioSyncWorker", _FakeWorker)

    async def exercise() -> None:
        handler, worker = _attach_holding_handler(1)
        handler._on_stream_end(None)
        assert not worker.stream_closed

        await asyncio.sleep(1.1)

        assert worker.stream_closed

    asyncio.run(exercise())


def test_always_hold_never_closes_device(monkeypatch) -> None:
    monkeypatch.setattr(audio_connector, "_AudioSyncWorker", _FakeWorker)

    async def exercise() -> None:
        handler, worker = _attach_holding_handler("always")
        handler._on_stream_end(None)

        assert worker.cleared
        assert not worker.stream_closed
        assert handler._device_close is None

    asyncio.run(exercise())


def test_external_volume_changes_apply_in_order_with_latest_last(tmp_path) -> None:
    class _SlowFirstController(_FakeHookController):
        def __init__(self, settings: ClientSettings) -> None:
            super().__init__(settings)
            self.release_first = asyncio.Event()
            self.applied: list[int] = []

        async def set_state(self, volume: int, *, muted: bool) -> None:
            self.calls.append((volume, muted))
            if len(self.calls) == 1:
                await self.release_first.wait()
            self.applied.append(volume)

    async def exercise() -> None:
        settings = ClientSettings(_settings_file=tmp_path / "settings.json")
        controller = _SlowFirstController(settings)
        handler = AudioStreamHandler(
            audio_device=SimpleNamespace(index=0, name="Fake Device"),
            volume_controller=controller,
        )

        handler.set_volume(30, muted=False)
        handler.set_volume(40, muted=False)
        handler.set_volume(50, muted=False)
        controller.release_first.set()
        await handler._external_volume_task

        assert controller.applied == [30, 50]
        assert handler.volume == 50

    asyncio.run(exercise())


def test_failed_external_volume_change_still_applies_newer_value(tmp_path) -> None:
    class _FailFirstController(_FakeHookController):
        def __init__(self, settings: ClientSettings) -> None:
            super().__init__(settings)
            self.release_first = asyncio.Event()

        async def set_state(self, volume: int, *, muted: bool) -> None:
            self.calls.append((volume, muted))
            if len(self.calls) == 1:
                await self.release_first.wait()
                raise RuntimeError("hook failed")

    async def exercise() -> None:
        settings = ClientSettings(_settings_file=tmp_path / "settings.json")
        controller = _FailFirstController(settings)
        handler = AudioStreamHandler(
            audio_device=SimpleNamespace(index=0, name="Fake Device"),
            volume_controller=controller,
        )

        handler.set_volume(30, muted=False)
        handler.set_volume(40, muted=False)
        controller.release_first.set()
        await handler._external_volume_task

        assert controller.calls == [(30, False), (40, False)]
        assert handler.volume == 40

    asyncio.run(exercise())


def test_shutdown_applies_queued_external_volume(tmp_path) -> None:
    class _SlowFirstController(_FakeHookController):
        def __init__(self, settings: ClientSettings) -> None:
            super().__init__(settings)
            self.release_first = asyncio.Event()

        async def set_state(self, volume: int, *, muted: bool) -> None:
            self.calls.append((volume, muted))
            if len(self.calls) == 1:
                await self.release_first.wait()

    async def exercise() -> None:
        settings = ClientSettings(_settings_file=tmp_path / "settings.json")
        controller = _SlowFirstController(settings)
        handler = AudioStreamHandler(
            audio_device=SimpleNamespace(index=0, name="Fake Device"),
            volume_controller=controller,
        )

        handler.set_volume(30, muted=False)
        handler.set_volume(40, muted=False)
        asyncio.get_running_loop().call_later(0.05, controller.release_first.set)
        await handler.shutdown()

        assert controller.calls == [(30, False), (40, False)]

    asyncio.run(exercise())


class _FakePlayer:
    """Records format switches and submits, and drains only once allowed."""

    def __init__(self, *_: object, **__: object) -> None:
        self.events: list[tuple[str, object]] = []
        self.queued = 0
        self.started = False
        self.requires_start = True
        self.drain_allowed = threading.Event()
        self.drain_allowed.set()
        _FakePlayer.instance = self

    def set_volume(self, volume: int, *, muted: bool) -> None:
        return

    def set_format(self, fmt: object, device: object) -> None:
        self.events.append(("format", fmt))
        self.queued = 0
        self.started = False

    def submit(self, server_timestamp_us: int, payload: bytes) -> None:
        self.events.append(("submit", server_timestamp_us))
        self.queued += 1

    def start_output(self) -> None:
        self.started = self.queued > 0

    def is_drained(self) -> bool:
        if self.queued == 0:
            return True
        return (self.started or not self.requires_start) and self.drain_allowed.is_set()

    def clear(self) -> None:
        self.queued = 0

    def clear_from(self, server_timestamp_us: int) -> None:
        self.events.append(("clear_from", server_timestamp_us))

    def stop(self) -> None:
        return


def _pcm(sample_rate: int, codec: AudioCodec = AudioCodec.PCM) -> AudioFormat:
    return AudioFormat(codec, PCMFormat(sample_rate, 2, 16))


def _run_worker(
    monkeypatch,
    chunks: list[tuple[int, AudioFormat] | int | None],
    expected_events: int,
    setup=None,
) -> list[tuple[str, object]]:
    """Run chunks through the worker, clearing all audio at a None and from a bare timestamp on."""
    monkeypatch.setattr(audio_connector, "AudioPlayer", _FakePlayer)
    worker = audio_connector._AudioSyncWorker(
        audio_device=SimpleNamespace(device_id=None),
        use_software_volume=False,
        volume=100,
        muted=False,
    )
    worker.start(lambda ts: ts, lambda ts: ts)
    deadline = time.monotonic() + 2.0
    while not hasattr(_FakePlayer, "instance") and time.monotonic() < deadline:
        time.sleep(0.001)
    player = _FakePlayer.instance
    if setup is not None:
        setup(player)
    for chunk in chunks:
        if chunk is None or isinstance(chunk, int):
            while not worker._queue.empty() and time.monotonic() < deadline:
                time.sleep(0.001)
            if chunk is None:
                worker.clear()
            else:
                worker.clear(chunk)
            continue
        timestamp, fmt = chunk
        worker.submit_chunk(timestamp, b"\x00" * 4, fmt)
    if not player.drain_allowed.is_set():
        # The queue empties once the drain has moved the last chunk to its pending list.
        while not worker._queue.empty() and time.monotonic() < deadline:
            time.sleep(0.001)
        player.drain_allowed.set()
    while len(player.events) < expected_events and time.monotonic() < deadline:
        time.sleep(0.001)
    asyncio.run(worker.stop())
    del _FakePlayer.instance
    return player.events


def test_format_change_before_stream_start_plays_old_audio_out(monkeypatch) -> None:
    events = _run_worker(monkeypatch, [(1, _pcm(44_100)), (2, _pcm(96_000))], 4)

    assert events == [
        ("format", _pcm(44_100)),
        ("submit", 1),
        ("format", _pcm(96_000)),
        ("submit", 2),
    ]


def test_second_format_change_during_drain_uses_its_own_format(monkeypatch) -> None:
    def hold_drain(player: _FakePlayer) -> None:
        player.requires_start = False
        player.drain_allowed.clear()

    chunks = [(1, _pcm(44_100)), (2, _pcm(96_000)), (3, _pcm(48_000))]
    events = _run_worker(monkeypatch, chunks, 6, setup=hold_drain)

    assert events == [
        ("format", _pcm(44_100)),
        ("submit", 1),
        ("format", _pcm(96_000)),
        ("submit", 2),
        ("format", _pcm(48_000)),
        ("submit", 3),
    ]


def test_clear_during_drain_keeps_the_old_format(monkeypatch) -> None:
    def hold_drain(player: _FakePlayer) -> None:
        player.requires_start = False
        player.drain_allowed.clear()

    chunks = [(1, _pcm(44_100)), (2, _pcm(96_000)), None, (3, _pcm(44_100))]
    events = _run_worker(monkeypatch, chunks, 3, setup=hold_drain)

    assert events == [("format", _pcm(44_100)), ("submit", 1), ("submit", 3)]


def test_timestamped_clear_cuts_the_audio_of_the_player(monkeypatch) -> None:
    chunks = [(1, _pcm(44_100)), (2, _pcm(44_100)), 2, (2, _pcm(44_100))]
    events = _run_worker(monkeypatch, chunks, 5)

    assert events == [
        ("format", _pcm(44_100)),
        ("submit", 1),
        ("submit", 2),
        ("clear_from", 2),
        ("submit", 2),
    ]


def test_timestamped_clear_during_drain_keeps_the_chunks_before_it(monkeypatch) -> None:
    def hold_drain(player: _FakePlayer) -> None:
        player.requires_start = False
        player.drain_allowed.clear()

    chunks = [(1, _pcm(44_100)), (2, _pcm(96_000)), (3, _pcm(96_000)), 3, (4, _pcm(96_000))]
    events = _run_worker(monkeypatch, chunks, 6, setup=hold_drain)

    assert events == [
        ("format", _pcm(44_100)),
        ("submit", 1),
        ("clear_from", 3),
        ("format", _pcm(96_000)),
        ("submit", 2),
        ("submit", 4),
    ]


def test_timestamped_clear_during_drain_drops_a_cleared_format_change(monkeypatch) -> None:
    def hold_drain(player: _FakePlayer) -> None:
        player.requires_start = False
        player.drain_allowed.clear()

    chunks = [(1, _pcm(44_100)), (2, _pcm(96_000)), 2, (2, _pcm(44_100))]
    events = _run_worker(monkeypatch, chunks, 4, setup=hold_drain)

    assert events == [
        ("format", _pcm(44_100)),
        ("submit", 1),
        ("clear_from", 2),
        ("submit", 2),
    ]


def test_codec_only_change_keeps_stream_open(monkeypatch) -> None:
    decoded: list[bytes] = []

    class _FakeDecoder:
        def __init__(self, fmt: AudioFormat) -> None:
            return

        def decode(self, payload: bytes) -> bytes:
            decoded.append(payload)
            return payload

    monkeypatch.setattr(audio_connector, "FlacDecoder", _FakeDecoder)
    chunks = [(1, _pcm(48_000)), (2, _pcm(48_000, AudioCodec.FLAC))]
    events = _run_worker(monkeypatch, chunks, 3)

    assert events == [("format", _pcm(48_000)), ("submit", 1), ("submit", 2)]
    assert len(decoded) == 1
