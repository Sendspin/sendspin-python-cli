"""Daemon mode for running a Sendspin client without UI."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import signal
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from aiosendspin.client import PairingSupport, SendspinClient
from aiosendspin.models.artwork import ArtworkChannel, ArtworkStatePayload
from aiosendspin.models.core import ServerCommandPayload
from aiosendspin.models.player import ClientHelloPlayerSupport, SupportedAudioFormat
from aiosendspin.models.types import (
    ArtworkSource,
    PairAbortReason,
    PictureFormat,
    PlayerCommand,
    Roles,
)

from sendspin.audio_devices import (
    AudioDevice,
    detect_supported_audio_formats,
    warn_if_no_required_format,
)
from sendspin.audio_connector import AudioStreamHandler
from sendspin.connections import ClientConnections
from sendspin.hooks import run_hook
from sendspin.mpris import load_mpris
from sendspin.settings import ClientSettings
from sendspin.utils import create_task, get_device_info

if TYPE_CHECKING:
    from aiosendspin.noise import ClientPairingStore, Identity
    from aiosendspin_mpris import SendspinMpris

    from sendspin.volume_controller import VolumeController

logger = logging.getLogger(__name__)


@dataclass
class DaemonArgs:
    """Configuration for the Sendspin daemon."""

    audio_device: AudioDevice
    identity: Identity
    pairing_store: ClientPairingStore
    client_name: str
    settings: ClientSettings
    url: str | None = None
    output_delay_ms: float | None = None
    listen_port: int = 8928
    use_mpris: bool = True
    preferred_format: SupportedAudioFormat | None = None
    force_preferred_format: bool = False
    volume_controller: VolumeController | None = None
    max_volume: int = 100
    keep_device_open: int | Literal["always"] = 0
    hook_start: str | None = None
    hook_stop: str | None = None
    manufacturer: str | None = None
    product_name: str | None = None
    interface: str | None = None


class SendspinDaemon:
    """Sendspin daemon - headless audio player mode.

    When a URL is provided, the daemon connects to that server (client-initiated).
    When no URL is provided, the daemon listens for incoming server connections
    and advertises itself via mDNS (server-initiated connections).
    """

    def __init__(self, args: DaemonArgs) -> None:
        """Initialize the daemon."""
        self._args = args
        self._client: SendspinClient | None = None
        self._audio_handler: AudioStreamHandler | None = None
        self._settings = args.settings
        self._mpris: SendspinMpris | None = None
        # Currently-applied output delay in milliseconds, mirroring
        # `SendspinClient.output_delay_ms`. Tracked separately from settings
        # because CLI overrides aren't persisted to settings, so
        # `settings.output_delay_ms` can lag the value actually given to the client.
        self._output_delay_ms: float = 0.0
        self._server_url: str | None = None

    def _create_client(self) -> SendspinClient:
        """Create a new SendspinClient instance."""
        assert self._audio_handler is not None
        client_roles = [Roles.PLAYER]
        artwork_state: ArtworkStatePayload | None = None
        if self._args.use_mpris and load_mpris() is not None:
            client_roles.extend([Roles.METADATA, Roles.CONTROLLER, Roles.ARTWORK])
            # aiosendspin-mpris exposes artwork channel 0 as mpris:artUrl
            artwork_state = ArtworkStatePayload(
                channels=[
                    ArtworkChannel(
                        source=ArtworkSource.ALBUM,
                        format=PictureFormat.JPEG,
                        width=512,
                        height=512,
                    ),
                ]
            )

        supported_formats = detect_supported_audio_formats(self._args.audio_device)
        if self._args.preferred_format is not None and self._args.force_preferred_format:
            supported_formats = [self._args.preferred_format]
        elif self._args.preferred_format is not None:
            supported_formats = [f for f in supported_formats if f != self._args.preferred_format]
            supported_formats.insert(0, self._args.preferred_format)
        warn_if_no_required_format(supported_formats)

        return SendspinClient(
            identity=self._args.identity,
            client_name=self._args.client_name,
            roles=client_roles,
            pairing_store=self._args.pairing_store,
            pairing_support=self._build_pairing_support(),
            device_info=get_device_info(
                manufacturer=self._args.manufacturer,
                product_name=self._args.product_name,
            ),
            player_support=ClientHelloPlayerSupport(
                supported_formats=supported_formats,
                buffer_capacity=32_000_000,
            ),
            output_delay_ms=self._output_delay_ms,
            state_supported_commands=[
                PlayerCommand.VOLUME,
                PlayerCommand.MUTE,
                PlayerCommand.SET_OUTPUT_DELAY,
            ],
            initial_volume=self._audio_handler.volume,
            initial_muted=self._audio_handler.muted,
            artwork_state=artwork_state,
        )

    def _build_pairing_support(self) -> PairingSupport:
        """Build pairing-code out-channels for headless (log-based) display."""
        return PairingSupport(
            pairing_code_display=self._show_pairing_code,
            offer_static_pairing_code=True,
        )

    async def _show_pairing_code(self, pairing_code: str | None, *, grouped: str | None) -> None:
        """Log (or clear) the derived dynamic pairing code."""
        if grouped is not None:
            logger.info("Pairing required: enter pairing code %s on the server.", grouped)

    def _handle_pairing_abort(self, reason: PairAbortReason) -> None:
        """Log a non-closing pairing abort (e.g. a mismatched code)."""
        logger.warning("Pairing failed: %s", reason.value)

    async def run(self) -> int:
        """Run the daemon."""
        logger.info("Starting Sendspin daemon: %s", self._args.identity.peer_id)
        loop = asyncio.get_running_loop()

        # Store reference to current task so it can be cancelled on shutdown
        main_task = asyncio.current_task()
        assert main_task is not None

        def signal_handler() -> None:
            logger.debug("Received interrupt signal, shutting down...")
            main_task.cancel()

        # Register signal handlers
        with contextlib.suppress(NotImplementedError):
            loop.add_signal_handler(signal.SIGINT, signal_handler)
            loop.add_signal_handler(signal.SIGTERM, signal_handler)

        # CLI arg overrides settings for output delay
        delay = (
            self._args.output_delay_ms
            if self._args.output_delay_ms is not None
            else self._settings.output_delay_ms
        )
        self._output_delay_ms = max(0.0, min(5000.0, delay))

        self._audio_handler = AudioStreamHandler(
            audio_device=self._args.audio_device,
            volume=self._settings.player_volume,
            muted=self._settings.player_muted,
            on_event=self._on_stream_event,
            on_format_change=self._handle_format_change,
            on_volume_change=self._on_volume_change,
            volume_controller=self._args.volume_controller,
            max_volume=self._args.max_volume,
            keep_device_open=self._args.keep_device_open,
        )
        await self._audio_handler.read_initial_volume()
        await self._audio_handler.start_volume_monitor()

        try:
            if self._args.url is not None:
                # Client-initiated connection mode
                await self._run_client_initiated()
            else:
                # Server-initiated connection mode (listen for incoming connections)
                await self._run_server_initiated()
        except asyncio.CancelledError:
            logger.debug("Daemon cancelled")
        finally:
            if self._mpris is not None:
                self._mpris.stop()
                self._mpris = None
            if self._audio_handler is not None:
                await self._audio_handler.shutdown()
            if self._client is not None:
                await self._client.disconnect()
                self._client = None
            if self._settings:
                await self._settings.flush()
            logger.info("Daemon stopped")

        return 0

    def _on_volume_change(self, volume: int, muted: bool) -> None:
        """Handle volume changes from any source (server command, external, etc.)."""
        assert self._settings is not None
        assert self._audio_handler is not None

        if not self._audio_handler.uses_external_volume_controller:
            self._settings.update(player_volume=volume, player_muted=muted)

    async def _run_client_initiated(self) -> None:
        """Run in client-initiated mode, connecting to a specific URL."""
        assert self._args.url is not None
        assert self._audio_handler is not None
        client = self._create_client()
        self._server_url = self._args.url
        self._attach_client(client)
        await ClientConnections(client, self._handle_disconnect).dial(self._args.url)

    async def _run_server_initiated(self) -> None:
        """Run in server-initiated mode, listening for incoming connections."""
        await self._seed_last_playback_server()
        client = self._create_client()
        self._attach_client(client)
        await ClientConnections(client, self._handle_disconnect).listen(
            port=self._args.listen_port,
            client_name=self._args.client_name,
            host=self._args.interface if self._args.interface is not None else "0.0.0.0",
        )

    def _attach_client(self, client: SendspinClient) -> None:
        """Attach listeners, audio handler, and MPRIS to a client."""
        assert self._audio_handler is not None
        self._client = client
        self._audio_handler.attach_client(client)
        client.add_server_command_listener(self._handle_server_command)
        client.add_pairing_abort_listener(self._handle_pairing_abort)
        if self._args.use_mpris and (mpris := load_mpris()) is not None:
            self._mpris = mpris(client)
            self._mpris.start()

    async def _handle_disconnect(self) -> None:
        """Reset audio state after a connection drop."""
        if self._audio_handler is not None:
            await self._audio_handler.handle_disconnect()

    async def _seed_last_playback_server(self) -> None:
        """Carry the last-playback server over from settings into the pairing store.

        Before aiosendspin 10 the daemon tracked it in settings; the client now keeps it
        in the pairing store, where admission reads it to break ties between idle servers.
        """
        legacy = self._settings.last_played_server_id
        store = self._args.pairing_store
        if legacy is not None and await store.get_last_playback_server_id() is None:
            await store.set_last_playback_server_id(legacy)

    def _handle_server_command(self, payload: ServerCommandPayload) -> None:
        """Handle server commands for player volume/mute control."""
        if payload.player is None or self._settings is None:
            return

        assert self._audio_handler is not None
        player_cmd = payload.player

        if player_cmd.command == PlayerCommand.VOLUME and player_cmd.volume is not None:
            self._audio_handler.set_volume(player_cmd.volume, muted=self._audio_handler.muted)
            logger.info("Server set player volume: %d%%", player_cmd.volume)
        elif player_cmd.command == PlayerCommand.MUTE and player_cmd.mute is not None:
            self._audio_handler.set_volume(self._audio_handler.volume, muted=player_cmd.mute)
            logger.info("Server %s player", "muted" if player_cmd.mute else "unmuted")
        elif (
            player_cmd.command == PlayerCommand.SET_OUTPUT_DELAY
            and player_cmd.output_delay_ms is not None
        ):
            assert self._client is not None
            new_delay_ms = self._client.output_delay_ms
            self._output_delay_ms = new_delay_ms
            self._settings.update(output_delay_ms=new_delay_ms)
            logger.info("Server set delay: %dms", player_cmd.output_delay_ms)

    def _handle_format_change(
        self, codec: str | None, sample_rate: int, bit_depth: int, channels: int
    ) -> None:
        """Log audio format changes."""
        logger.info(
            "Audio format: %s %dHz/%d-bit/%dch",
            codec or "PCM",
            sample_rate,
            bit_depth,
            channels,
        )

    def _on_stream_event(self, event: str) -> None:
        """Handle stream lifecycle events by running hooks."""
        hook = self._args.hook_start if event == "start" else self._args.hook_stop
        if not hook:
            return
        server_info = self._client.server_info if self._client else None
        create_task(
            run_hook(
                hook,
                event=event,
                server_id=server_info.server_id if server_info else None,
                server_name=server_info.name if server_info else None,
                server_url=self._server_url,
                client_id=self._args.identity.peer_id,
                client_name=self._args.client_name,
            )
        )
