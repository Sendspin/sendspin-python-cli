"""Command-line interface for running a Sendspin client."""

from __future__ import annotations

import argparse
import asyncio
import errno
import logging
import os
import socket
import sys
import traceback
from collections.abc import Sequence
from dataclasses import replace
from importlib.metadata import version
from typing import TYPE_CHECKING, Any, Literal, Protocol

from sendspin.alsa_volume import AVAILABLE as ALSA_AVAILABLE
from sendspin.alsa_volume import (
    AlsaVolumeController,
    async_check_alsa_available as alsa_volume_check_available,
)
from sendspin.hardware_volume import AVAILABLE as HW_VOLUME_AVAILABLE
from sendspin.hardware_volume import HardwareVolumeController
from sendspin.hardware_volume import UNAVAILABLE_REASON as HW_VOLUME_UNAVAILABLE_REASON
from sendspin.hardware_volume import async_check_available as hw_volume_check_available
from sendspin.hook_volume import HookVolumeController
from sendspin.settings import (
    ClientSettings,
    get_client_identity,
    get_client_pairing_store,
    get_client_settings,
    get_serve_settings,
)
from sendspin.volume_controller import VolumeController

if TYPE_CHECKING:
    from aiosendspin.models.player import SupportedAudioFormat
    from aiosendspin.noise import ClientPairingStore, Identity

    from sendspin.audio_devices import AudioDevice

LOGGER = logging.getLogger(__name__)

PORTAUDIO_NOT_FOUND_MESSAGE = """Error: PortAudio library not found.

Please install PortAudio for your system:
  • Debian/Ubuntu/Raspberry Pi: sudo apt-get install libportaudio2
  • macOS: brew install portaudio
  • Other systems: https://www.portaudio.com/"""

PULSEAUDIO_UNREACHABLE_ERROR = "PulseAudio_Initialize: Can't connect to server"
PULSEAUDIO_UNREACHABLE_MESSAGE = (
    "PortAudio can't connect to a PulseAudio server, which some builds need even for ALSA.\n"
    "Install pipewire-pulse and run Sendspin as the user whose session runs it."
)

PLAYER_APP_SENTINEL = "player"
EXPLICIT_APPS = frozenset(
    {PLAYER_APP_SENTINEL, "daemon", "serve", "source", "audio-devices", "servers", "clients"}
)
TOP_LEVEL_ACTIONS = frozenset({"-h", "--help", "--version"})


class ArgumentTarget(Protocol):
    """Minimal protocol for parser-like objects that accept arguments."""

    def add_argument(self, *name_or_flags: str, **kwargs: Any) -> argparse.Action:
        """Add an argument to the target."""


def _max_volume_arg(v: str) -> int:
    try:
        value = int(v)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid integer: {v!r}") from None
    if not 1 <= value <= 100:
        raise argparse.ArgumentTypeError("must be between 1 and 100")
    return value


def _keep_device_open_arg(v: str) -> int | Literal["always"]:
    if v == "always":
        return "always"
    if not v.isdecimal():
        raise argparse.ArgumentTypeError("must be 0 or more seconds, or always")
    return int(v)


def arg_str_to_bool(v: str) -> bool:
    s = v.lower()
    if s == "true":
        return True
    if s == "false":
        return False
    raise argparse.ArgumentTypeError("Expected true or false")


def _set_pulse_client_metadata() -> None:
    """Identify the audio stream as Sendspin to the desktop sound server.

    libpulse reads these env vars when it opens the client connection
    (used by the ALSA ``pulse`` / ``pipewire`` plug devices and by
    pipewire-pulse). Without them, the stream registers under a generic
    name like ``ALSA plug-in [python3]``. Only set values that aren't
    already in the environment so the user can override.
    """
    defaults = {
        "PULSE_PROP_application.name": "Sendspin",
        "PULSE_PROP_application.id": "org.sendspin.cli",
        "PULSE_PROP_application.icon_name": "audio-x-generic",
        "PULSE_PROP_media.role": "music",
    }
    for key, value in defaults.items():
        os.environ.setdefault(key, value)


def list_audio_devices() -> None:
    """List all available audio output devices."""
    try:
        from sendspin.audio_devices import query_devices
    except OSError as e:
        if "PortAudio library not found" in str(e):
            print(PORTAUDIO_NOT_FOUND_MESSAGE)
            sys.exit(1)
        raise
    except Exception as e:
        if PULSEAUDIO_UNREACHABLE_ERROR in str(e):
            print(f"Error: {PULSEAUDIO_UNREACHABLE_MESSAGE}")
            sys.exit(1)
        raise

    from sendspin.audio_devices import list_openable_alsa_devices

    try:
        devices = query_devices()
    except OSError as e:
        if "PortAudio library not found" in str(e):
            print(PORTAUDIO_NOT_FOUND_MESSAGE)
            sys.exit(1)
        raise

    print("Available audio output devices:")
    print()
    for device in devices:
        default_marker = " (default)" if device.is_default else ""
        print(
            f"  [{device.index}] {device.name}{default_marker}\n"
            f"       Channels: {device.output_channels}, "
            f"Sample rate: {device.sample_rate} Hz"
        )
    if devices:
        print(f"\nTo select an audio device:\n  sendspin --audio-device {devices[0].index}")
        print(f"  sendspin daemon --audio-device {devices[0].index}")

    if sys.platform.startswith("linux"):
        alsa_devices = list_openable_alsa_devices()
        if alsa_devices:
            print("\nALSA devices (use by name with --audio-device):")
            print()
            for name, description in alsa_devices:
                print(f"  {name}")
                if description:
                    print(f"       {description}")

            alsa_names = {name for name, _ in alsa_devices}
            recommended = [
                ("pulse", "Routes through PulseAudio"),
                ("pipewire", "Routes through PipeWire"),
                ("default", "System default"),
            ]
            recommended = [(n, d) for n, d in recommended if n in alsa_names]
            if recommended:
                print("\nRecommended for desktop usage:")
                print()
                for name, description in recommended:
                    print(f"  {name:<12} {description}")


def list_input_devices() -> None:
    """List all available audio input (capture) devices."""
    try:
        from sendspin.audio_devices import query_input_devices
    except OSError as e:
        if "PortAudio library not found" in str(e):
            print(PORTAUDIO_NOT_FOUND_MESSAGE)
            sys.exit(1)
        raise
    except Exception as e:
        if PULSEAUDIO_UNREACHABLE_ERROR in str(e):
            print(f"Error: {PULSEAUDIO_UNREACHABLE_MESSAGE}")
            sys.exit(1)
        raise

    try:
        devices = query_input_devices()
    except OSError as e:
        if "PortAudio library not found" in str(e):
            print(PORTAUDIO_NOT_FOUND_MESSAGE)
            sys.exit(1)
        raise

    print("Available audio input devices:")
    print()
    for device in devices:
        default_marker = " (default)" if device.is_default else ""
        print(
            f"  [{device.index}] {device.name}{default_marker}\n"
            f"       Channels: {device.input_channels}, "
            f"Sample rate: {device.sample_rate} Hz"
        )
    if devices:
        default = next((d for d in devices if d.is_default), devices[0])
        print(
            f"\nTo capture from an input device:\n  sendspin source --audio-device {default.index}"
        )


def _add_player_runtime_options(target: ArgumentTarget, *, suppress_defaults: bool = False) -> None:
    """Add the interactive player's runtime options."""
    default: str | float | None
    default = argparse.SUPPRESS if suppress_defaults else None

    target.add_argument(
        "--url",
        default=default,
        help=("WebSocket URL of the Sendspin server. If omitted, discover via mDNS."),
    )
    target.add_argument(
        "--name",
        default=default,
        help="Friendly name for this client (defaults to hostname)",
    )
    target.add_argument(
        "--settings-dir",
        type=str,
        default=default,
        help=(
            "Directory to store settings, identity, and pairing records "
            "(default: ~/.config/sendspin). Use a distinct directory to run "
            "multiple instances on the same computer as separate clients."
        ),
    )
    target.add_argument(
        "--log-level",
        default=default,
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Logging level to use (default: INFO)",
    )
    target.add_argument(
        "--output-delay-ms",
        type=float,
        default=default,
        help="Extra playback delay in milliseconds applied after clock sync",
    )
    target.add_argument(
        "--static-delay-ms",
        type=float,
        default=default,
        help=argparse.SUPPRESS,
    )
    target.add_argument(
        "--audio-device",
        type=str,
        default=default,
        help=(
            "Audio output device by index (e.g., 0, 1, 2), name prefix (e.g., 'MacBook'), "
            "or raw ALSA device name (e.g., 'dmixer', 'olohuone') for plugin devices like dmix. "
            "On Linux desktops, 'pulse', 'pipewire', or 'default' route through the sound "
            "server. Use 'sendspin audio-devices list' to see enumerated devices."
        ),
    )
    target.add_argument(
        "--audio-format",
        type=str,
        default=default,
        help=(
            "Preferred audio format as codec:sample_rate:bit_depth:channels "
            "(e.g., flac:48000:24:2). Verified against the audio device on startup."
        ),
    )
    target.add_argument(
        "--force-audio-format",
        action="store_true",
        default=argparse.SUPPRESS if suppress_defaults else False,
        help=(
            "Advertise only the --audio-format as supported format instead of just preferring it."
        ),
    )
    target.add_argument(
        "--disable-mpris",
        action="store_true",
        default=argparse.SUPPRESS if suppress_defaults else False,
        help="Disable MPRIS integration",
    )
    target.add_argument(
        "--hardware-volume",
        default=default,
        type=arg_str_to_bool,
        metavar="{true,false}",
        help="Enable or disable hardware/system volume control (daemon: on, TUI: off)",
    )
    target.add_argument(
        "--max-volume",
        type=_max_volume_arg,
        default=default,
        metavar="1-100",
        help="Output volume 1-100 that full volume plays at (default: 100)",
    )
    target.add_argument(
        "--keep-device-open",
        type=_keep_device_open_arg,
        default=default,
        metavar="SECONDS|always",
        help="Seconds the audio device stays open after playback stops, or always (default: 0)",
    )
    target.add_argument(
        "--unpaired-access",
        default=default,
        type=arg_str_to_bool,
        metavar="{true,false}",
        help="Allow servers to play on this client without pairing (default: true)",
    )
    target.add_argument(
        "--manufacturer",
        type=str,
        default=default,
        help="Manufacturer name reported in the client hello (e.g., 'Acme Corp')",
    )
    target.add_argument(
        "--product-name",
        type=str,
        default=default,
        help="Product name reported in the client hello (defaults to auto-detected OS/platform name)",
    )
    target.add_argument(
        "--hook-start",
        type=str,
        default=default,
        help="Command to run when audio stream starts (receives SENDSPIN_* env vars)",
    )
    target.add_argument(
        "--hook-set-volume",
        type=str,
        default=default,
        help="Script to run for external volume control (receives effective volume 0-100)",
    )
    target.add_argument(
        "--hook-stop",
        type=str,
        default=default,
        help="Command to run when audio stream stops (receives SENDSPIN_* env vars)",
    )
    target.add_argument(
        "--interface",
        type=str,
        default=default,
        help=(
            "IP address of the network interface to use for mDNS discovery. "
            "Restricts discovery to servers on the specified interface only. "
            "Useful when the system has multiple interfaces (e.g., LAN and WAN)."
        ),
    )


def _add_player_actions(target: ArgumentTarget, *, suppress_defaults: bool = False) -> None:
    """Add actions that should also work with the player app."""
    target.add_argument(
        "--list-audio-devices",
        action="store_true",
        default=argparse.SUPPRESS if suppress_defaults else False,
        help="(deprecated: use 'sendspin audio-devices list') List audio devices and exit",
    )
    target.add_argument(
        "--list-servers",
        action="store_true",
        default=argparse.SUPPRESS if suppress_defaults else False,
        help="(deprecated: use 'sendspin servers list') List Sendspin servers and exit",
    )
    target.add_argument(
        "--list-clients",
        action="store_true",
        default=argparse.SUPPRESS if suppress_defaults else False,
        help="(deprecated: use 'sendspin clients list') List Sendspin clients and exit",
    )
    target.add_argument(
        "--headless",
        action="store_true",
        default=argparse.SUPPRESS if suppress_defaults else False,
        help=argparse.SUPPRESS,
    )


def _signal_threshold(value: str) -> int:
    threshold = int(value)
    if not -90 <= threshold <= -1:
        raise argparse.ArgumentTypeError("must be from -90 to -1")
    return threshold


def _add_source_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Add the ``source`` app parser (capture a local input into Sendspin)."""
    source_parser = subparsers.add_parser(
        "source",
        help="Capture a local audio input and stream it to a server",
        description=(
            "Run as a Sendspin source client: capture audio from a local input "
            "(line-in/microphone, or a synthetic sine test tone) and stream it to a "
            "server, which mixes and distributes it to players. The server decides "
            "when the source starts and stops streaming."
        ),
    )
    source_parser.add_argument(
        "--url",
        default=None,
        help=(
            "WebSocket URL of the Sendspin server to connect to. "
            "If omitted, listen for incoming server connections via mDNS."
        ),
    )
    source_parser.add_argument(
        "--port",
        type=int,
        default=None,
        dest="listen_port",
        help="Port to listen on for incoming server connections (default: 8929)",
    )
    source_parser.add_argument(
        "--interface",
        default=None,
        help=(
            "IP address of the network interface to listen on for incoming server "
            "connections and to advertise via mDNS"
        ),
    )
    source_parser.add_argument("--name", default=None, help="Friendly name for this source client")
    source_parser.add_argument(
        "--input",
        dest="source_input",
        choices=["sine", "linein"],
        default=None,
        help="Capture source: 'linein' (real input device) or 'sine' (test tone)",
    )
    source_parser.add_argument(
        "--audio-device",
        dest="source_device",
        default=None,
        help=("Audio input device by index or name prefix (see 'sendspin audio-devices inputs')"),
    )
    source_parser.add_argument(
        "--codec",
        dest="source_codec",
        choices=["pcm", "opus", "flac"],
        default=None,
        help="Codec to encode captured audio with (default: pcm)",
    )
    source_parser.add_argument(
        "--sample-rate",
        dest="source_sample_rate",
        type=int,
        default=None,
        help="Capture sample rate in Hz",
    )
    source_parser.add_argument(
        "--channels", dest="source_channels", type=int, default=None, help="Capture channel count"
    )
    source_parser.add_argument(
        "--signal-threshold",
        dest="source_signal_threshold",
        type=_signal_threshold,
        default=None,
        help=(
            "Input level in dBFS, from -90 to -1, above which the source tells the server "
            "it has a signal (default: -50)"
        ),
    )
    source_parser.add_argument(
        "--settings-dir",
        default=None,
        help="Directory to store settings (default: ~/.config/sendspin)",
    )
    source_parser.add_argument(
        "--log-level",
        default=None,
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Logging level to use (default: INFO)",
    )


def _build_parser() -> argparse.ArgumentParser:
    """Build the top-level CLI parser."""
    parser = argparse.ArgumentParser(
        prog="sendspin",
        description="Sendspin CLI",
    )

    # Keep top-level actions separate from the TUI player's runtime options.
    parser._optionals.title = "Actions"
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {version('sendspin')}",
    )
    subparsers = parser.add_subparsers(
        dest="command",
        title="Apps",
        help="Available apps (default: player)",
    )

    player_parser = subparsers.add_parser(
        PLAYER_APP_SENTINEL,
        description="Run the interactive player app.",
        help="Run the interactive player app (default)",
    )
    player_parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {version('sendspin')}",
    )
    _add_player_runtime_options(player_parser)
    _add_player_actions(player_parser)

    # Serve subcommand
    serve_parser = subparsers.add_parser("serve", help="Start a Sendspin server")
    serve_parser.add_argument(
        "source",
        nargs="?",
        default=None,
        help="Audio source: local file path or URL (http/https)",
    )
    serve_parser.add_argument(
        "--source-format",
        default=None,
        help="ffmpeg container format for source audio",
    )
    serve_parser.add_argument(
        "--demo",
        action="store_true",
        help="Use a demo audio stream (retro dance music)",
    )
    serve_parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Port to listen on (default: 8927)",
    )
    serve_parser.add_argument(
        "--name",
        default=None,
        help="Server name for mDNS discovery (default: Sendspin Server)",
    )
    serve_parser.add_argument(
        "--log-level",
        default=None,
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Logging level to use (default: INFO)",
    )
    serve_parser.add_argument(
        "--client",
        action="append",
        dest="clients",
        default=[],
        help="Client URL to connect to (can be specified multiple times)",
    )
    serve_parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of server worker processes (default: 1)",
    )
    serve_parser.add_argument(
        "--allow-unencrypted",
        action="store_true",
        help="Accept older players that don't support encryption",
    )

    # Daemon subcommand
    daemon_parser = subparsers.add_parser(
        "daemon",
        help="Run Sendspin client in daemon mode (no UI)",
        description=(
            "Run as a headless audio player. By default, listens for incoming server "
            "connections and advertises via mDNS (_sendspin._tcp.local.). "
            "Use --url to connect to a specific server instead."
        ),
    )
    daemon_parser.add_argument(
        "--url",
        default=None,
        help=(
            "WebSocket URL of the Sendspin server to connect to. "
            "If omitted, listen for incoming server connections via mDNS."
        ),
    )
    daemon_parser.add_argument(
        "--port",
        type=int,
        default=None,
        dest="listen_port",
        help="Port to listen on for incoming server connections (default: 8928)",
    )
    daemon_parser.add_argument(
        "--name",
        default=None,
        help="Friendly name for this client (defaults to hostname)",
    )
    daemon_parser.add_argument(
        "--log-level",
        default=None,
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Logging level to use (default: INFO)",
    )
    daemon_parser.add_argument(
        "--output-delay-ms",
        type=float,
        default=None,
        help="Extra playback delay in milliseconds applied after clock sync",
    )
    daemon_parser.add_argument(
        "--static-delay-ms",
        type=float,
        default=None,
        help=argparse.SUPPRESS,
    )
    daemon_parser.add_argument(
        "--audio-device",
        type=str,
        default=None,
        help=(
            "Audio output device by index (e.g., 0, 1, 2), name prefix (e.g., 'MacBook'), "
            "or raw ALSA device name (e.g., 'dmixer', 'olohuone') for plugin devices like dmix. "
            "On Linux desktops, 'pulse', 'pipewire', or 'default' route through the sound "
            "server. Use 'sendspin audio-devices list' to see available devices."
        ),
    )
    daemon_parser.add_argument(
        "--audio-format",
        type=str,
        default=None,
        help=(
            "Preferred audio format as codec:sample_rate:bit_depth:channels "
            "(e.g., flac:48000:24:2). Verified against the audio device on startup."
        ),
    )
    daemon_parser.add_argument(
        "--force-audio-format",
        action="store_true",
        default=False,
        help=(
            "Advertise only the --audio-format as supported format instead of just preferring it."
        ),
    )
    daemon_parser.add_argument(
        "--settings-dir",
        type=str,
        default=None,
        help=(
            "Directory to store settings, identity, and pairing records "
            "(default: ~/.config/sendspin). Use a distinct directory to run "
            "multiple instances on the same computer as separate clients."
        ),
    )
    daemon_parser.add_argument(
        "--disable-mpris",
        action="store_true",
        help="Disable MPRIS integration",
    )
    daemon_parser.add_argument(
        "--max-volume",
        type=_max_volume_arg,
        default=None,
        metavar="1-100",
        help="Output volume 1-100 that full volume plays at (default: 100)",
    )
    daemon_parser.add_argument(
        "--keep-device-open",
        type=_keep_device_open_arg,
        default=None,
        metavar="SECONDS|always",
        help="Seconds the audio device stays open after playback stops, or always (default: 0)",
    )
    daemon_parser.add_argument(
        "--hardware-volume",
        default=None,
        type=arg_str_to_bool,
        metavar="{true,false}",
        help="Enable or disable hardware/system volume control (daemon: on, TUI: off)",
    )
    daemon_parser.add_argument(
        "--unpaired-access",
        default=None,
        type=arg_str_to_bool,
        metavar="{true,false}",
        help="Allow servers to play on this client without pairing (default: true)",
    )
    daemon_parser.add_argument(
        "--hook-start",
        type=str,
        default=None,
        help="Command to run when audio stream starts (receives SENDSPIN_* env vars)",
    )
    daemon_parser.add_argument(
        "--hook-set-volume",
        type=str,
        default=None,
        help="Script to run for external volume control (receives effective volume 0-100)",
    )
    daemon_parser.add_argument(
        "--hook-stop",
        type=str,
        default=None,
        help="Command to run when audio stream stops (receives SENDSPIN_* env vars)",
    )
    daemon_parser.add_argument(
        "--manufacturer",
        type=str,
        default=None,
        help="Manufacturer name reported in the client hello (e.g., 'Acme Corp')",
    )
    daemon_parser.add_argument(
        "--product-name",
        type=str,
        default=None,
        help="Product name reported in the client hello (defaults to auto-detected OS/platform name)",
    )
    daemon_parser.add_argument(
        "--interface",
        type=str,
        default=None,
        help=(
            "IP address of the network interface to bind to. "
            "In server-initiated mode (no --url), restricts the listening server to this "
            "interface only. Also restricts mDNS discovery to this interface. "
            "Useful when the system has multiple interfaces (e.g., LAN and WAN)."
        ),
    )

    # Source subcommand
    _add_source_parser(subparsers)

    # audio-devices subcommand
    audio_devices_parser = subparsers.add_parser(
        "audio-devices",
        help="Audio device utilities",
        description="Audio device utilities.",
    )
    audio_devices_sub = audio_devices_parser.add_subparsers(
        dest="audio_devices_command",
        title="Commands",
        required=True,
    )
    audio_devices_sub.add_parser(
        "list",
        help="List available audio output devices",
        description="List all available audio output devices and exit.",
    )
    audio_devices_sub.add_parser(
        "inputs",
        help="List available audio input (capture) devices",
        description="List all available audio input (capture) devices and exit.",
    )

    # servers subcommand
    servers_parser = subparsers.add_parser(
        "servers",
        help="Server discovery utilities",
        description="Server discovery utilities.",
    )
    servers_sub = servers_parser.add_subparsers(
        dest="servers_command",
        title="Commands",
        required=True,
    )
    servers_sub.add_parser(
        "list",
        help="Discover and list available Sendspin servers on the network",
        description="Discover and list available Sendspin servers on the network.",
    )

    # clients subcommand
    clients_parser = subparsers.add_parser(
        "clients",
        help="Client discovery utilities",
        description="Client discovery utilities.",
    )
    clients_sub = clients_parser.add_subparsers(
        dest="clients_command",
        title="Commands",
        required=True,
    )
    clients_sub.add_parser(
        "list",
        help="Discover and list available Sendspin clients on the network",
        description="Discover and list available Sendspin clients on the network.",
    )

    return parser


def _inject_default_app(argv: Sequence[str]) -> list[str]:
    """Insert the default player app when no explicit app was requested."""
    parsed_argv = list(argv)
    if not parsed_argv:
        return [PLAYER_APP_SENTINEL]

    if parsed_argv[0] in EXPLICIT_APPS | TOP_LEVEL_ACTIONS:
        return parsed_argv

    return [PLAYER_APP_SENTINEL, *parsed_argv]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the Sendspin client."""
    parsed_argv = _inject_default_app(sys.argv[1:] if argv is None else argv)
    return _build_parser().parse_args(parsed_argv)


async def list_servers() -> None:
    """Discover and list all Sendspin servers on the network."""
    from sendspin.discovery import discover_servers

    try:
        servers = await discover_servers(discovery_time=3.0)
        if not servers:
            print("No Sendspin servers found.")
            return

        print(f"\nFound {len(servers)} server(s):")
        print()
        for server in servers:
            print(f"  {server.name}")
            print(f"    URL:  {server.url}")
            print(f"    Host: {server.host}:{server.port}")
    except Exception as e:  # noqa: BLE001
        print(f"Error discovering servers: {e}")
        sys.exit(1)


async def list_clients() -> None:
    """Discover and list all Sendspin clients on the network."""
    from sendspin.discovery import discover_clients

    try:
        clients = await discover_clients(discovery_time=3.0)
        if not clients:
            print("No Sendspin clients found.")
            return

        print(f"\nFound {len(clients)} client(s):")
        print()
        for client in clients:
            print(f"  {client.name}")
            print(f"    URL:  {client.url}")
            print(f"    Host: {client.host}:{client.port}")
    except Exception as e:  # noqa: BLE001
        print(f"Error discovering clients: {e}")
        sys.exit(1)


class CLIError(Exception):
    """CLI error with exit code."""

    def __init__(self, message: str, exit_code: int = 1) -> None:
        super().__init__(message)
        self.exit_code = exit_code


def _resolve_client_name(client_name: str | None) -> str:
    """Determine the client's friendly name, using hostname as fallback."""
    if client_name is not None:
        return client_name

    hostname = socket.gethostname()
    if not hostname:
        raise CLIError("Unable to determine hostname. Please specify --name", 1)

    return hostname


def _resolve_preferred_format(
    format_arg: str | None, device: AudioDevice
) -> SupportedAudioFormat | None:
    """Resolve the preferred audio format, if specified."""
    if format_arg is None:
        return None

    from sendspin.audio_devices import parse_audio_format, validate_audio_format

    fmt = parse_audio_format(format_arg)

    if not validate_audio_format(fmt, device):
        raise ValueError(
            f"Audio format '{format_arg}' is not supported by device "
            f"'{device.name}' ({device.device_id})."
        )

    LOGGER.info("Using preferred audio format: %s", format_arg)
    return fmt


async def _run_serve_mode(args: argparse.Namespace) -> int:
    """Run the server mode."""
    from sendspin.serve import ServeConfig, run_server, run_server_multi

    # Load settings for serve mode
    settings = await get_serve_settings()

    # Apply settings defaults
    if args.port is None:
        args.port = settings.listen_port or 8927
    if args.name is None:
        args.name = settings.name or "Sendspin Server"
    if args.log_level is None:
        args.log_level = settings.log_level or "INFO"

    # Set up logging
    logging.basicConfig(level=getattr(logging, args.log_level))

    # Determine audio source: CLI > --demo > settings
    if args.demo:
        source = "http://retro.dancewave.online/retrodance.mp3"
        print(f"Demo mode enabled, serving URL {source}")
    elif args.source:
        source = args.source
    elif settings.source:
        source = settings.source
        print(f"Using source from settings: {source}")
    else:
        print("Error: either provide a source or use --demo")
        return 1

    serve_config = ServeConfig(
        source=source,
        source_format=args.source_format or settings.source_format,
        port=args.port,
        name=args.name,
        clients=args.clients or settings.clients,
        allow_unencrypted=args.allow_unencrypted,
    )
    if args.workers < 1:
        print("Error: --workers must be at least 1")
        return 1

    if args.workers > 1 and serve_config.clients:
        print("Error: --client is not supported with --workers")
        return 1

    if args.workers > 1:
        return await run_server_multi(serve_config, workers=args.workers, log_level=args.log_level)

    return await run_server(serve_config)


async def _run_source_mode(args: argparse.Namespace) -> int:
    """Run as a source client: capture a local input and stream it to a server."""
    from aiosendspin.client import SendspinClient as _SendspinClient
    from aiosendspin.client import PairingSupport
    from aiosendspin.models.types import AudioCodec, Roles

    from sendspin.connections import ClientConnections
    from sendspin.settings import get_source_settings
    from sendspin.source_stream import SourceStreamConfig, SourceStreamer

    settings = await get_source_settings(args.settings_dir)

    url = args.url or settings.url
    device = args.source_device or settings.audio_device
    # A device implies real line-in capture unless the user asked for the sine tone.
    input_kind = args.source_input or settings.input or "linein"
    if args.source_device is not None and args.source_input is None:
        input_kind = "linein"
    codec_str = args.source_codec or settings.codec or "pcm"
    sample_rate = args.source_sample_rate or settings.sample_rate or 48000
    channels = args.source_channels or settings.channels
    signal_threshold = args.source_signal_threshold or settings.signal_threshold or -50
    listen_port = args.listen_port or settings.listen_port or 8929
    interface = args.interface or settings.interface
    log_level = args.log_level or settings.log_level or "INFO"
    logging.basicConfig(level=getattr(logging, log_level))
    if channels is None:
        channels = 2
        if input_kind == "linein":
            from sendspin.audio_devices import resolve_input_device

            channels = min(channels, resolve_input_device(device).input_channels)

    client_name = _resolve_client_name(args.name or settings.name)
    identity = await get_client_identity("source", args.settings_dir)
    pairing_store = await get_client_pairing_store("source", args.settings_dir)
    codec = AudioCodec(codec_str)

    config = SourceStreamConfig(
        codec=codec,
        input_kind=input_kind,
        device=device,
        sample_rate=sample_rate,
        channels=channels,
        signal_threshold_db=signal_threshold,
    )

    async def display_pairing_code(pairing_code: str | None, *, grouped: str | None) -> None:
        if grouped is not None:
            LOGGER.info("Pairing required: enter pairing code %s on the server.", grouped)

    client = _SendspinClient(
        identity=identity,
        client_name=client_name,
        roles=[Roles.SOURCE],
        pairing_store=pairing_store,
        pairing_support=PairingSupport(
            pairing_code_display=display_pairing_code, offer_static_pairing_code=False
        ),
    )
    client.open_pairing_window()
    streamer = SourceStreamer(client, config)
    client.add_server_command_listener(streamer.handle_source_command)

    LOGGER.info("Source client '%s' (%s, %s)", identity.peer_id, input_kind, codec.value)
    connections = ClientConnections(client, streamer.reset)
    capture_task = asyncio.create_task(streamer.run())
    connection_task = asyncio.create_task(
        connections.dial(url)
        if url is not None
        else connections.listen(
            port=listen_port, client_name=client_name, host=interface or "0.0.0.0"
        )
    )
    try:
        done, _ = await asyncio.wait(
            {capture_task, connection_task}, return_when=asyncio.FIRST_COMPLETED
        )
        for task in done:
            task.result()
    finally:
        for task in (capture_task, connection_task):
            task.cancel()
        await asyncio.gather(capture_task, connection_task, return_exceptions=True)
        await client.disconnect()
    return 0


async def _run_daemon_mode(
    args: argparse.Namespace,
    settings: ClientSettings,
    audio_device: AudioDevice,
    volume_controller: VolumeController | None,
    identity: Identity,
    pairing_store: ClientPairingStore,
) -> int:
    """Run the client in daemon mode (no UI)."""
    from sendspin.daemon.daemon import DaemonArgs, SendspinDaemon

    client_name = _resolve_client_name(args.name)

    daemon_args = DaemonArgs(
        audio_device=audio_device,
        url=args.url,
        identity=identity,
        pairing_store=pairing_store,
        client_name=client_name,
        settings=settings,
        output_delay_ms=args.output_delay_ms,
        listen_port=args.listen_port,
        use_mpris=args.use_mpris,
        preferred_format=_resolve_preferred_format(args.audio_format, audio_device),
        force_preferred_format=args.force_audio_format,
        volume_controller=volume_controller,
        max_volume=args.max_volume,
        keep_device_open=args.keep_device_open,
        hook_start=args.hook_start,
        hook_stop=args.hook_stop,
        manufacturer=args.manufacturer,
        product_name=args.product_name,
        interface=args.interface,
    )

    daemon = SendspinDaemon(daemon_args)
    return await daemon.run()


def main() -> int:
    """Run the CLI client."""
    if sys.platform.startswith("linux"):
        _set_pulse_client_metadata()
    args = parse_args(sys.argv[1:])

    # Handle serve subcommand
    if args.command == "serve":
        try:
            return asyncio.run(_run_serve_mode(args))
        except KeyboardInterrupt:
            return 0
        except Exception as e:
            print(f"Server error: {e}")
            traceback.print_exc()
            return 1

    # Handle source subcommand
    if args.command == "source":
        from sendspin.source_stream import InputStoppedError

        try:
            return asyncio.run(_run_source_mode(args))
        except KeyboardInterrupt:
            return 0
        except CLIError as e:
            print(f"Error: {e}")
            return e.exit_code
        except (ValueError, InputStoppedError) as e:
            print(f"Error: {e}")
            return 1
        except OSError as e:
            if "PortAudio library not found" in str(e):
                print(PORTAUDIO_NOT_FOUND_MESSAGE)
                return 1
            raise
        except Exception as e:
            if PULSEAUDIO_UNREACHABLE_ERROR in str(e):
                print(f"Error: {PULSEAUDIO_UNREACHABLE_MESSAGE}")
                return 1
            raise

    # Handle utility subcommands
    if args.command == "audio-devices":
        if args.audio_devices_command == "list":
            list_audio_devices()
            return 0
        if args.audio_devices_command == "inputs":
            list_input_devices()
            return 0

    if args.command == "servers":
        if args.servers_command == "list":
            asyncio.run(list_servers())
            return 0

    if args.command == "clients":
        if args.clients_command == "list":
            asyncio.run(list_clients())
            return 0

    if args.command == PLAYER_APP_SENTINEL:
        # Deprecated flags - route to new subcommands with a warning.
        if args.list_audio_devices:
            print(
                "Warning: --list-audio-devices is deprecated. Use 'sendspin audio-devices list'.\n"
            )
            list_audio_devices()
            return 0

        if args.list_servers:
            print("Warning: --list-servers is deprecated. Use 'sendspin servers list'.\n")
            asyncio.run(list_servers())
            return 0

        if args.list_clients:
            print("Warning: --list-clients is deprecated. Use 'sendspin clients list'.\n")
            asyncio.run(list_clients())
            return 0

    try:
        return asyncio.run(_run_client_mode(args))
    except CLIError as e:
        print(f"Error: {e}")
        return e.exit_code
    except ValueError as e:
        print(f"Error: {e}")
        return 1
    except OSError as e:
        if "PortAudio library not found" in str(e):
            print(PORTAUDIO_NOT_FOUND_MESSAGE)
            return 1
        raise


async def _run_client_mode(args: argparse.Namespace) -> int:
    """Run the client in TUI or daemon mode."""
    try:
        from sendspin.audio_devices import resolve_audio_device
    except Exception as e:
        if PULSEAUDIO_UNREACHABLE_ERROR not in str(e):
            raise
        raise CLIError(PULSEAUDIO_UNREACHABLE_MESSAGE) from e

    # Handle deprecated --headless flag early so all downstream logic
    # can simply check args.command == "daemon".
    if getattr(args, "headless", False):
        print("Warning: --headless is deprecated. Use 'sendspin daemon' instead.")
        print("Routing to daemon mode...\n")
        args.command = "daemon"

    # Handle deprecated --static-delay-ms, renamed to --output-delay-ms by the spec.
    static_delay_ms = getattr(args, "static_delay_ms", None)
    if static_delay_ms is not None:
        print("Warning: --static-delay-ms is deprecated. Use --output-delay-ms instead.")
        if getattr(args, "output_delay_ms", None) is None:
            args.output_delay_ms = static_delay_ms

    is_daemon = args.command == "daemon"
    mode: Literal["tui", "daemon"] = "daemon" if is_daemon else "tui"
    settings_dir = getattr(args, "settings_dir", None)
    settings = await get_client_settings(mode, settings_dir)
    try:
        identity = await get_client_identity(mode, settings_dir)
        pairing_store = await get_client_pairing_store(mode, settings_dir)
    except OSError as e:
        if e.errno != errno.EROFS:
            raise
        raise CLIError(
            f"Can't write {e.filename} because the file system is read-only. "
            "If Sendspin runs as a systemd service, rerun the install script, or remove "
            "ProtectHome=read-only from /etc/systemd/system/sendspin.service and run "
            "'sudo systemctl daemon-reload && sudo systemctl restart sendspin'."
        ) from e

    # Apply settings as defaults for CLI arguments (CLI > settings > hard-coded)
    url_from_settings = False
    if args.url is None and settings.last_server_url:
        args.url = settings.last_server_url
        url_from_settings = True
    if args.name is None:
        args.name = settings.name
    if args.audio_device is None:
        args.audio_device = settings.audio_device
    if args.output_delay_ms is None and settings.output_delay_ms != 0.0:
        args.output_delay_ms = settings.output_delay_ms
    if args.log_level is None:
        args.log_level = settings.log_level or "INFO"
    if is_daemon and getattr(args, "listen_port", None) is None:
        args.listen_port = settings.listen_port or 8928
    args.use_mpris = not args.disable_mpris and settings.use_mpris
    if args.audio_format is None:
        args.audio_format = settings.audio_format
    args.force_audio_format = args.force_audio_format or settings.force_audio_format
    if args.force_audio_format and args.audio_format is None:
        raise CLIError(
            "Forcing the audio format requires --audio-format or audio_format in the settings file",
            1,
        )
    if args.hardware_volume is None:
        if settings.use_hardware_volume is not None:
            args.hardware_volume = settings.use_hardware_volume
        else:
            args.hardware_volume = is_daemon and (HW_VOLUME_AVAILABLE or ALSA_AVAILABLE)
    if args.max_volume is None:
        args.max_volume = 100 if settings.max_volume is None else settings.max_volume
        if type(args.max_volume) is not int or not 1 <= args.max_volume <= 100:
            raise CLIError(
                "max_volume in the settings file must be a whole number from 1 to 100", 1
            )
    if args.keep_device_open is None:
        args.keep_device_open = (
            0 if settings.keep_device_open is None else settings.keep_device_open
        )
        if args.keep_device_open != "always" and (
            type(args.keep_device_open) is not int or args.keep_device_open < 0
        ):
            raise CLIError(
                "keep_device_open in the settings file must be a whole number of seconds "
                'from 0 up, or "always"',
                1,
            )
    if args.hook_set_volume is None:
        args.hook_set_volume = settings.hook_set_volume
    if not args.hook_set_volume and args.hardware_volume and not HW_VOLUME_AVAILABLE:
        # ALSA volume control (via amixer) does not require PulseAudio, so
        # only error out when we are also not on Linux (where ALSA is available).
        if not ALSA_AVAILABLE:
            raise CLIError(
                f"Hardware volume control is not available on this system. "
                f"{HW_VOLUME_UNAVAILABLE_REASON or 'Use --hardware-volume false to disable.'}"
            )
    if args.hook_start is None:
        args.hook_start = settings.hook_start
    if args.hook_stop is None:
        args.hook_stop = settings.hook_stop
    if args.manufacturer is None:
        args.manufacturer = settings.manufacturer
    if args.product_name is None:
        args.product_name = settings.product_name
    if args.interface is None:
        args.interface = settings.interface
    if args.unpaired_access is None:
        args.unpaired_access = settings.unpaired_access
        if not isinstance(args.unpaired_access, bool):
            raise CLIError("unpaired_access in the settings file must be true or false", 1)

    # Set up logging: daemon uses stderr, TUI writes to sendspin.log
    # so log output doesn't interfere with the Rich display.
    log_level = getattr(logging, args.log_level)
    if is_daemon:
        logging.basicConfig(level=log_level)
    else:
        if log_level > logging.DEBUG:
            log_level = logging.WARNING
        handler = logging.FileHandler(os.path.join(os.getcwd(), "sendspin.log"), delay=True)
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        logging.basicConfig(level=log_level, handlers=[handler])

    pairing_config = await pairing_store.get_pairing_config()
    if pairing_config.unpaired_access_enabled != args.unpaired_access:
        await pairing_store.store_pairing_config(
            replace(pairing_config, unpaired_access_enabled=args.unpaired_access)
        )
        LOGGER.info("Unpaired access %s", "enabled" if args.unpaired_access else "disabled")

    audio_device = resolve_audio_device(args.audio_device)

    volume_controller: VolumeController | None = None
    if args.hook_set_volume:
        LOGGER.info("Using hook-based external volume control via %s", args.hook_set_volume)
        volume_controller = HookVolumeController(args.hook_set_volume, settings)
    elif args.hardware_volume:
        # Try ALSA direct control first (works for hw: devices without PulseAudio).
        alsa_info = await alsa_volume_check_available(audio_device)
        if alsa_info is not None:
            card, element = alsa_info
            LOGGER.info(
                "Using ALSA mixer volume control: card %r, element %r",
                card,
                element,
            )
            volume_controller = AlsaVolumeController(card=card, element=element)
        elif await hw_volume_check_available(audio_device):
            # Fall back to PulseAudio for virtual devices or when ALSA has no mixer.
            volume_controller = HardwareVolumeController(audio_device)
        else:
            LOGGER.warning(
                "No volume control available for device %r "
                "(no ALSA mixer controls and PulseAudio/PipeWire not reachable), "
                "falling back to software volume control",
                audio_device.name,
            )
            args.hardware_volume = False

    # Handle daemon subcommand
    if args.command == "daemon":
        return await _run_daemon_mode(
            args, settings, audio_device, volume_controller, identity, pairing_store
        )

    from sendspin.tui.app import AppArgs, SendspinApp

    client_name = _resolve_client_name(args.name)

    app_args = AppArgs(
        audio_device=audio_device,
        url=args.url,
        url_from_settings=url_from_settings,
        identity=identity,
        pairing_store=pairing_store,
        client_name=client_name,
        settings=settings,
        output_delay_ms=args.output_delay_ms,
        use_mpris=args.use_mpris,
        preferred_format=_resolve_preferred_format(args.audio_format, audio_device),
        force_preferred_format=args.force_audio_format,
        volume_controller=volume_controller,
        max_volume=args.max_volume,
        keep_device_open=args.keep_device_open,
        hook_start=args.hook_start,
        hook_stop=args.hook_stop,
        manufacturer=args.manufacturer,
        product_name=args.product_name,
        interface=args.interface,
    )

    app = SendspinApp(app_args)
    return await app.run()


if __name__ == "__main__":
    raise SystemExit(main())
