## Project Overview

Sendspin CLI is a synchronized audio player client for the [Sendspin Protocol](https://github.com/Sendspin/website/blob/main/src/spec.md). It connects to Sendspin servers via WebSocket, receives time-synchronized audio streams, and plays them back with precise timing to enable multi-room synchronized audio.

It has three modes: two players, the TUI (`sendspin`) and the daemon (`sendspin daemon`), and a server, `sendspin serve`, called **Sendspin Party** in the README. Serve mode streams a file or URL to nearby clients and to browsers through an embedded web player. It runs on the server side of aiosendspin, so it breaks in different ways than the players. Test it whenever aiosendspin or the protocol changes.

**Note**: If uncertain about how something in Sendspin is supposed to work, fetch and refer to the [protocol specification](https://github.com/Sendspin/website/blob/main/src/spec.md) for authoritative implementation details.

## Architecture

```
                            cli.py (main entry)
                                    │
                    ┌───────────────┼───────────────┐
                    │                               │
                    ▼                               ▼
              ┌──────────┐                    ┌──────────┐
              │   tui/   │                    │ daemon/  │
              └──────────┘                    └──────────┘
                    │                               │
        ┌───────────┼───────────┐                   │
        │           │           │                   │
        ▼           ▼           ▼                   ▼
┌────────────┐ ┌─────────┐ ┌─────────┐      ┌─────────────┐
│ keyboard   │ │   ui    │ │   app   │      │   daemon    │
│            │ │         │ │         │      │             │
│ - Keys     │ │ - TUI   │ │ - State │      │ - Headless  │
│ - Commands │ │ - Panel │ │ - Tasks │      │ - Signals   │
└────────────┘ └─────────┘ └─────────┘      └─────────────┘
        │           │           │                   │
        └───────────┼───────────┴───────────────────┘
                    │
        ┌───────────┼───────────────────┐
        │           │                   │
        ▼           ▼                   ▼
┌─────────────┐ ┌───────────────┐ ┌──────────────┐
│ audio.py    │ │ discovery.py  │ │ aiosendspin  │
│             │ │               │ │ (external)   │
│ - Playback  │ │ - mDNS        │ │              │
│ - Time sync │ │ - Servers     │ │ - WebSocket  │
└─────────────┘ └───────────────┘ └──────────────┘
```

Server mode (`sendspin serve`, Sendspin Party) is a separate path from `cli.py`:

```
              cli.py serve
                    │
                    ▼
┌───────────────────────────────┐      ┌────────────────────┐
│ serve/__init__.py             │      │ serve/server.py    │
│                               │      │                    │
│ - Decoding (source.py)        │─────▶│ - aiosendspin      │
│ - Workers (coordinator.py,    │      │   SendspinServer   │
│   worker.py, ipc.py)          │      │ - Web player at /  │
│ - Chromecast (chromecast.py)  │      │ - Party pairing    │
└───────────────────────────────┘      └────────────────────┘
                                                 │
                                                 ▼
                                       ┌────────────────────┐
                                       │ serve/web/         │
                                       │                    │
                                       │ - Browser player   │
                                       │ - sendspin-js (CDN)│
                                       └────────────────────┘
```

## File Responsibilities

### `README.md`
Project documentation, installation instructions, usage guide (including command line arguments), configuration options.

### `sendspin/cli.py`
Main entry point and orchestrator. Responsibilities:
- **Argument parsing**: Commands (`serve`, `daemon`), flags (`--url`, `--name`, `--id`, `--audio-device`, `--output-delay-ms`)
- **Command routing**: Routes to appropriate mode (TUI app, daemon, or server)
- **Device enumeration**: Lists audio devices and servers via `audio-devices list` and `servers list` subcommands
- **Backward compatibility**: Handles deprecated `--headless` and `--static-delay-ms` flags with warnings

### `sendspin/tui/` (TUI Mode Package)
Interactive terminal UI mode with keyboard control.

#### `sendspin/tui/app.py`
TUI mode application logic. Responsibilities:
- **Service discovery**: mDNS discovery of Sendspin servers
- **Connection management**: `ConnectionManager` handles reconnection with exponential backoff
- **State management**: `AppState` dataclass mirrors server state (playback, metadata, volume)
- **Audio stream handling**: `AudioStreamHandler` bridges between client and `AudioPlayer`
- **Event callbacks**: Routes server messages to appropriate handlers (metadata, group updates, commands)
- **UI coordination**: Manages `SendspinUI` and keyboard input loop

#### `sendspin/tui/keyboard.py`
Keyboard input handling for interactive control. Responsibilities:
- **Key capture**: Uses `readchar` library for single-keypress detection
- **Command parsing**: `CommandHandler` class parses and executes commands
- **Media commands**: play, pause, stop, next, previous, shuffle, repeat modes, switch group
- **Volume control**: Group volume (`vol+`/`vol-`/`mute`) and player volume (`pvol+`/`pvol-`/`pmute`)
- **Delay adjustment**: Real-time output delay adjustment via `delay` command
- **Keyboard shortcuts**: Arrow keys (prev/next/volume), space (toggle), m (mute), g (switch group), q (quit)

#### `sendspin/tui/ui.py`
Rich-based terminal UI for visual feedback. Responsibilities:
- **Now Playing panel**: Track title, artist, album with playback shortcuts
- **Volume panel**: Group and player volume with mute indicators
- **Progress bar**: Real-time track progress with interpolation during playback
- **Status line**: Connection status and quit shortcut
- **Shortcut highlighting**: Visual feedback when shortcuts are pressed (0.15s highlight)
- **State management**: `UIState` dataclass for all display state

### `sendspin/daemon/` (Daemon Mode Package)
Headless operation mode for background services.

#### `sendspin/daemon/daemon.py`
Daemon mode for headless operation (via `sendspin daemon` or deprecated `--headless`). Responsibilities:
- **Headless operation**: Runs without UI or keyboard input
- **Service discovery**: Same mDNS discovery as TUI mode
- **Connection management**: Reuses `ConnectionManager` from `tui/app.py`
- **Audio playback**: Same synchronized audio playback
- **Event logging**: Prints events to stdout instead of UI
- **Signal handling**: SIGINT/SIGTERM for graceful shutdown

### `sendspin/serve/` (Server Mode Package, "Sendspin Party")
Runs a Sendspin server that plays one audio file or URL in a loop to every client that connects. Responsibilities:
- **`__init__.py`**: `run_server()` starts the server, streams the source into a group, prints the share URL and a QR code, and connects to `--client` URLs, including Chromecasts (`cast://`). `run_server_multi()` hands `--workers` mode to the coordinator
- **`server.py`**: `SendspinPlayerServer`, an aiosendspin `SendspinServer` that also serves the web player at `/` and a listener count at `/api/status`. `PartyPairingStore` approves every client for unpaired playback, since anyone who opens the page may listen. With `--allow-unencrypted`, `SendspinPlayerServer` uses aiosendspin's `InMemoryServerPairingStore` instead and approves encrypted clients only while they are connected
- **`source.py`**: Decodes local files and URLs to PCM with PyAV (`av`)
- **`coordinator.py`, `worker.py`, `ipc.py`**: `--workers N` mode. The coordinator decodes once and fans timestamped PCM out to worker processes on consecutive ports, for the user to put behind a reverse proxy
- **`chromecast.py`**: Casts the Sendspin receiver app to a Chromecast and points it at this server (optional `cast` extra)
- **`web/`**: `index.html`, `app.js` and `styles.css` for the browser player. `app.js` loads `@sendspin/sendspin-js` from a CDN at a pinned version, which must speak the same protocol version as the pinned aiosendspin, including encryption

### `sendspin/audio_devices.py`
Audio device resolution, format detection and ALSA device listing. Responsibilities:
- **Format detection**: Lists the formats the output device takes, all stereo and mono formats before the 5.1 and 7.1 formats, so a server that takes the first format never sends 5.1 or 7.1. PortAudio's own PulseAudio devices get no 5.1 or 7.1, as libpulse's default channel map has none
- **Channel order**: `output_channel_order()` gives the order in which an ALSA or Core Audio device takes the channels of a 5.1 or 7.1 stream, when that differs from the FLAC order Sendspin uses
- **Device resolution**: Resolves `--audio-device` argument by index, name prefix, or raw ALSA device name (via `resolve_audio_device()`)
- **ALSA device listing**: Enumerates ALSA PCM devices via `aplay -L` for display in `sendspin audio-devices list`
- **ALSA device fallback**: Opens ALSA plugin devices (dmix, plug) not enumerated by PortAudio, using safe defaults if PortAudio can't query device info

### `sendspin/coreaudio.py`
Reads the channel labels of a macOS output device from the CoreAudio framework with `ctypes`. It imports on every platform and returns None where the framework is missing.

### `sendspin/audio.py`
Time-synchronized audio playback engine. Responsibilities:
- **Audio output**: Uses `sounddevice` (PortAudio) for low-latency playback
- **Time synchronization**: DAC-to-loop time calibration for precise playback timing
- **Channel order**: Puts the channels of each chunk in the order the device takes them before queueing it
- **Buffer management**: Queue-based buffering with gap/overlap handling
- **Stream clear**: `clear()` drops all queued audio and schedules a fresh start. `clear_from()` handles a `stream/clear` with `from_timestamp`: it drops only the queued chunks from that server time on, so the audio before it plays on in sync and the server's replacement continues it. When the output ran out of audio before the replacement came, the replacement starts afresh at its own time
- **Sync correction**: Sample drop/insert for drift correction (Kalman-filtered)
- **Playback state machine**: INITIALIZING → WAITING_FOR_START → PLAYING → REANCHORING
- **Volume control**: Software volume with power curve for natural control

### `sendspin/__init__.py`
Package entry point, exports `main` from `cli.py`.

## Key Dependencies

- **aiosendspin**: Async Sendspin protocol library. The players use its client, and serve mode uses its server
- **sendspin-js**: Browser Sendspin player used by the serve web player, loaded from a CDN in `serve/web/app.js`
- **av** (PyAV): Decodes FLAC streams for the players and serve mode's audio sources
- **sounddevice**: PortAudio wrapper for audio I/O
- **rich**: Terminal UI rendering
- **readchar**: Cross-platform keyboard input
- **zeroconf**: mDNS service discovery
- **aiosendspin-mpris**: Linux desktop media controls. Optional (`mpris` extra), so import it only through `load_mpris()` in `sendspin/mpris.py`. `scripts/setup.sh` installs it
- **numpy**: Audio sample processing

## Common Tasks

### Running the player
```bash
uv run sendspin                                # TUI mode with auto-discovery
uv run sendspin --url ws://host:port/sendspin  # TUI mode with direct connection
uv run sendspin daemon                         # Daemon mode (headless) with auto-discovery
uv run sendspin daemon --url ws://host:port/sendspin  # Daemon mode with direct connection
uv run sendspin serve --demo                   # Server mode (Sendspin Party); open the printed URL in a browser
```

### Bumping aiosendspin (or any protocol change)
Every mode depends on aiosendspin, and each in its own way. Check them all:
1. **Players:** run the TUI and the daemon against a real server (Music Assistant), including pairing, track changes, the visualizer toggle (`v`) and the output delay.
2. **Server-initiated daemon with two servers:** run `sendspin daemon` without `--url`, and while one server plays, connect a second one (`sendspin serve --demo --client ws://<daemon host>:8928/sendspin` works). The daemon log should show `Switching to server` or `Incoming connection was not admitted`, and no errors.
3. **Serve mode:** run `sendspin serve --demo`, open the web player in a browser and confirm it plays. Check the server log for refused connections and the browser console for errors. If the protocol changed, update the pinned sendspin-js version in `serve/web/app.js` to match, and raise the `app.js?v=` number in `serve/web/index.html` so browsers load the new file.
4. **Run `uv run mypy sendspin` and `uv run pytest`:** mypy reports each removed or renamed name the CLI imports or calls, also in `sendspin/serve/`. Also check the methods the CLI overrides, like the pairing store methods in `PartyPairingStore`: aiosendspin stops calling an override whose name changed, and mypy only notices when the override calls `super()`.
5. **aiosendspin-mpris** (the optional `mpris` extra): it depends on aiosendspin too, caps its version, and mypy doesn't check it. Grep its installed source for the names the new aiosendspin removed, and bump it when it uses one.

### Development commands
```bash
uv run ruff check --fix .    # Lint and auto-fix
uv run ruff format .         # Format
uv run mypy sendspin         # Type check
```

### Before pushing commits
Run pre-commit before pushing any commit to ensure it is valid:
```bash
uv run pre-commit run --all-files
```

### Adding a new keyboard shortcut
1. Add key handler in `tui/keyboard.py` `keyboard_loop()` function
2. Add UI highlight call: `ui.highlight_shortcut("shortcut_name")`
3. Execute command via `handler.execute("command")`
4. Update shortcut display in `tui/ui.py` `_build_now_playing_panel()` or relevant panel

### Adding a new media command
1. Check if `MediaCommand` enum in aiosendspin supports it
2. Add command alias in `CommandHandler.execute()` in `tui/keyboard.py`
3. Command is sent via `client.send_group_command(MediaCommand.XXX)`

### Adding a new configuration option (CLI + settings file)
Options should be configurable via both CLI flags and the settings file, with CLI taking precedence.

1. **Add to `Settings` dataclass** in `sendspin/settings.py`:
   - Add field with default value (e.g., `use_mpris: bool = True`)
   - Add to `to_dict()` return value
   - Add to `from_dict()` with `data.get("field_name", default)`

2. **Add property to `SettingsManager`** in `sendspin/settings.py`:
   - Add `@property` that returns `self._settings.field_name`
   - Optionally add to `update()` method if it should be changeable at runtime

3. **Add CLI argument** in `sendspin/cli.py` `parse_args()`:
   - Add to both `daemon_parser` and main `parser` if applicable to both modes
   - Use `action="store_true"` for boolean flags

4. **Apply settings default** in `_apply_settings_defaults()`:
   - Compute final value: `args.option = <cli_value> or settings.option`
   - For disable flags: `args.use_x = not args.disable_x and settings.use_x`

5. **Add to Args dataclasses**:
   - Add field to `DaemonArgs` in `daemon/daemon.py`
   - Add field to `AppArgs` in `tui/app.py`

6. **Pass to apps** in `cli.py`:
   - Add `option=args.option` when creating `DaemonArgs` and `AppArgs`

7. **Use in daemon/TUI**:
   - Access via `self._args.option`

8. **Document** in `README.md` (required for user-facing features):
   - Add to example config JSON
   - Add to settings table
   - Add usage section if the feature warrants explanation

**Important:** All new user-facing features (CLI options, settings, commands) must be documented in `README.md`.
