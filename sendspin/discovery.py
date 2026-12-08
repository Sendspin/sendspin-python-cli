"""mDNS service discovery for Sendspin servers."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast
from urllib.parse import urlparse

if TYPE_CHECKING:
    from zeroconf import ServiceListener

from zeroconf.asyncio import AsyncServiceBrowser, AsyncZeroconf

from sendspin.utils import create_task

logger = logging.getLogger(__name__)


@dataclass
class DiscoveredServer:
    """Information about a discovered Sendspin server."""

    name: str
    url: str
    host: str
    port: int

    @classmethod
    def from_url(cls, name: str, url: str) -> DiscoveredServer:
        """Create a discovered server."""
        parts = urlparse(url)
        if parts.hostname is None:
            raise ValueError("URL contains no hostname")
        port = parts.port
        if port is None:
            port = 443 if parts.scheme in ("wss", "https") else 80
        return cls(
            name=name,
            url=url,
            host=parts.hostname,
            port=port,
        )


@dataclass
class DiscoveredClient:
    """Information about a discovered Sendspin client."""

    name: str
    url: str
    host: str
    port: int


SERVER_SERVICE_TYPE = "_sendspin-server._tcp.local."
CLIENT_SERVICE_TYPE = "_sendspin._tcp.local."
DEFAULT_PATH = "/sendspin"


def _txt_value(properties: dict[bytes, bytes | None], key: bytes) -> str:
    value = properties.get(key)
    return value.decode("utf-8", "ignore") if isinstance(value, bytes) else ""


def _build_service_url(host: str, port: int, properties: dict[bytes, bytes | None]) -> str:
    """Construct WebSocket URL from mDNS service info."""
    path = _txt_value(properties, b"path") or DEFAULT_PATH
    if not path.startswith("/"):
        path = "/" + path
    host_fmt = f"[{host}]" if ":" in host else host
    return f"ws://{host_fmt}:{port}{path}"


class _ServiceDiscoveryListener:
    """Listens for Sendspin server advertisements via mDNS."""

    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        self._next_result: asyncio.Future[DiscoveredServer] | None = None
        self._servers: dict[str, DiscoveredServer] = {}

    @property
    def servers(self) -> dict[str, DiscoveredServer]:
        """Get all discovered servers."""
        return self._servers

    async def wait_for_next(self) -> DiscoveredServer:
        """Wait for the first server to be discovered."""
        if self._next_result is None or self._next_result.done():
            self._next_result = self._loop.create_future()
        return await self._next_result

    async def _process_service_info(
        self, zeroconf: AsyncZeroconf, service_type: str, name: str
    ) -> None:
        """Extract and construct WebSocket URL from service info."""
        info = await zeroconf.async_get_service_info(service_type, name)
        if info is None or info.port is None:
            return
        addresses = info.parsed_addresses()
        if not addresses:
            return
        host = addresses[0]
        url = _build_service_url(host, info.port, info.properties)

        # Track this server
        self._servers[name] = DiscoveredServer(
            name=_txt_value(info.properties, b"name")
            or name.removesuffix(f".{SERVER_SERVICE_TYPE}"),
            url=url,
            host=host,
            port=info.port,
        )

        # Signal first server discovery
        if self._next_result and not self._next_result.done():
            self._next_result.set_result(self._servers[name])
            self._next_result = None

    def add_service(self, zeroconf: AsyncZeroconf, service_type: str, name: str) -> None:
        create_task(self._process_service_info(zeroconf, service_type, name), loop=self._loop)

    def update_service(self, zeroconf: AsyncZeroconf, service_type: str, name: str) -> None:
        create_task(self._process_service_info(zeroconf, service_type, name), loop=self._loop)

    def remove_service(self, _zeroconf: AsyncZeroconf, _service_type: str, name: str) -> None:
        """Handle service removal (server offline)."""
        self._servers.pop(name, None)


class ServiceDiscovery:
    """Manages continuous discovery of Sendspin servers via mDNS."""

    def __init__(self, interfaces: list[str] | None = None) -> None:
        """Initialize the service discovery manager.

        Args:
            interfaces: Optional list of IP addresses or interface names to restrict
                mDNS discovery to. If None, all interfaces are used.
        """
        self._interfaces = interfaces
        self._listener: _ServiceDiscoveryListener | None = None
        self._browser: AsyncServiceBrowser | None = None
        self._zeroconf: AsyncZeroconf | None = None

    async def start(self) -> None:
        """Start continuous discovery (keeps running until stop() is called)."""
        loop = asyncio.get_running_loop()
        self._listener = _ServiceDiscoveryListener(loop)
        if self._interfaces is not None:
            self._zeroconf = AsyncZeroconf(interfaces=self._interfaces)
        else:
            self._zeroconf = AsyncZeroconf()
        await self._zeroconf.__aenter__()

        try:
            self._browser = AsyncServiceBrowser(
                self._zeroconf.zeroconf,
                SERVER_SERVICE_TYPE,
                cast("ServiceListener", self._listener),
            )
        except Exception:
            await self.stop()
            raise

    async def wait_for_server(self) -> DiscoveredServer:
        """Wait indefinitely for a server to be discovered.

        Will return directly if a server is currently known.
        """
        if self._listener is None:
            raise RuntimeError("Discovery not started. Call start() first.")
        if servers := self.get_servers():
            return servers[0]
        return await self._listener.wait_for_next()

    def get_servers(self) -> list[DiscoveredServer]:
        """Get all discovered servers."""
        if self._listener is None:
            return []
        return list(self._listener.servers.values())

    async def stop(self) -> None:
        """Stop discovery and clean up resources."""
        if self._browser:
            await self._browser.async_cancel()
            self._browser = None
        if self._zeroconf:
            await self._zeroconf.__aexit__(None, None, None)
            self._zeroconf = None
        self._listener = None


async def discover_servers(
    discovery_time: float = 3.0,
    interfaces: list[str] | None = None,
) -> list[DiscoveredServer]:
    """Discover Sendspin servers on the network.

    Args:
        discovery_time: How long to wait for discovery in seconds.
        interfaces: Optional list of IP addresses or interface names to restrict
            mDNS discovery to. If None, all interfaces are used.

    Returns:
        List of discovered servers.
    """
    discovery = ServiceDiscovery(interfaces=interfaces)
    await discovery.start()
    try:
        await asyncio.sleep(discovery_time)
        return discovery.get_servers()
    finally:
        await discovery.stop()


class _ClientDiscoveryListener:
    """Listens for Sendspin client advertisements via mDNS."""

    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        self._clients: dict[str, DiscoveredClient] = {}

    @property
    def clients(self) -> dict[str, DiscoveredClient]:
        """Get all discovered clients."""
        return self._clients

    async def _process_service_info(
        self, zeroconf: AsyncZeroconf, service_type: str, name: str
    ) -> None:
        """Extract and construct WebSocket URL from service info."""
        info = await zeroconf.async_get_service_info(service_type, name)
        if info is None or info.port is None:
            return
        addresses = info.parsed_addresses()
        if not addresses:
            return
        host = addresses[0]
        url = _build_service_url(host, info.port, info.properties)

        # Track this client
        self._clients[name] = DiscoveredClient(
            name=_txt_value(info.properties, b"name")
            or name.removesuffix(f".{CLIENT_SERVICE_TYPE}"),
            url=url,
            host=host,
            port=info.port,
        )

    def add_service(self, zeroconf: AsyncZeroconf, service_type: str, name: str) -> None:
        create_task(self._process_service_info(zeroconf, service_type, name), loop=self._loop)

    def update_service(self, zeroconf: AsyncZeroconf, service_type: str, name: str) -> None:
        create_task(self._process_service_info(zeroconf, service_type, name), loop=self._loop)

    def remove_service(self, _zeroconf: AsyncZeroconf, _service_type: str, name: str) -> None:
        """Handle service removal (client offline)."""
        self._clients.pop(name, None)


async def discover_clients(
    discovery_time: float = 3.0,
    interfaces: list[str] | None = None,
) -> list[DiscoveredClient]:
    """Discover Sendspin clients and Chromecast devices on the network.

    Args:
        discovery_time: How long to wait for discovery in seconds.
        interfaces: Optional list of IP addresses or interface names to restrict
            mDNS discovery to. If None, all interfaces are used.

    Returns:
        List of discovered clients (Sendspin clients and Chromecast devices).
    """
    cast_browser_cls: type | None = None
    cast_listener_cls: type | None = None
    try:
        from pychromecast.discovery import CastBrowser, SimpleCastListener

        cast_browser_cls = CastBrowser
        cast_listener_cls = SimpleCastListener
    except ModuleNotFoundError as exc:
        if exc.name not in {"pychromecast", "pychromecast.discovery"}:
            raise
        logger.debug(
            "Chromecast discovery disabled because the optional cast extra is not installed"
        )

    loop = asyncio.get_running_loop()
    sendspin_listener = _ClientDiscoveryListener(loop)

    zc = AsyncZeroconf(interfaces=interfaces) if interfaces is not None else AsyncZeroconf()
    async with zc as zeroconf:
        chromecast_browser = None
        if cast_browser_cls is not None and cast_listener_cls is not None:
            # Start Chromecast discovery (non-blocking) when the optional dependency is present.
            chromecast_browser = cast_browser_cls(
                cast_listener_cls(),
                zeroconf.zeroconf,
            )
            chromecast_browser.start_discovery()

        try:
            # Browse Sendspin clients (non-blocking)
            sendspin_browser = AsyncServiceBrowser(
                zeroconf.zeroconf, CLIENT_SERVICE_TYPE, cast("ServiceListener", sendspin_listener)
            )

            # Wait for both discoveries to run
            await asyncio.sleep(discovery_time)

            await sendspin_browser.async_cancel()

            # Collect Chromecast results
            chromecast_clients: list[DiscoveredClient] = []
            if chromecast_browser is not None:
                for cc in chromecast_browser.devices.values():
                    host = cc.host
                    port = cc.port
                    name = cc.friendly_name or f"Chromecast ({host})"
                    host_fmt = f"[{host}]" if ":" in host else host
                    url = f"cast://{host_fmt}:{port}"
                    chromecast_clients.append(
                        DiscoveredClient(name=name, url=url, host=host, port=port)
                    )

            return [
                *sendspin_listener.clients.values(),
                *chromecast_clients,
            ]
        finally:
            if chromecast_browser is not None:
                chromecast_browser.stop_discovery()
