"""Tests for mDNS discovery."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from sendspin.discovery import (
    CLIENT_SERVICE_TYPE,
    SERVER_SERVICE_TYPE,
    _ClientDiscoveryListener,
    _ServiceDiscoveryListener,
)


class _FakeZeroconf:
    def __init__(self, properties: dict[bytes, bytes | None]) -> None:
        self._properties = properties

    async def async_get_service_info(self, _service_type: str, _name: str) -> Any:
        return SimpleNamespace(
            port=8927,
            properties=self._properties,
            parsed_addresses=lambda: ["192.168.1.10"],
        )


@pytest.mark.parametrize(
    ("properties", "expected_name"),
    [
        ({b"path": b"/sendspin", b"name": b"Living Room"}, "Living Room"),
        ({b"path": b"/sendspin", b"name": b""}, "device-id"),
        ({b"path": b"/sendspin"}, "device-id"),
    ],
)
@pytest.mark.parametrize(
    ("listener_cls", "service_type", "entries"),
    [
        (_ServiceDiscoveryListener, SERVER_SERVICE_TYPE, "servers"),
        (_ClientDiscoveryListener, CLIENT_SERVICE_TYPE, "clients"),
    ],
)
async def test_name_from_txt_record(
    listener_cls: type[_ServiceDiscoveryListener | _ClientDiscoveryListener],
    service_type: str,
    entries: str,
    properties: dict[bytes, bytes | None],
    expected_name: str,
) -> None:
    listener = listener_cls(asyncio.get_running_loop())
    instance = f"device-id.{service_type}"

    await listener._process_service_info(
        _FakeZeroconf(properties),  # type: ignore[arg-type]
        service_type,
        instance,
    )

    assert getattr(listener, entries)[instance].name == expected_name


async def test_wait_for_next_after_a_cancelled_wait() -> None:
    listener = _ServiceDiscoveryListener(asyncio.get_running_loop())
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(listener.wait_for_next(), 0.01)

    next_server = asyncio.ensure_future(listener.wait_for_next())
    await asyncio.sleep(0)
    await listener._process_service_info(
        _FakeZeroconf({b"path": b"/sendspin"}),  # type: ignore[arg-type]
        SERVER_SERVICE_TYPE,
        f"server-id.{SERVER_SERVICE_TYPE}",
    )

    assert (await next_server).url == "ws://192.168.1.10:8927/sendspin"
