"""Tests for mDNS server discovery."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from sendspin.discovery import SERVER_SERVICE_TYPE, _ServiceDiscoveryListener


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
        ({b"path": b"/sendspin"}, "server-id"),
    ],
)
async def test_server_name_from_txt_record(
    properties: dict[bytes, bytes | None], expected_name: str
) -> None:
    listener = _ServiceDiscoveryListener(asyncio.get_running_loop())
    instance = f"server-id.{SERVER_SERVICE_TYPE}"

    await listener._process_service_info(
        _FakeZeroconf(properties),  # type: ignore[arg-type]
        SERVER_SERVICE_TYPE,
        instance,
    )

    assert listener.servers[instance].name == expected_name
