"""Coordinator tests for Wahoo WFTNP."""

from __future__ import annotations

import logging
import time
from datetime import timedelta
from unittest.mock import AsyncMock, PropertyMock, patch

import pytest

from homeassistant.core import HomeAssistant

from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.wahoo_wftnp.const import (
    CONF_HOST,
    CONF_LAST_SEEN_INTERVAL,
    CONF_NAME,
    CONF_PORT,
    CONF_SLEEP_TIMEOUT,
    CONF_UPDATE_THROTTLE,
    DOMAIN,
)
from custom_components.wahoo_wftnp.coordinator import WahooKickrCoordinator

pytestmark = pytest.mark.asyncio


async def test_idle_packets_do_not_reset_activity_timer(hass: HomeAssistant) -> None:
    """Idle packets should eventually trigger sleep mode."""
    entry = MockConfigEntry(
        domain=DOMAIN,
        title="KICKR CORE",
        data={
            CONF_HOST: "host.docker.internal",
            CONF_PORT: 36866,
            CONF_NAME: "KICKR CORE",
        },
        options={
            CONF_SLEEP_TIMEOUT: 10,
            CONF_LAST_SEEN_INTERVAL: 1,
            CONF_UPDATE_THROTTLE: 0,
        },
    )
    coordinator = WahooKickrCoordinator(hass, entry)
    coordinator._last_activity_monotonic = 0.0
    coordinator.async_set_updated_data(
        {
            "speed_kmh": 1.0,
            "cadence_rpm": 85.0,
            "power_w": 220.0,
        }
    )

    idle_packet = {"speed_kmh": 0.0, "cadence_rpm": 0.0, "power_w": 0.0}
    with patch(
        "custom_components.wahoo_wftnp.coordinator.time.monotonic",
        side_effect=[5.0, 9.0, 12.0],
    ):
        await coordinator._handle_indoor_bike_data(idle_packet)
        await coordinator._handle_indoor_bike_data(idle_packet)
        await coordinator._handle_indoor_bike_data(idle_packet)

    assert coordinator._last_activity_monotonic == 0.0
    assert coordinator._last_publish_monotonic == 9.0
    assert coordinator._last_seen_publish_monotonic == 12.0


async def test_manual_disconnect_sets_state_and_closes_client(
    hass: HomeAssistant,
) -> None:
    entry = MockConfigEntry(
        domain=DOMAIN,
        title="KICKR CORE",
        data={
            CONF_HOST: "host.docker.internal",
            CONF_PORT: 36866,
            CONF_NAME: "KICKR CORE",
        },
        options={},
    )
    coordinator = WahooKickrCoordinator(hass, entry)
    coordinator._connected = True
    coordinator._client.close = AsyncMock()

    await coordinator.async_disconnect()

    coordinator._client.close.assert_awaited_once()
    assert coordinator.is_connected is False
    assert coordinator.is_manually_disconnected is True


async def test_manual_disconnect_skips_background_reconnect(
    hass: HomeAssistant,
) -> None:
    entry = MockConfigEntry(
        domain=DOMAIN,
        title="KICKR CORE",
        data={
            CONF_HOST: "host.docker.internal",
            CONF_PORT: 36866,
            CONF_NAME: "KICKR CORE",
        },
        options={},
    )
    coordinator = WahooKickrCoordinator(hass, entry)
    coordinator._connected = False
    coordinator._manual_disconnect = True

    with patch.object(coordinator, "_attempt_reconnect", new=AsyncMock()) as reconnect:
        result = await coordinator._async_update_data()

    reconnect.assert_not_awaited()
    assert result == {}


async def test_manual_connect_reconnects_when_disconnected(
    hass: HomeAssistant,
) -> None:
    entry = MockConfigEntry(
        domain=DOMAIN,
        title="KICKR CORE",
        data={
            CONF_HOST: "host.docker.internal",
            CONF_PORT: 36866,
            CONF_NAME: "KICKR CORE",
        },
        options={},
    )
    coordinator = WahooKickrCoordinator(hass, entry)
    coordinator._connected = False
    coordinator._manual_disconnect = True

    def _connected() -> None:
        coordinator._connected = True
        coordinator._last_packet_monotonic = time.monotonic()

    with (
        patch.object(
            coordinator, "_connect_and_init", new=AsyncMock(side_effect=_connected)
        ) as connect_init,
        patch.object(
            type(coordinator._client),
            "is_receiving",
            new=PropertyMock(return_value=True),
        ),
    ):
        await coordinator.async_connect()

    connect_init.assert_awaited_once()
    assert coordinator.is_manually_disconnected is False


async def test_control_request_fails_when_manually_disconnected(
    hass: HomeAssistant,
) -> None:
    entry = MockConfigEntry(
        domain=DOMAIN,
        title="KICKR CORE",
        data={
            CONF_HOST: "host.docker.internal",
            CONF_PORT: 36866,
            CONF_NAME: "KICKR CORE",
        },
        options={},
    )
    coordinator = WahooKickrCoordinator(hass, entry)
    coordinator._manual_disconnect = True
    coordinator._connected = False

    with pytest.raises(RuntimeError, match="manually disconnected"):
        await coordinator.async_request_control()


def _make_coordinator(hass: HomeAssistant, **options) -> WahooKickrCoordinator:
    entry = MockConfigEntry(
        domain=DOMAIN,
        title="KICKR CORE",
        data={
            CONF_HOST: "host.docker.internal",
            CONF_PORT: 36866,
            CONF_NAME: "KICKR CORE",
        },
        options=options,
    )
    return WahooKickrCoordinator(hass, entry)


async def test_unreachable_trainer_backs_off_and_logs_once(
    hass: HomeAssistant, caplog: pytest.LogCaptureFixture
) -> None:
    coordinator = _make_coordinator(hass)
    coordinator._client.connect = AsyncMock(side_effect=OSError(111, "refused"))
    coordinator._client.close = AsyncMock()
    caplog.set_level(logging.INFO)

    intervals = []
    for _ in range(7):
        await coordinator.async_refresh()
        intervals.append(coordinator.update_interval.total_seconds())

    assert intervals == [10, 20, 40, 80, 160, 300, 300]
    problems = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(problems) == 1

    caplog.clear()
    coordinator._client.connect = AsyncMock()
    coordinator._client.ftms_init = AsyncMock()
    coordinator._client.read_device_information = AsyncMock(return_value=(None, None))
    await coordinator.async_refresh()

    assert coordinator.update_interval == timedelta(seconds=30)
    assert "recovered" in caplog.text
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


@pytest.mark.parametrize(
    ("seconds_since_packet", "probed"), [(5.0, False), (60.0, True)]
)
async def test_connection_probe_only_when_trainer_is_silent(
    hass: HomeAssistant, seconds_since_packet: float, probed: bool
) -> None:
    coordinator = _make_coordinator(hass)
    coordinator._connected = True
    coordinator._last_packet_monotonic = 1000.0
    coordinator._client.discover_services = AsyncMock(return_value=[])

    with (
        patch.object(
            type(coordinator._client),
            "is_receiving",
            new=PropertyMock(return_value=True),
        ),
        patch(
            "custom_components.wahoo_wftnp.coordinator.time.monotonic",
            return_value=1000.0 + seconds_since_packet,
        ),
    ):
        await coordinator._async_update_data()

    assert coordinator._client.discover_services.await_count == (1 if probed else 0)
    assert coordinator.is_connected is True


async def test_stopped_receive_loop_triggers_reconnect(hass: HomeAssistant) -> None:
    coordinator = _make_coordinator(hass)
    coordinator._connected = True
    coordinator._client.close = AsyncMock()

    with patch.object(coordinator, "_attempt_reconnect", new=AsyncMock()) as reconnect:
        await coordinator._async_update_data()

    reconnect.assert_awaited_once()
    assert coordinator.is_connected is False


async def test_sleeping_trainer_does_not_update_last_seen_by_default(
    hass: HomeAssistant,
) -> None:
    coordinator = _make_coordinator(hass)
    coordinator._last_activity_monotonic = 0.0
    coordinator.async_set_updated_data({"power_w": 0.0})
    published = []
    coordinator.async_add_listener(lambda: published.append(dict(coordinator.data)))

    idle_packet = {"speed_kmh": 0.0, "cadence_rpm": 0.0, "power_w": 0.0}
    with patch(
        "custom_components.wahoo_wftnp.coordinator.time.monotonic",
        side_effect=[100.0, 500.0, 5000.0],
    ):
        for _ in range(3):
            await coordinator._handle_indoor_bike_data(idle_packet)

    assert published == []


async def test_throttled_values_are_published_after_window(
    hass: HomeAssistant,
) -> None:
    coordinator = _make_coordinator(hass, **{CONF_UPDATE_THROTTLE: 5})
    coordinator.async_set_updated_data({})

    with (
        patch(
            "custom_components.wahoo_wftnp.coordinator.time.monotonic",
            side_effect=[100.0, 101.0, 102.0, 106.0],
        ),
        patch(
            "custom_components.wahoo_wftnp.coordinator.async_call_later"
        ) as call_later,
    ):
        await coordinator._handle_indoor_bike_data({"power_w": 200.0})
        await coordinator._handle_indoor_bike_data({"power_w": 150.0})
        await coordinator._handle_indoor_bike_data({"power_w": 0.0})

        assert coordinator.data["power_w"] == 200.0
        call_later.assert_called_once()
        _, delay, flush = call_later.call_args.args
        assert delay == 4.0

        flush(None)

    assert coordinator.data["power_w"] == 0.0
