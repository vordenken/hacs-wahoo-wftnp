"""Coordinator for Wahoo Kickr Core integration."""

from __future__ import annotations

import asyncio
import logging
import time
from datetime import timedelta
from typing import Any, Dict

from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant, callback
from homeassistant.helpers.event import async_call_later
from homeassistant.helpers.update_coordinator import DataUpdateCoordinator, UpdateFailed
from homeassistant.util import dt as dt_util

from .const import (
    CONF_HOST,
    CONF_LAST_SEEN_INTERVAL,
    CONF_NAME,
    CONF_PORT,
    CONF_SLEEP_TIMEOUT,
    CONF_UPDATE_THROTTLE,
    DEFAULT_LAST_SEEN_INTERVAL,
    DEFAULT_SLEEP_TIMEOUT,
    DEFAULT_UPDATE_THROTTLE,
)
from .wftnp import (
    FTMSControlPointError,
    INDOOR_BIKE_DATA_UUID,
    WFTNPClient,
    WFTNPError,
    parse_indoor_bike_data,
)

_LOGGER = logging.getLogger(__name__)

# Connected: how often the connection is checked.
CHECK_INTERVAL = timedelta(seconds=30)
# Disconnected: reconnect attempts back off exponentially between these bounds.
RECONNECT_INTERVAL_MIN = timedelta(seconds=10)
RECONNECT_INTERVAL_MAX = timedelta(minutes=5)
# A notification within this window proves the connection is alive, so the
# active probe (an extra request to the trainer) can be skipped.
LIVENESS_WINDOW = 30.0


def _has_activity(data: Dict[str, Any]) -> bool:
    for key in ("speed_kmh", "cadence_rpm", "power_w"):
        value = data.get(key)
        if value is None:
            continue
        try:
            if float(value) > 0:
                return True
        except (TypeError, ValueError):
            continue
    return False


class WahooKickrCoordinator(DataUpdateCoordinator[Dict[str, Any]]):
    """Handle connection and data for a single Kickr Core."""

    def __init__(self, hass: HomeAssistant, entry: ConfigEntry) -> None:
        entry_data = entry.data
        super().__init__(
            hass,
            _LOGGER,
            name=entry_data.get(CONF_NAME),
            update_interval=CHECK_INTERVAL,
        )
        self._host: str = entry_data[CONF_HOST]
        self._port: int = entry_data[CONF_PORT]

        self._client = WFTNPClient()
        self._lock = asyncio.Lock()
        self._connected = False
        self._has_control = False
        self._manufacturer = "Wahoo"
        self._model = "KICKR CORE"
        self._sleep_timeout = float(
            entry.options.get(CONF_SLEEP_TIMEOUT, DEFAULT_SLEEP_TIMEOUT)
        )
        self._last_seen_interval = float(
            entry.options.get(CONF_LAST_SEEN_INTERVAL, DEFAULT_LAST_SEEN_INTERVAL)
        )
        self._update_throttle = float(
            entry.options.get(CONF_UPDATE_THROTTLE, DEFAULT_UPDATE_THROTTLE)
        )
        self._manual_disconnect = False
        self._last_activity_monotonic = time.monotonic()
        self._last_publish_monotonic = 0.0
        self._last_seen_publish_monotonic = 0.0
        self._last_packet_monotonic = 0.0
        self._pending_data: Dict[str, Any] | None = None
        self._unsub_flush = None
        self._reconnect_delay: timedelta | None = None

    @property
    def host(self) -> str:
        return self._host

    @property
    def port(self) -> int:
        return self._port

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def manufacturer(self) -> str:
        return self._manufacturer

    @property
    def model(self) -> str:
        return self._model

    @property
    def is_manually_disconnected(self) -> bool:
        return self._manual_disconnect

    async def async_setup(self) -> None:
        async def on_notify(char_uuid, value: bytes) -> None:
            self._last_packet_monotonic = time.monotonic()
            if char_uuid == INDOOR_BIKE_DATA_UUID:
                data = parse_indoor_bike_data(value)
                if data:
                    await self._handle_indoor_bike_data(data)

        self._client.set_notification_callback(on_notify)
        try:
            await self._connect_and_init()
        except Exception as err:
            # The first refresh retries right away and reports the failure once.
            _LOGGER.debug("Initial connect failed: %s", err)

    async def _handle_indoor_bike_data(self, data: Dict[str, Any]) -> None:
        now = time.monotonic()
        has_activity = _has_activity(data)

        if not has_activity and self._is_sleeping(now, self._last_activity_monotonic):
            self._maybe_publish_last_seen(now)
            return

        if has_activity:
            self._last_activity_monotonic = now

        self._publish_active(data, now)

    def _is_sleeping(self, now: float, last_activity_monotonic: float) -> bool:
        if self._sleep_timeout <= 0:
            return False
        return (now - last_activity_monotonic) >= self._sleep_timeout

    def _maybe_publish_last_seen(self, now: float) -> None:
        # 0 disables the idle heartbeat: last_seen then only moves on activity.
        if self._last_seen_interval <= 0:
            return
        if (now - self._last_seen_publish_monotonic) < self._last_seen_interval:
            return
        self._last_seen_publish_monotonic = now
        updated = dict(self.data or {})
        updated["last_seen"] = dt_util.utcnow()
        self.async_set_updated_data(updated)

    def _publish_active(self, data: Dict[str, Any], now: float) -> None:
        updated = dict(self._pending_data or self.data or {})
        updated.update(data)
        updated["last_seen"] = dt_util.utcnow()

        remaining = self._update_throttle - (now - self._last_publish_monotonic)
        if self._update_throttle and remaining > 0:
            # Keep the newest values and publish them when the throttle window
            # ends, so the final reading (e.g. 0 W after a ride) is never lost.
            self._pending_data = updated
            if self._unsub_flush is None:
                self._unsub_flush = async_call_later(
                    self.hass, remaining, self._flush_pending
                )
            return

        self._publish(updated, now)

    def _publish(self, data: Dict[str, Any], now: float) -> None:
        self._cancel_flush()
        self._pending_data = None
        self._last_publish_monotonic = now
        self._last_seen_publish_monotonic = now
        self.async_set_updated_data(data)

    @callback
    def _flush_pending(self, _now) -> None:
        self._unsub_flush = None
        if self._pending_data is not None:
            self._publish(self._pending_data, time.monotonic())

    def _cancel_flush(self) -> None:
        if self._unsub_flush is not None:
            self._unsub_flush()
            self._unsub_flush = None

    async def _async_update_data(self) -> Dict[str, Any]:
        """Update data and maintain connection health."""
        _LOGGER.debug(
            "Periodic check tick (connected=%s host=%s port=%s)",
            self._connected,
            self._host,
            self._port,
        )
        async with self._lock:
            if self._manual_disconnect:
                if self._connected:
                    await self._client.close()
                    self._connected = False
                    self._has_control = False
                return self.data or {}

            if not self._connected:
                await self._attempt_reconnect()
            else:
                await self._verify_connection()

        return self.data or {}

    async def _verify_connection(self) -> None:
        """Verify connection is alive and reconnect if needed."""
        if not self._client.is_receiving:
            _LOGGER.debug("Receive loop stopped; reconnecting")
        elif time.monotonic() - self._last_packet_monotonic < LIVENESS_WINDOW:
            return
        else:
            try:
                await asyncio.wait_for(self._client.discover_services(), timeout=3.0)
                return
            except Exception as err:  # includes asyncio.TimeoutError
                _LOGGER.debug("Connection check failed; reconnecting: %r", err)

        self._connected = False
        await self._client.close()
        await self._attempt_reconnect()

    async def _attempt_reconnect(self) -> None:
        """Attempt to reconnect and raise UpdateFailed on error.

        Failures are only logged at debug level here: DataUpdateCoordinator
        already logs the first failure and the recovery once, which keeps the
        log quiet while the trainer is switched off.
        """
        try:
            await self._connect_and_init()
        except Exception as err:
            self._reconnect_delay = (
                RECONNECT_INTERVAL_MIN
                if self._reconnect_delay is None
                else min(self._reconnect_delay * 2, RECONNECT_INTERVAL_MAX)
            )
            self.update_interval = self._reconnect_delay
            _LOGGER.debug(
                "Reconnect failed, next attempt in %s: %s", self.update_interval, err
            )
            raise UpdateFailed(f"Reconnect failed: {err}") from err

    async def _ensure_control(self) -> None:
        """Ensure we have control of the trainer. Request it if needed."""
        await self._ensure_connected()

        if self._has_control:
            return

        _LOGGER.info("Requesting control of trainer")
        try:
            await self._client.request_control()
            await self._client.start_training()
            self._has_control = True
            _LOGGER.info("Successfully acquired control of trainer")
        except FTMSControlPointError as err:
            _LOGGER.error("Control point refused training control: %s", err)
            raise RuntimeError(f"Failed to acquire control: {err}") from err
        except WFTNPError as err:
            _LOGGER.error("Control point handshake failed: %s", err)
            raise RuntimeError(f"Failed to acquire control: {err}") from err

    async def _ensure_connected(self) -> None:
        if self._manual_disconnect:
            raise RuntimeError(
                "Trainer is manually disconnected; re-enable connection in the UI first"
            )
        if self._connected:
            return
        await self._connect_and_init()

    async def async_disconnect(self) -> None:
        async with self._lock:
            self._manual_disconnect = True
            self._has_control = False

            if self._connected:
                await self._client.close()
                self._connected = False

        self.async_update_listeners()

    async def async_connect(self) -> None:
        async with self._lock:
            self._manual_disconnect = False
            if not self._connected:
                await self._connect_and_init()

        # Clear a previous failure right away instead of waiting for the next check.
        await self.async_request_refresh()
        self.async_update_listeners()

    async def async_shutdown(self) -> None:
        self._cancel_flush()
        await self._client.close()
        self._connected = False
        self._manual_disconnect = False

    async def _connect_and_init(self) -> None:
        try:
            if self._connected:
                await self._client.close()
                self._connected = False
            await self._client.connect(self._host, self._port)
            await self._client.ftms_init(
                subscribe_indoor_bike_data=True, subscribe_status=False
            )
            await self._refresh_device_metadata()
            self._connected = True
            self._last_packet_monotonic = time.monotonic()
            self._reconnect_delay = None
            self.update_interval = CHECK_INTERVAL
            _LOGGER.debug(
                "Connected in monitoring mode - control will be requested when needed"
            )
            self._has_control = False
        except Exception as err:  # broad to surface in config flow
            _LOGGER.debug(
                "Failed to connect to Kickr Core at %s:%s: %s",
                self._host,
                self._port,
                err,
            )
            await self._client.close()
            self._connected = False
            raise

    async def _refresh_device_metadata(self) -> None:
        """Best-effort read of manufacturer/model from hardware."""
        try:
            manufacturer, model = await self._client.read_device_information()
        except Exception as err:
            _LOGGER.debug("Could not read hardware device metadata: %s", err)
            return

        if manufacturer:
            self._manufacturer = manufacturer
        if model:
            self._model = model

    async def async_set_erg_watts(self, watts: int) -> None:
        async with self._lock:
            await self._ensure_control()
            await self._client.set_erg_watts(watts)

    async def async_set_grade(
        self,
        grade_percent: float,
        wind_mps: float = 0.0,
        crr: float = 0.0040,
        cw: float = 0.510,
    ) -> None:
        async with self._lock:
            await self._ensure_control()
            await self._client.set_grade(
                grade_percent,
                wind_mps=wind_mps,
                crr=crr,
                cw=cw,
            )

    async def async_request_control(self) -> None:
        async with self._lock:
            await self._ensure_control()

    async def async_reset(self) -> None:
        async with self._lock:
            await self._ensure_control()
            await self._client.reset()

    async def async_start_training(self) -> None:
        async with self._lock:
            await self._ensure_control()

    async def async_stop_training(self) -> None:
        async with self._lock:
            await self._ensure_control()
            await self._client.stop_training()
