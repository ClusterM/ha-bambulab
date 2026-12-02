"""reset_filament checks: run in a Home Assistant Python environment.

These tests skip when Home Assistant is absent and make no MQTT connection:
the published command is captured from a mocked client.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

pytest.importorskip("homeassistant")

from custom_components.bambu_lab import coordinator as coordinator_module
from custom_components.bambu_lab.const import DOMAIN
from custom_components.bambu_lab.coordinator import BambuDataUpdateCoordinator
from custom_components.bambu_lab.pybambu.const import Features


def _publish_reset_filament(unique_id: str, device_id: str, *, ams: bool) -> list:
    """Call reset_filament on a coordinator and return what it published."""
    printer_device = SimpleNamespace(id="printer-device")
    spool_device = SimpleNamespace(
        id="spool-device",
        via_device_id=printer_device.id,
        identifiers={(DOMAIN, device_id)},
    )
    entity_entry = SimpleNamespace(device_id=spool_device.id, unique_id=unique_id)
    entity_reg = MagicMock()
    entity_reg.async_get.return_value = entity_entry
    device_reg = MagicMock()
    device_reg.async_get.return_value = spool_device

    coordinator = object.__new__(BambuDataUpdateCoordinator)
    coordinator._hass = MagicMock()
    coordinator.config_entry = SimpleNamespace(
        data={"serial": "SERIAL", "device_type": "X1C"}
    )
    coordinator.client = MagicMock()
    coordinator.get_ha_printer_device = lambda: printer_device
    model = coordinator.client.get_device()
    model.supports_feature.side_effect = lambda feature: ams and feature == Features.AMS
    model.ams.data = {
        0: SimpleNamespace(tray=[SimpleNamespace(empty=False, exists=True)] * 4)
    }
    coordinator._get_ams_and_tray_index_from_entity_entry = lambda device, entry: (0, 1)

    with (
        patch.object(
            coordinator_module.entity_registry, "async_get", return_value=entity_reg
        ),
        patch.object(
            coordinator_module.device_registry, "async_get", return_value=device_reg
        ),
    ):
        coordinator._service_call_reset_filament({"entity_id": "sensor.spool"})

    return [call.args[0]["print"] for call in coordinator.client.publish.call_args_list]


def _assert_blank_filament(command: dict):
    # What Bambu Studio sends when the filament settings of a slot are reset.
    assert command["command"] == "ams_filament_setting"
    assert command["tray_info_idx"] == ""
    assert command["tray_type"] == ""
    assert command["tray_color"] == "FFFFFF00"
    assert command["nozzle_temp_min"] == 0
    assert command["nozzle_temp_max"] == 0
    assert "color" not in command


def test_reset_filament_on_the_external_spool():
    published = _publish_reset_filament(
        "X1C_SERIAL_ExternalSpool_external_spool", "SERIAL_ExternalSpool", ams=False
    )

    assert len(published) == 1
    command = published[0]
    _assert_blank_filament(command)
    assert command["ams_id"] == 255
    assert command["tray_id"] == 254
    assert command["slot_id"] == 0


def test_reset_filament_on_an_ams_tray():
    published = _publish_reset_filament(
        "X1C_SERIAL_AMS_AMSSERIAL_tray_2", "SERIAL_AMS_0", ams=True
    )

    assert len(published) == 1
    command = published[0]
    _assert_blank_filament(command)
    assert command["ams_id"] == 0
    assert command["tray_id"] == 1
