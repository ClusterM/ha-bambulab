"""Tests for per-layer filament used events and tray usage accumulation."""

import unittest
from unittest.mock import MagicMock

from pybambu.filament_usage import FilamentChange, FilamentInfo, LayerUsage, PlateUsage
from pybambu.print_filament import (
    FilamentPrintState,
    clear_filament_print_state,
    get_filament_change_counts,
    get_filament_tray_index,
    get_tray_planned,
    get_tray_usage,
    pop_filament_used_events,
    process_layer_updates,
    sync_plate_usage_on_parse,
    update_filament_mapping,
)


def _minimal_plate_usage() -> PlateUsage:
    return PlateUsage(
        plate=1,
        filaments=[FilamentInfo(index=0, length_mm=100.0, mass_g=10.0)],
        objects=[],
        layers=[
            LayerUsage(layer=0, length_mm={0: 4.0}, mass_g={0: 0.4}),
            LayerUsage(layer=1, length_mm={0: 6.0}, mass_g={0: 0.6}),
        ],
        object_usage=[],
        calibrated=True,
    )


class TestFilamentUsedEvents(unittest.TestCase):
    def setUp(self):
        self.state = FilamentPrintState()
        self.state.plate_usage = _minimal_plate_usage()
        self.device = MagicMock()
        self.device.supports_feature.return_value = True
        self.device.ams.active_ams_index = 0
        self.device.ams.active_tray_index = 2

    def test_mapping_refill_decode(self):
        update_filament_mapping(self.state, {"mapping": [2]})
        self.assertEqual(self.state.filament_mapping, [2])
        update_filament_mapping(self.state, {"mapping": [1]})
        self.assertEqual(self.state.filament_mapping, [1])

    def test_external_spool_active_tray(self):
        self.state.filament_mapping = []
        self.device.ams.active_tray_index = 0

        self.device.ams.active_ams_index = 255
        self.assertEqual(
            get_filament_tray_index(self.state, 0, device=self.device), 255
        )

        self.device.ams.active_ams_index = 254
        self.assertEqual(
            get_filament_tray_index(self.state, 0, device=self.device), 254
        )

    def test_layer_change_emits_events(self):
        update_filament_mapping(self.state, {"mapping": [2]})
        process_layer_updates(
            self.state,
            previous_mqtt_layer=0,
            current_mqtt_layer=2,
            gcode_state="RUNNING",
            ftp_enabled=True,
            device=self.device,
        )
        events = pop_filament_used_events(self.state)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].layer, 0)
        self.assertEqual(events[0].tray_id, 2)
        self.assertAlmostEqual(events[0].mass_g, 0.4)

        usage = get_tray_usage(self.state, 2)
        self.assertAlmostEqual(usage.mass_g, 0.4)

    def test_finish_flushes_remaining_layers(self):
        update_filament_mapping(self.state, {"mapping": [2]})
        self.state.last_emitted_layer = 0
        process_layer_updates(
            self.state,
            previous_mqtt_layer=1,
            current_mqtt_layer=1,
            gcode_state="FINISH",
            ftp_enabled=True,
            device=self.device,
        )
        events = pop_filament_used_events(self.state)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].layer, 1)

    def test_planned_includes_remaining_with_new_mapping(self):
        update_filament_mapping(self.state, {"mapping": [2]})
        process_layer_updates(
            self.state,
            previous_mqtt_layer=0,
            current_mqtt_layer=2,
            gcode_state="RUNNING",
            ftp_enabled=True,
            device=self.device,
        )
        planned_tray2 = get_tray_planned(
            self.state,
            2,
            device=self.device,
            gcode_state="RUNNING",
            ftp_enabled=True,
        )
        self.assertAlmostEqual(planned_tray2.mass_g, 1.0, places=1)

        update_filament_mapping(self.state, {"mapping": [1]})
        planned_tray1 = get_tray_planned(
            self.state,
            1,
            device=self.device,
            gcode_state="RUNNING",
            ftp_enabled=True,
        )
        planned_tray2_after_refill = get_tray_planned(
            self.state,
            2,
            device=self.device,
            gcode_state="RUNNING",
            ftp_enabled=True,
        )
        self.assertAlmostEqual(planned_tray1.mass_g, 0.6, places=1)
        self.assertAlmostEqual(planned_tray2_after_refill.mass_g, 0.4, places=1)

    def test_layer_jump_credits_only_last_completed(self):
        """MQTT layer_num jump > 1 (skipped object) must not emit intermediate 3MF layers."""
        layers = [
            LayerUsage(layer=i, length_mm={0: 1.0}, mass_g={0: 0.1}) for i in range(10)
        ]
        self.state.plate_usage = PlateUsage(
            plate=1,
            filaments=[FilamentInfo(index=0, length_mm=100.0, mass_g=1.0)],
            objects=[],
            layers=layers,
            object_usage=[],
            calibrated=True,
        )
        update_filament_mapping(self.state, {"mapping": [1]})
        self.state.last_emitted_layer = 3

        process_layer_updates(
            self.state,
            previous_mqtt_layer=5,
            current_mqtt_layer=11,
            gcode_state="RUNNING",
            ftp_enabled=True,
            device=self.device,
        )
        events = pop_filament_used_events(self.state)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].layer, 9)
        self.assertEqual(self.state.last_emitted_layer, 9)
        self.assertAlmostEqual(get_tray_usage(self.state, 1).mass_g, 0.1)

    def test_incremental_mqtt_still_catches_up_3mf(self):
        """MQTT +1 while 3MF is behind (late download) still emits all missing layers."""
        layers = [
            LayerUsage(layer=i, length_mm={0: 1.0}, mass_g={0: 0.1}) for i in range(5)
        ]
        self.state.plate_usage = PlateUsage(
            plate=1,
            filaments=[FilamentInfo(index=0, length_mm=100.0, mass_g=0.5)],
            objects=[],
            layers=layers,
            object_usage=[],
            calibrated=True,
        )
        update_filament_mapping(self.state, {"mapping": [1]})
        self.state.last_emitted_layer = -1

        process_layer_updates(
            self.state,
            previous_mqtt_layer=3,
            current_mqtt_layer=4,
            gcode_state="RUNNING",
            ftp_enabled=True,
            device=self.device,
        )
        events = pop_filament_used_events(self.state)
        self.assertEqual(len(events), 3)
        self.assertEqual([e.layer for e in events], [0, 1, 2])
        self.assertAlmostEqual(get_tray_usage(self.state, 1).mass_g, 0.3)

    def test_clear_resets_state(self):
        update_filament_mapping(self.state, {"mapping": [2]})
        process_layer_updates(
            self.state,
            previous_mqtt_layer=0,
            current_mqtt_layer=2,
            gcode_state="RUNNING",
            ftp_enabled=True,
            device=self.device,
        )
        clear_filament_print_state(self.state)
        self.assertEqual(len(pop_filament_used_events(self.state)), 0)
        self.assertEqual(get_tray_usage(self.state, 2).mass_g, 0.0)


class TestSyncPlateUsageOnParse(unittest.TestCase):
    def setUp(self):
        self.state = FilamentPrintState()
        self.device = MagicMock()
        update_filament_mapping(self.state, {"mapping": [1]})
        self.plate_usage = PlateUsage(
            plate=1,
            filaments=[FilamentInfo(index=0, length_mm=1000.0, mass_g=20.0)],
            objects=[],
            layers=[
                LayerUsage(layer=i, length_mm={0: 1.0}, mass_g={0: 0.1})
                for i in range(200)
            ],
            object_usage=[],
            calibrated=True,
        )

    def _sync(self, mqtt_layer: int, gcode_state: str = "RUNNING"):
        sync_plate_usage_on_parse(
            self.state,
            self.plate_usage,
            current_mqtt_layer=mqtt_layer,
            gcode_state=gcode_state,
            device=self.device,
        )

    def _layer_change(self, previous: int, current: int, gcode_state: str = "RUNNING"):
        process_layer_updates(
            self.state,
            previous_mqtt_layer=previous,
            current_mqtt_layer=current,
            gcode_state=gcode_state,
            ftp_enabled=True,
            device=self.device,
        )

    def test_mid_print_restart_does_not_replay_past_layers(self):
        self._sync(100)
        self.assertIs(self.state.plate_usage, self.plate_usage)
        self.assertEqual(pop_filament_used_events(self.state), [])
        self.assertEqual(self.state.last_emitted_layer, 98)
        self.assertAlmostEqual(get_tray_usage(self.state, 1).mass_g, 9.9)

        self._layer_change(100, 101)
        events = pop_filament_used_events(self.state)
        self.assertEqual([e.layer for e in events], [99])
        self.assertAlmostEqual(get_tray_usage(self.state, 1).mass_g, 10.0)

    def test_restart_after_finish_does_not_replay_print(self):
        self._sync(200, gcode_state="FINISH")
        self._layer_change(200, 200, gcode_state="FINISH")
        self.assertEqual(pop_filament_used_events(self.state), [])
        self.assertAlmostEqual(get_tray_usage(self.state, 1).mass_g, 20.0)

    def test_restart_during_prepare_keeps_all_layers(self):
        self._sync(0, gcode_state="PREPARE")
        self.assertEqual(self.state.last_emitted_layer, -1)
        self._layer_change(0, 1)
        self._layer_change(1, 2)
        events = pop_filament_used_events(self.state)
        self.assertEqual([e.layer for e in events], [0, 1])

    def test_observed_start_keeps_late_parse_catch_up(self):
        self.state.print_start_observed = True
        self._sync(3)
        self.assertEqual(self.state.last_emitted_layer, -1)
        self._layer_change(3, 4)
        events = pop_filament_used_events(self.state)
        self.assertEqual([e.layer for e in events], [0, 1, 2])

    def test_clear_resets_observed_flag(self):
        self.state.print_start_observed = True
        clear_filament_print_state(self.state)
        self.assertFalse(self.state.print_start_observed)


class TestFilamentChangeCounts(unittest.TestCase):
    def setUp(self):
        self.state = FilamentPrintState()
        self.state.plate_usage = PlateUsage(
            plate=1,
            filaments=[],
            objects=[],
            layers=[LayerUsage(layer=i, length_mm={0: 1.0}) for i in range(200)],
            object_usage=[],
            filament_changes=[
                FilamentChange(layer=5, from_filament=0, to_filament=1),
                FilamentChange(
                    layer=5, from_filament=1, to_filament=0, flush_length_mm=50.0
                ),
                FilamentChange(layer=50, from_filament=0, to_filament=1),
                FilamentChange(
                    layer=150, from_filament=1, to_filament=0, flush_length_mm=80.0
                ),
            ],
        )
        self.state.layer_mqtt_offset = 0

    def _counts(self, mqtt_layer: int, gcode_state: str = "RUNNING"):
        return get_filament_change_counts(
            self.state,
            current_mqtt_layer=mqtt_layer,
            gcode_state=gcode_state,
        )

    def test_totals(self):
        counts = self._counts(0)
        self.assertEqual(counts.total, 4)
        self.assertEqual(counts.purges_total, 2)
        self.assertEqual(counts.done, 0)
        self.assertEqual(counts.purges_done, 0)

    def test_done_follows_completed_layers(self):
        self.assertEqual(self._counts(5).done, 0)
        counts = self._counts(6)
        self.assertEqual((counts.done, counts.purges_done), (2, 1))
        counts = self._counts(100)
        self.assertEqual((counts.done, counts.purges_done), (3, 1))

    def test_finish_completes_everything(self):
        counts = self._counts(100, gcode_state="FINISH")
        self.assertEqual((counts.done, counts.purges_done), (4, 2))

    def test_mid_print_restart_uses_live_layer(self):
        self.state.layer_mqtt_offset = None
        self.state.last_emitted_layer = -1
        counts = self._counts(100)
        self.assertEqual((counts.done, counts.purges_done), (3, 1))
        self.assertIsNone(self.state.layer_mqtt_offset)

    def test_start_nozzle_load_counts_as_purge_once_printing(self):
        self.state.plate_usage.nozzle_loads = [-1]
        counts = self._counts(0, gcode_state="PREPARE")
        self.assertEqual((counts.purges_total, counts.purges_done), (3, 0))
        self.assertEqual(self._counts(1).purges_done, 1)
        self.assertEqual(self._counts(6).purges_done, 2)
        self.assertEqual(self._counts(100, gcode_state="FINISH").purges_done, 3)
        self.assertEqual(self._counts(1).total, 4)

    def test_unknown_without_plate_usage(self):
        clear_filament_print_state(self.state)
        self.assertIsNone(self._counts(100))
