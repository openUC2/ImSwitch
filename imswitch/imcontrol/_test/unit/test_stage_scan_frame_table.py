"""The hardware-triggered stage scan pairs camera frame-id k with row k of a
metadata table built on the Python side. That table used to be written twice
(fast-stage-scan API x-outer, performance mode y-outer, LED before/after the
lasers) while the firmware walks rows outer, snake on odd rows, Z, then lasers
0..4 and the LED. These tests pin the one shared definition; the firmware side
of the same contract is uc2-ESP/test/native/test_stage_scan_order.cpp.
"""
import types

import pytest

from imswitch.imcontrol.controller.controllers.experiment_controller.scan_plan import (
    stage_scan_channel_sequence, stage_scan_frame_count, stage_scan_frame_table)
from imswitch.imcontrol.controller.controllers.experiment_controller.experiment_performance_mode import (
    ExperimentPerformanceMode)


def _positions(rows):
    return [(r["ix"], r["iy"], r["z_index"], r["illuminationChannel"]) for r in rows]


def test_grid_order_is_rows_snake_z_then_channels():
    rows = stage_scan_frame_table(nx=2, ny=2, nz=2, xstart=0, ystart=0, zstart=0,
                                  xstep=10, ystep=20, zstep=5,
                                  illumination=[0, 50, 0, 0, 100], led=0)
    # Same sequence the uc2-ESP native test asserts (keep both in sync).
    assert _positions(rows) == [
        (0, 0, 0, "illumination1"), (0, 0, 0, "illumination4"),
        (0, 0, 1, "illumination1"), (0, 0, 1, "illumination4"),
        (1, 0, 0, "illumination1"), (1, 0, 0, "illumination4"),
        (1, 0, 1, "illumination1"), (1, 0, 1, "illumination4"),
        (1, 1, 0, "illumination1"), (1, 1, 0, "illumination4"),   # odd row: X reversed
        (1, 1, 1, "illumination1"), (1, 1, 1, "illumination4"),
        (0, 1, 0, "illumination1"), (0, 1, 0, "illumination4"),
        (0, 1, 1, "illumination1"), (0, 1, 1, "illumination4"),
    ]
    assert [r["x"] for r in rows[:2]] == [0, 0] and rows[8]["x"] == 10 and rows[8]["y"] == 20
    assert rows[2]["z"] == 5


def test_snake_reverses_odd_rows_only_and_can_be_disabled():
    snake = stage_scan_frame_table(3, 3, 1, 0, 0, 0, 1, 1, 0, snake=True)
    raster = stage_scan_frame_table(3, 3, 1, 0, 0, 0, 1, 1, 0, snake=False)
    assert [r["ix"] for r in snake] == [0, 1, 2, 2, 1, 0, 0, 1, 2]
    assert [r["ix"] for r in raster] == [0, 1, 2] * 3


def test_no_light_still_fires_one_default_frame_per_position():
    rows = stage_scan_frame_table(2, 1, 3, 0, 0, 0, 1, 1, 1, illumination=[0, 0, 0, 0, 0], led=None)
    assert len(rows) == 6 == stage_scan_frame_count(2, 1, 3, [0, 0, 0, 0, 0], None)
    assert {r["illuminationChannel"] for r in rows} == {"default"}
    assert {r["illuminationValue"] for r in rows} == {-1}
    assert {r["channel_index"] for r in rows} == {0}


def test_led_fires_after_the_lasers_and_channel_index_follows():
    seq = stage_scan_channel_sequence([30, 0, 0, 0, 0], 255)
    assert [c["name"] for c in seq] == ["illumination0", "led"]
    rows = stage_scan_frame_table(1, 1, 1, 0, 0, 0, 1, 1, 0, illumination=[30, 0, 0, 0, 0], led=255)
    assert [(r["channel_index"], r["illuminationChannel"], r["illuminationValue"]) for r in rows] == [
        (0, "illumination0", 30), (1, "led", 255)]
    # A sixth laser entry is not a firmware channel and must not appear.
    assert stage_scan_channel_sequence([0, 0, 0, 0, 0, 99], 0) == []


def test_rows_carry_what_the_ome_writer_places_by():
    rows = stage_scan_frame_table(2, 1, 2, 5, 7, 9, 1, 1, 2, illumination=[0, 10, 0, 0, 0], led=0)
    assert [r["runningNumber"] for r in rows] == [1, 2, 3, 4]
    assert [r["z_index"] for r in rows] == [0, 1, 0, 1]
    assert {r["time_index"] for r in rows} == {0}
    assert rows[1]["z"] == 11 and rows[3]["x"] == 6


def _mode(**channels):
    """Performance mode on a microscope with these lights, name=channel."""
    lights = [types.SimpleNamespace(name=name, channel_index=channel) for name, channel in channels.items()]
    lights.append(types.SimpleNamespace(name="NoChannel"))
    return ExperimentPerformanceMode(types.SimpleNamespace(_logger=None, availableIlluminations=lights))


def test_illumination_maps_by_source_name_onto_channel_index():
    mode = _mode(Laser488=2, LED=0)
    prep = mode.prepare_illumination_parameters
    # Frontend order differs from config order: names decide, not positions.
    assert prep([20, 10], ["LED", "Laser488"]) == [20, 0, 10, 0, 0]
    # A subset of the lasers must not land on the wrong channel either.
    assert prep([10], ["Laser488"]) == [0, 0, 10, 0, 0]
    assert prep([0, None], ["LED", "Laser488"]) == [0, 0, 0, 0, 0]
    assert mode.light_names([20, 5, 10, 0, 0]) == ["LED", "illumination1", "Laser488"]


@pytest.mark.parametrize("name", ["Far", "Matrix", "NoChannel", "DPC"])
def test_a_light_that_the_controller_does_not_switch_is_an_error(name):
    mode = _mode(Laser=1, Far=7, Matrix="LED")
    with pytest.raises(ValueError, match=f"cannot switch {name} "):
        mode.prepare_illumination_parameters([5, 9], ["Laser", name])
    assert mode.prepare_illumination_parameters([5, 0], ["Laser", name]) == [0, 5, 0, 0, 0]
