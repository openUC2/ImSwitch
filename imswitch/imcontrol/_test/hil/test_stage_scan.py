"""The board does one scan at a time: a second one is refused, the first ends where it was planned to,
and a Stop ends a scan.

MOVES REAL HARDWARE: X and Y, over less than 1 mm, and back.
The scans give trigger pulses for the camera and switch no light.
"""
import json
import time

import pytest

import hil_client as client
from hil_report import note

STEP_UM = 200        # between two fields
NX, NY = 5, 3        # fields; the scan goes to and fro, so with 3 rows it ends at the far X
SETTLE_MS, EXPOSURE_MS = 100, 20
SCAN_TIMEOUT = 60    # seconds one scan may take
MOVE_TIMEOUT = 60


def motors():
    return client.get_json("/UC2ConfigController/writeSerial", {"payload": json.dumps({"task": "/motor_get"})})


def scan_over():
    state = motors()
    return not state["scan"] and not any(axis["moving"] for axis in state["steppers"])


def positions(stage):
    return client.get_json("/PositionerController/getPositionerPositions")[stage]


def start_scan(stage, x, y, nx=NX, ny=NY):
    """x, y: (start, step) in µm. Returns the response, whatever its status."""
    return client.post("/PositionerController/startStageScan", params={
        "positionerName": stage, "xstart": x[0], "xstep": x[1], "nx": nx, "ystart": y[0], "ystep": y[1], "ny": ny,
        "tsettle": SETTLE_MS, "tExposure": EXPOSURE_MS})


@pytest.fixture
def field():
    """(stage, x, y) with (start, step) of a scan towards the middle of the travel range; afterwards
    no scan runs and the stage is back."""
    stage = next((name for name, positioner in client.setup()["positioners"].items()
                  if positioner["managerName"] == "ESP32StageManager" and {"X", "Y"} <= set(positioner["axes"])), None)
    if stage is None:
        pytest.skip("the setup has no ESP32 stage with X and Y")
    limits = client.get_json("/PositionerController/getStageTravelLimits")[stage]
    here, ways = positions(stage), []
    for axis in "XY":
        low, high = limits[axis]["min"], limits[axis]["max"]
        if not limits[axis]["enabled"] or None in (low, high):
            pytest.skip(f"the travel range of {axis} is not known")
        ways.append((here[axis], STEP_UM if here[axis] < (low + high) / 2 else -STEP_UM))
    yield stage, *ways
    client.get_json("/PositionerController/stopStageScan", {"positionerName": stage})
    client.wait_until(scan_over, SCAN_TIMEOUT)
    client.get_json("/PositionerController/movePositionerXYZ", timeout=MOVE_TIMEOUT, params={
        "positionerName": stage, "x": here["X"], "y": here["Y"], "isBlocking": True})


def test_a_second_scan_does_not_disturb_the_first(field):
    stage, x, y = field
    began = time.monotonic()
    client.json_of(start_scan(stage, x, y))
    second = start_scan(stage, (x[0], x[1] / 2), (y[0], y[1] / 2), nx=2, ny=2)
    assert (second.status_code, second.json()["detail"]["reason"]) == (409, "busy"), second.text
    move = client.get("/PositionerController/movePositioner", params={
        "positionerName": stage, "axis": "X", "dist": 10, "isBlocking": True})
    assert move.status_code == 409, f"a move during a scan: {move.status_code} {move.text}"
    assert client.wait_until(scan_over, SCAN_TIMEOUT), f"the scan still runs after {SCAN_TIMEOUT} s"
    note(f"{NX} × {NY} fields in {time.monotonic() - began:.1f} s")
    end = positions(stage)
    planned = {"X": x[0] + (NX - 1) * x[1], "Y": y[0] + (NY - 1) * y[1]}
    # the grid is one of whole motor steps
    assert {axis: end[axis] for axis in planned} == pytest.approx(planned, abs=2), "the scan ended elsewhere"


def test_a_stop_of_an_axis_ends_the_scan(field):
    stage, x, y = field
    client.json_of(start_scan(stage, x, y))
    assert client.wait_until(lambda: motors()["scan"], 5, interval=0.02), "the board says that no scan runs"
    client.get_json("/PositionerController/stopAxis", {"positionerName": stage, "axis": "X"})
    assert client.wait_until(scan_over, 2, interval=0.05), f"after the Stop: {motors()}"
    here = motors()
    time.sleep(0.5)
    assert motors()["steppers"] == here["steppers"], "the stage went on after the Stop"
