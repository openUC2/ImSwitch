"""The board says of every axis where it is and whether it moves, while all stand and while X moves.

MOVES REAL HARDWARE: X, slowly, up to 15 mm towards the middle of its travel range, and back.

Seen on the FRAME before serial protocol 3: an axis reported at the place of another one, a move
reported at its target before it began, and an axis reported as standing while it moved.
Every reading asks the board (/motor_get), so this needs an ESP32 stage.
"""
import json
import time

import pytest

import hil_client as client
from hil_report import note

READINGS = 500       # while all axes stand, and again while X moves
READINGS_MOVING = 200  # so many of them have to fall into the move
TRAVEL_UM = 15000    # how far X goes
SPEED = 3000         # steps/s of that move: 16 s on a FRAME (0.3125 µm per step)
MOVE_TIMEOUT = 60    # seconds the way back may take
X = 1                # the board's number of X


def axes():
    """What the board says now: {number: {"position", "moving", "homed", "limit", "fresh"}}."""
    reply = client.get_json("/UC2ConfigController/writeSerial",
                            {"payload": json.dumps({"task": "/motor_get"})})
    assert reply.get("ok") == 1, reply
    return {axis.pop("stepperid"): axis for axis in reply["steppers"]}


def position(stage):
    return client.get_json("/PositionerController/getPositionerPositions")[stage]["X"]


def move_to(stage, target, wait, **params):
    client.get_json("/PositionerController/movePositioner", timeout=MOVE_TIMEOUT, params={
        "positionerName": stage, "axis": "X", "dist": target, "isAbsolute": True, "isBlocking": wait, **params})


@pytest.fixture(scope="module")
def stage():
    for name, positioner in client.setup()["positioners"].items():
        if positioner["managerName"] == "ESP32StageManager" and "X" in positioner["axes"]:
            return name
    pytest.skip("the setup has no ESP32 stage with an X axis")


@pytest.fixture
def way(stage):
    """(start, target) of a way of X towards the middle of its range; afterwards X is back."""
    limits = client.get_json("/PositionerController/getStageTravelLimits")[stage]["X"]
    if not limits["enabled"] or None in (limits["min"], limits["max"]):
        pytest.skip("the travel range of X is not known")
    start = position(stage)
    yield start, start + (TRAVEL_UM if start < (limits["min"] + limits["max"]) / 2 else -TRAVEL_UM)
    client.get_json("/PositionerController/stopAxis", {"positionerName": stage, "axis": "X"})
    move_to(stage, start, wait=True)


def test_axes_that_stand_do_not_move_or_change_their_place(stage):
    first, began = axes(), time.monotonic()
    assert all(axis["fresh"] for axis in first.values()), f"a motor board does not report: {first}"
    assert not any(axis["moving"] for axis in first.values()), f"an axis moves: {first}"
    for reading in range(READINGS):
        now = axes()
        assert now == first, f"reading {reading}: {now}, before {first}"
    note(f"{READINGS} readings of standing axes, {(time.monotonic() - began) / READINGS * 1000:.0f} ms each")


def test_while_x_moves_only_x_moves(stage, way):
    start, target = way
    others = axes()
    del others[X]
    move_to(stage, target, wait=False, speed=SPEED)
    at_once = position(stage)
    assert abs(at_once - start) < TRAVEL_UM / 10, f"X was at {start}, goes to {target} and reads {at_once} at once"

    began, places = time.monotonic(), []
    for reading in range(READINGS):
        now = axes()
        x = now.pop(X)
        assert now == others, f"reading {reading}: {now}, before the move {others}"
        assert x["fresh"], f"reading {reading}: the motor board of X does not report: {x}"
        if not x["moving"]:
            break
        places.append(x["position"])
    note(f"{len(places)} readings in {time.monotonic() - began:.1f} s while X went from {places[0]} to {places[-1]} steps")
    if not x["moving"]:
        assert position(stage) == pytest.approx(target, abs=1), "X stands, but not at its target"
    assert len(places) >= READINGS_MOVING, f"only {len(places)} readings fell into the move"
    steps = [after - before for before, after in zip(places, places[1:])]
    assert places[0] != places[-1] and (min(steps) >= 0 or max(steps) <= 0), f"X went to and fro: {places}"
