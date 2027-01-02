"""What need not or must not move is answered all the same: a move to where X is, a Stop of a standing
X, and moves into the closed end switch of X.

MOVES REAL HARDWARE: X homes, then goes up to 0.5 mm into its end switch, 1 mm off it, and back.

The moves into the switch go to the board directly, past the travel range of ImSwitch, which would
refuse them: it is the end switch that has to stop X here.
"""
import json
import time

import pytest

import hil_client as client
from hil_report import note

INTO_STEPS = 1600    # so far a move goes into the switch, if nothing stops it
OFF_STEPS = 3200     # and so far off it again
SPEED = 1000         # steps/s of these moves
MOVE_TIMEOUT = 60    # seconds
X = 1                # the board's number of X


def board(**command):
    """Sends one command to the board and returns its reply."""
    return client.get_json("/UC2ConfigController/writeSerial", {"payload": json.dumps(command)})


def x_state():
    return next(axis for axis in board(task="/motor_get")["steppers"] if axis["stepperid"] == X)


def x_at_rest():
    assert client.wait_until(lambda: not x_state()["moving"], MOVE_TIMEOUT, interval=0.05), "X still moves"
    return x_state()


def send_x_to(steps):
    return board(task="/motor_act", motor={"steppers": [
        {"stepperid": X, "position": steps, "speed": SPEED, "acceleration": 100000}]})


def positions(stage):
    return client.get_json("/PositionerController/getPositionerPositions")[stage]


@pytest.fixture(scope="module")
def rig():
    """(stage, its properties); afterwards X is back."""
    for name, positioner in client.setup()["positioners"].items():
        if positioner["managerName"] == "ESP32StageManager" and "X" in positioner["axes"]:
            break
    else:
        pytest.skip("the setup has no ESP32 stage with an X axis")
    start = positions(name)["X"]
    yield name, positioner["managerProperties"]
    client.get_json("/PositionerController/movePositioner", timeout=MOVE_TIMEOUT, params={
        "positionerName": name, "axis": "X", "dist": start, "isAbsolute": True, "isBlocking": True})


def test_a_move_to_where_x_is(rig):
    stage, _ = rig
    before, began = x_state(), time.monotonic()
    answer = client.get_json("/PositionerController/movePositionerXYZ", timeout=MOVE_TIMEOUT, params={
        "positionerName": stage, "x": positions(stage)["X"], "isBlocking": True})
    assert answer["end"] == "reached" and time.monotonic() - began < 2, answer
    assert x_state()["position"] == before["position"]


def test_a_stop_of_a_standing_axis(rig):
    before = x_state()
    reply = board(task="/motor_act", motor={"steppers": [{"stepperid": X, "isStop": 1}]})
    assert reply["ok"] == 1 and {"stepperid": X, "position": before["position"]} in reply["steppers"], reply
    assert x_state() == before


def test_the_end_switch_stops_x_and_lets_it_away(rig):
    stage, properties = rig
    if not properties.get("homeXenabled") or not properties.get("hardLimitsEnabledX", True):
        pytest.skip("the setup has no homing or no end switch protection of X")
    side = 1 if properties.get("homeDirectionX", -1) > 0 else -1
    client.get_json("/PositionerController/homeAxis", timeout=properties.get("homeTimeoutX", 20000) / 1000 + 30,
                    params={"positionerName": stage, "axis": "X", "isBlocking": True})
    home = x_at_rest()
    assert home["homed"] == 1, home

    into = home["position"] + side * INTO_STEPS
    first = send_x_to(into)             # refused if the switch is still closed from homing
    assert first["ok"] == 1 or first["error"] == "limit", first
    closed = x_at_rest()
    note(f"homed at {home['position']} steps, the switch stopped X at {closed['position']}"
         if first["ok"] else f"the switch was closed after homing, at {home['position']} steps")
    assert closed["limit"] == side, f"the end switch did not stop X on its way to {into}: {closed}"

    again = send_x_to(into)
    assert (again["ok"], again.get("error")) == (0, "limit"), again
    assert x_state()["position"] == closed["position"]

    assert send_x_to(closed["position"] - side * OFF_STEPS)["ok"] == 1
    off = x_at_rest()
    assert (off["position"], off["limit"]) == (closed["position"] - side * OFF_STEPS, 0), off
