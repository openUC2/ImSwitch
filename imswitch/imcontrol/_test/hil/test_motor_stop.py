"""A Stop ends a move of X whenever it comes, also right after the command, and the move says how it ended.

MOVES REAL HARDWARE: X, 200 times up to 2 mm towards the middle of its travel range and back.

The Stop comes from a second connection, up to 50 ms after the move.
One that comes before the move does not concern it: that move goes to its end.
"""
import collections
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

import hil_client as client
from hil_report import note

STOPS = 200
LATEST_S = 0.05      # the Stop comes at a random time up to this after the move
TRAVEL_UM = 2000     # so far X goes when no Stop ends it
SPEED = 5000         # steps/s: a FRAME goes 80 µm in 50 ms
MOVE_TIMEOUT = 20    # seconds in which every move has to say how it ended
X = 1                # the board's number of X


def x_state():
    reply = client.get_json("/UC2ConfigController/writeSerial",
                            {"payload": json.dumps({"task": "/motor_get"})})
    return next(axis for axis in reply["steppers"] if axis["stepperid"] == X)


def move_to(stage, target):
    """Moves X and waits; returns the response, whatever its status."""
    return client.get("/PositionerController/movePositionerXYZ", timeout=MOVE_TIMEOUT, params={
        "positionerName": stage, "x": target, "isBlocking": True, "speed": SPEED})


def stop_after(stage, seconds):
    time.sleep(seconds)
    client.get_json("/PositionerController/stopAxis", {"positionerName": stage, "axis": "X"})


@pytest.fixture
def way():
    """(stage, start, target); afterwards X is back."""
    stage = next((name for name, positioner in client.setup()["positioners"].items()
                  if positioner["managerName"] == "ESP32StageManager" and "X" in positioner["axes"]), None)
    if stage is None:
        pytest.skip("the setup has no ESP32 stage with an X axis")
    limits = client.get_json("/PositionerController/getStageTravelLimits")[stage]["X"]
    if not limits["enabled"] or None in (limits["min"], limits["max"]):
        pytest.skip("the travel range of X is not known")
    start = client.get_json("/PositionerController/getPositionerPositions")[stage]["X"]
    yield stage, start, start + (TRAVEL_UM if start < (limits["min"] + limits["max"]) / 2 else -TRAVEL_UM)
    client.json_of(move_to(stage, start))


def test_the_axis_stands_after_every_stop(way):
    stage, start, target = way
    ended, began = collections.Counter(), time.monotonic()
    with ThreadPoolExecutor(1) as second:
        for turn in range(STOPS):
            stopped = second.submit(stop_after, stage, random.uniform(0, LATEST_S))
            answer = move_to(stage, start if turn % 2 else target)
            stopped.result()
            # refused with "stopped": the Stop came while the move was being sent
            end = (answer.json()["detail"]["reason"] if answer.status_code == 409
                   else client.json_of(answer)["end"])
            assert end in ("stopped", "reached"), f"turn {turn}: {answer.status_code} {answer.text}"
            ended[end] += 1
            now = x_state()
            time.sleep(0.02)
            assert not now["moving"] and x_state() == now, f"turn {turn}: X still moves after {end!r}: {now}, {x_state()}"
    note(f"{STOPS} moves of X and Stops in {time.monotonic() - began:.0f} s: "
         + ", ".join(f"{n} {end}" for end, n in ended.items()))
    assert ended["stopped"] > STOPS / 2, f"most Stops came too late to end a move: {dict(ended)}"
