"""An objective change with the lens close to the sample: Z goes back first, then the turret turns, and Z
comes up again as far as the new lens may go; where its focus lies too close, it stays back and says so.

MOVES REAL HARDWARE: the turret, and Z up to 100 µm before the Z limit, which lies past the focus.
TAKE THE SAMPLE OUT and say so (--sample-out), else it is skipped.

Afterwards the objective and Z are as before.
"""
import time

import pytest

import hil_client as client
from hil_report import note

BELOW_UM = 100          # so far before the limit Z stands when the change begins
MOVE_TIMEOUT = 60       # seconds a move or an objective change may take
ARRIVED_UM = 5          # so far from its target an axis may stand


def guard():
    return client.get_json("/ObjectiveController/getObjectiveGuard")


def positions(stage):
    return client.get_json("/PositionerController/getPositionerPositions")[stage]


def move_z(stage, z):
    client.get_json("/PositionerController/movePositioner", timeout=MOVE_TIMEOUT, params={
        "positionerName": stage, "axis": "Z", "dist": z, "isAbsolute": True, "isBlocking": True})


def change_to(slot, stage, skipZ=False):
    """The objective change to ``slot``. Returns its status at the end and the positions on the way."""
    answer = client.get_json("/ObjectiveController/moveToObjective", {"slot": slot, "skipZ": skipZ})
    assert answer["accepted"], answer
    way, deadline = [], time.monotonic() + MOVE_TIMEOUT
    while time.monotonic() < deadline:
        way.append(positions(stage))
        status = client.get_json("/ObjectiveController/getstatus")
        if status["lastCompletedObjectiveRequestId"] == answer["requestId"]:
            assert not status["lastObjectiveMoveError"], status
            return status, way
    pytest.fail(f"the objective change did not end within {MOVE_TIMEOUT} s")


@pytest.fixture(scope="module")
def rig():
    """(the stage, the lenses of the setup). Afterwards the objective and Z are as before."""
    response = client.get("/ObjectiveController/getObjectiveGuard")
    if response.status_code == 404:
        pytest.skip("the setup has no objectives")
    before, lenses = client.json_of(response), client.setup()["objective"]["slots"]
    if not before["hasTurret"] or not all(lens["name"] and lens["magnification"] for lens in lenses):
        pytest.skip("the setup has no turret with two objectives")
    if not before["active"]:
        pytest.skip(f"there is no Z limit: {(before['problem'] or {}).get('message', 'it is switched off')}")
    stage = next(name for name, positioner in client.setup()["positioners"].items() if "Z" in positioner["axes"])
    yield stage, lenses
    client.post_json("/ObjectiveController/retractObjective", timeout=MOVE_TIMEOUT)
    change_to(before["slot"], stage, skipZ=True)
    move_z(stage, before["position"]["z"])


@pytest.mark.parametrize("old", [0, 1])
def test_the_turret_turns_with_the_lens_back(rig, old):
    stage, lenses = rig
    new = 1 - old
    client.post_json("/ObjectiveController/retractObjective", timeout=MOVE_TIMEOUT)
    change_to(old, stage, skipZ=True)
    state = guard()
    towards = 1 if state["zTowardSample"] == "positive" else -1
    start = state["limit"]["z"] - towards * BELOW_UM
    assert towards * (start - state["clearZ"]) > 0, "the limit lies behind the retract height"
    move_z(stage, start)

    status, way = change_to(new, stage)
    ends = [lens["turretA"] for lens in (lenses[old], lenses[new])]
    turning = [p["Z"] for p in way if min(ends) + ARRIVED_UM < p["A"] < max(ends) - ARRIVED_UM]
    assert turning, "the turret was never seen between its two places"
    nearest = max(turning, key=lambda z: towards * z)
    assert towards * (nearest - state["clearZ"]) <= ARRIVED_UM, (
        f"the turret turned with Z at {nearest:.0f} µm, in front of the retract height {state['clearZ']:.0f} µm")

    after, focus = guard(), start + lenses[new]["focusZ"] - lenses[old]["focusZ"]
    allowed = towards * (focus - after["limit"]["z"]) <= 0
    note(f"{lenses[old]['name']} to {lenses[new]['name']}: from Z {start:.0f} µm, the turret turned with Z at {nearest:.0f} µm "
         f"({len(turning)} looks), then Z {after['position']['z']:.0f} µm"
         + ("" if allowed else f"; its focus at {focus:.0f} µm lies past the limit"))
    assert after["slot"] == new and abs(positions(stage)["A"] - ends[1]) <= ARRIVED_UM
    assert abs(after["position"]["z"] - (focus if allowed else state["clearZ"])) <= ARRIVED_UM, (after, focus)
    assert bool(status["lastFocusError"]) != allowed, status["lastFocusError"]
