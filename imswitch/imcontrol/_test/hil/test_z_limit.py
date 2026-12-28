"""With each lens in the beam Z goes up to the Z limit of the lenses and no further: steps of 50 µm
from 500 µm below it until one is refused, and that names the lens that sets the limit.

MOVES REAL HARDWARE: the turret, and Z up to the limit, which lies past the focus.
TAKE THE SAMPLE OUT and say so (--sample-out), else it is skipped.

Afterwards the objective and Z are as before.
"""
import pytest

import hil_client as client
from hil_report import note

STEP_UM, BELOW_UM = 50, 500
MOVE_TIMEOUT = 60       # seconds a move or an objective change may take
ARRIVED_UM = 2          # so far from its target Z may stand


def guard():
    return client.get_json("/ObjectiveController/getObjectiveGuard")


def lenses():
    """(slot, name) of the objectives of the setup."""
    slots = (client.setup()["objective"] or {}).get("slots", [])
    return [(slot, lens["name"]) for slot, lens in enumerate(slots) if lens["name"] and lens["magnification"]]


def move_z(stage, z):
    """An absolute move of Z, waited for; the response, whatever its status."""
    return client.get("/PositionerController/movePositioner", timeout=MOVE_TIMEOUT, params={
        "positionerName": stage, "axis": "Z", "dist": z, "isAbsolute": True, "isBlocking": True})


def switch_to(slot):
    """The turret to ``slot``, with the lens retracted."""
    client.post_json("/ObjectiveController/retractObjective", timeout=MOVE_TIMEOUT)
    answer = client.get_json("/ObjectiveController/moveToObjective", {"slot": slot, "skipZ": True})
    assert answer["accepted"], answer
    status = client.wait_until(
        lambda: next((s for s in [client.get_json("/ObjectiveController/getstatus")]
                      if s["lastCompletedObjectiveRequestId"] == answer["requestId"]), None), MOVE_TIMEOUT)
    assert status and not status["lastObjectiveMoveError"] and guard()["slot"] == slot, status


@pytest.fixture(scope="module")
def stage():
    """The name of the stage whose Z focuses. Afterwards the objective and Z are as before."""
    response = client.get("/ObjectiveController/getObjectiveGuard")
    if response.status_code == 404:
        pytest.skip("the setup has no objectives")
    before = client.json_of(response)
    if not before["active"]:
        pytest.skip(f"there is no Z limit: {(before['problem'] or {}).get('message', 'it is switched off')}")
    name = next(name for name, positioner in client.setup()["positioners"].items() if "Z" in positioner["axes"])
    yield name
    switch_to(before["slot"])
    client.json_of(move_z(name, before["position"]["z"]))


@client.parametrize_from_rig("slot, name", lenses, "the setup has no objectives")
def test_z_stops_at_the_limit(stage, slot, name):
    switch_to(slot)
    state = guard()
    limit, towards = state["limit"], 1 if state["zTowardSample"] == "positive" else -1
    z = limit["z"] - towards * BELOW_UM
    client.json_of(move_z(stage, z))
    while True:
        step = move_z(stage, z + towards * STEP_UM)
        if step.status_code != 200:
            break
        z += towards * STEP_UM
        stands = guard()["position"]["z"]
        assert abs(stands - z) <= ARRIVED_UM and towards * (stands - limit["z"]) <= ARRIVED_UM, (stands, limit)
    note(f"{name} in the beam: Z {z:.0f} µm was the last step, the limit of the {limit['name']} is {limit['z']:.0f} µm")
    assert towards * (limit["z"] - z) < STEP_UM, "a step that ends before the limit was refused"
    assert step.status_code == 409 and step.json()["detail"]["reason"] == "objectiveGuard", step.text
    assert limit["name"] in step.json()["detail"]["message"], step.text
