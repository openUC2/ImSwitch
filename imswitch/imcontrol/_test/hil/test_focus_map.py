"""A slide is scanned with each lens over a focus map: every picture is taken at the height measured
there, the Z limit of the lenses follows the slide, and no move is refused.

MOVES REAL HARDWARE: the turret, X and Y over 3 mm, and Z around the focus of each lens.
SWITCHES LIGHT: the first LED that the board switches, at its highest value.
PUT A SLIDE IN and say so (--sample-in), else it is skipped. It has to be in focus at the stored
focus of the lens with the largest depth of field, within a few of these depths; what that lens
finds tells the next one where to look. X and Y have to be homed: until then they may stand
anywhere, and the limit counts with the lowest place of the slide in the whole travel.

Afterwards the objective and the stage are as before. What the autofocus found out about the slide
stays, as after every scan.
"""
import re
import time

import numpy as np
import pytest

import hil_client as client
from hil_report import note

STEP_UM = 1500          # between two fields; within 1 mm a new focus point replaces the one before
FIELDS = 3              # in X and in Y; the focus is measured at each of them
FOUND = 6               # of the nine places; the map copes with some where the autofocus sees nothing
REACH_UM = 20           # so far from where it is expected the focus is looked for, and 5 depths of field more
SCAN_TIMEOUT = 900      # seconds for the focus map and the scan with one lens
MOVE_TIMEOUT = 60       # seconds a move or an objective change may take
ARRIVED_UM = 2
UNEVEN_UM = 20          # tissue may lie so far off the plane that the limit follows (FRAME: 8 µm)


def guard():
    return client.get_json("/ObjectiveController/getObjectiveGuard")


def lenses():
    """(slot, name) of the objectives of the setup, the one with the largest depth of field first."""
    slots = (client.setup()["objective"] or {}).get("slots", [])
    return [(slot, lens["name"]) for slot, lens in sorted(enumerate(slots), key=lambda slot: slot[1]["NA"] or 1)
            if lens["name"] and lens["magnification"]]


def lamp():
    """(name, value) of the first LED that the board switches."""
    for name, light in client.setup()["lasers"].items():
        if "led" in name.lower() and "laser" not in name.lower() \
                and (light["managerProperties"] or {}).get("channel_index") in range(5):
            return name, light["valueRangeMax"]
    pytest.skip("the setup has no LED that the board can switch")


def status():
    return client.get_json("/ExperimentController/getExperimentStatus")


def go_to(stage, x, y):
    client.get_json("/PositionerController/movePositionerXYZ", timeout=MOVE_TIMEOUT, params={
        "positionerName": stage, "x": x, "y": y, "isBlocking": True})


def move_z(stage, z):
    client.get_json("/PositionerController/movePositioner", timeout=MOVE_TIMEOUT, params={
        "positionerName": stage, "axis": "Z", "dist": z, "isAbsolute": True, "isBlocking": True})


def switch_to(slot):
    """The turret to ``slot``, with the lens retracted."""
    client.post_json("/ObjectiveController/retractObjective", timeout=MOVE_TIMEOUT)
    answer = client.get_json("/ObjectiveController/moveToObjective", {"slot": slot, "skipZ": True})
    assert answer["accepted"], answer
    end = client.wait_until(
        lambda: next((s for s in [client.get_json("/ObjectiveController/getstatus")]
                      if s["lastCompletedObjectiveRequestId"] == answer["requestId"]), None), MOVE_TIMEOUT)
    assert end and not end["lastObjectiveMoveError"] and guard()["slot"] == slot, end


@pytest.fixture(scope="module")
def scope():
    """(stage, light, value, places) with nine places around the stage, shifted into its travel. Nothing
    is known about the slide when the first lens looks at it."""
    response = client.get("/ObjectiveController/getObjectiveGuard")
    if response.status_code == 404:
        pytest.skip("the setup has no objectives")
    before = client.json_of(response)
    if not before["active"]:
        pytest.skip(f"there is no Z limit: {(before['problem'] or {}).get('message', 'it is switched off')}")
    homed = client.get_json("/PositionerController/getHomingStatus")["homed"]
    if False in (homed.get("X"), homed.get("Y")):
        pytest.skip("X and Y were not homed since the board started")
    stage = next(name for name, positioner in client.setup()["positioners"].items() if "Z" in positioner["axes"])
    limits, places, span = client.get_json("/PositionerController/getStageTravelLimits")[stage], {}, STEP_UM * (FIELDS - 1)
    for axis in "XY":
        low, high = limits[axis]["min"], limits[axis]["max"]
        if not limits[axis]["enabled"] or None in (low, high):
            pytest.skip(f"the travel range of {axis} is not known")
        first = min(max(before["position"][axis.lower()] - span / 2, low), high - span)
        places[axis] = [first + i * STEP_UM for i in range(FIELDS)]
    light, value = lamp()
    client.post_json("/ObjectiveController/clearObjectiveGuardSurface")
    yield stage, light, value, [(x, y) for y in places["Y"] for x in places["X"]]
    if status()["status"] != "idle":
        client.get_json("/ExperimentController/stopExperiment", timeout=MOVE_TIMEOUT)
    client.get_json("/LaserController/setLaserActive", {"laserName": light, "active": False})
    switch_to(before["slot"])
    go_to(stage, before["position"]["x"], before["position"]["y"])
    move_z(stage, before["position"]["z"])


def scan(places, light, value, depth):
    """Focus map and scan of an experiment, as the web app starts them, with a lens of this depth of
    field. The heights measured, {place: Z}, and those of the pictures."""
    reach = REACH_UM + 5 * depth
    fields = [{"x": x, "y": y, "iX": i % FIELDS, "iY": i // FIELDS} for i, (x, y) in enumerate(places)]
    client.post_json("/ExperimentController/startWellplateExperiment", timeout=SCAN_TIMEOUT, json={
        "name": "hil_focus_map",
        "pointList": [{"name": "fields", "x": places[0][0], "y": places[0][1], "neighborPointList": fields}],
        "parameterValue": {
            "illumination": [light], "illuIntensities": [value], "timeLapsePeriod": 0, "numberOfImages": 1,
            "autoFocus": False, "autoFocusMin": -reach, "autoFocusMax": reach, "autoFocusStepSize": min(reach / 10, 1.5 * depth),
            "autoFocusIlluminationChannel": light, "zStack": False, "zStackMin": 0, "zStackMax": 0,
            "ome_write_individual_tiffs": True},
        "focusMap": {"enabled": True, "rows": FIELDS, "cols": FIELDS}})
    assert client.wait_until(lambda: status()["status"] == "idle", SCAN_TIMEOUT, interval=1), "the scan does not end"
    assert not status()["error"], status()["error"]
    region = client.get_json("/ExperimentController/getFocusMapSummary")["regions"][0]
    assert region["has_map"], region
    points = client.post_json("/ExperimentController/getFocusMapPreview",
                              {"group_id": region["region_id"], "resolution": 2})["points"]
    folder = client.get_json("/ExperimentController/getExperimentRuns", {"limit": 1})["runs"][0]["id"]

    def saved():
        found = [re.search(r"/t[^/]*_x(-?\d+)_y(-?\d+)_z(-?\d+)[^/]*\.tif$", file["path"])
                 for file in client.get_json("/FileManager/files", {"path": f"ExperimentController/{folder}"})]
        return [[int(um) / 1000 for um in place.groups()] for place in found if place]

    # the last pictures are still written when the scan has ended
    client.wait_until(lambda: len(saved()) >= len(places), MOVE_TIMEOUT, interval=1)
    return {(p["x"], p["y"]): p["z"] for p in points}, {(x, y): z for x, y, z in saved()}


def nearest(places, x, y):
    return min(places, key=lambda at: np.hypot(at[0] - x, at[1] - y))


@client.parametrize_from_rig("slot, name", lenses, "the setup has no objectives")
def test_the_limit_follows_the_slide(scope, slot, name):
    stage, light, value, places = scope
    switch_to(slot)
    go_to(stage, *places[len(places) // 2])
    lens = guard()["lenses"][slot]
    move_z(stage, lens["focusHere"])
    depth, began = lens["depthOfField"], time.monotonic()
    measured, pictures = scan(places, light, value, depth)
    assert len(measured) >= FOUND and len(pictures) == len(places), (
        f"focus found at {len(measured)} places, {len(pictures)} pictures")

    limits, foci, wrong = [], [], []
    for x, y in places:
        at, taken = nearest(measured, x, y), pictures[nearest(pictures, x, y)]
        z = measured[at] if np.hypot(at[0] - x, at[1] - y) < STEP_UM / 2 else taken
        go_to(stage, x, y)
        state = guard()
        limits.append(state["limit"]["z"])
        foci.append(state["lenses"][slot]["focusHere"])
        if abs(taken - z) > depth + ARRIVED_UM or abs(foci[-1] - z) > depth + UNEVEN_UM:
            wrong.append(f"X {x:.0f} Y {y:.0f}: in focus at {z:.1f}, picture at {taken:.1f}, the limit counts from {foci[-1]:.1f}")
        move_z(stage, z)        # the focus itself is always allowed
    surface = state["surface"]
    note(f"{name}: focus found from {min(measured.values()):.0f} to {max(measured.values()):.0f} µm at {len(measured)} places, "
         f"stored {lens['focus']:.0f} µm, expected {lens['focusHere']:.0f} µm; "
         f"tilt {surface['tiltX']:+.1f} and {surface['tiltY']:+.1f} µm per mm; "
         f"Z limit {min(limits):.0f} to {max(limits):.0f} µm; {time.monotonic() - began:.0f} s")
    assert not wrong, wrong
    assert surface["kind"] == "plane" and not surface["warning"], surface
    # The whole slope; with the glass not known only half of it where the slide lies higher than the stored focus.
    slide, limit = np.subtract(foci, foci[0]), np.subtract(limits, limits[0])
    least = slide * (0.5 if surface["glassUm"] is None else 1)
    assert np.all((limit >= np.minimum(least, slide) - ARRIVED_UM) & (limit <= np.maximum(least, slide) + ARRIVED_UM)), (
        f"the limit does not follow the slide: {np.round(limits, 1)}, slide {np.round(foci, 1)}")
