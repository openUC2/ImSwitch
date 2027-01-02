"""Performance mode: the board goes from field to field, switches the light and triggers the camera.
Nine pictures are saved, one for every trigger, and each shows the field that its name says.

MOVES REAL HARDWARE: X and Y, over less than 1 mm, and back.
SWITCHES LIGHT: the first LED that the board switches, at its highest value.

One case per trigger: by the computer, when the board says so, and by cable from the board; without
a cable the second one is skipped.
Afterwards the stage goes to three of the fields again and pictures are taken there. They have to
look like the one the scan saved for this field, and less like all others. That takes a sample in
the light; where the camera sees none, a note says that this was not checked.
"""
import io
import re
import time

import numpy as np
import pytest
from PIL import Image

import hil_client as client
from hil_report import attach, note

STEP_UM = 200           # between two fields
FIELDS = 3              # in X and in Y
CHECKED = (0, 4, 8)     # these are gone to again: the first, the middle and the last one
SCAN_TIMEOUT = 120      # seconds one scan may take
MOVE_TIMEOUT = 60
LIGHT_SETTLE_S = 1.5
BLOCKS = 64             # a picture is compared as so many blocks across
SEEN = 0.5              # two pictures of one place are at least so much alike when there is something to see


def lamp():
    """(name, value) of the first LED that the board can switch during a scan."""
    for name, light in client.setup()["lasers"].items():
        if "led" in name.lower() and "laser" not in name.lower() \
                and (light["managerProperties"] or {}).get("channel_index") in range(5):
            return name, light["valueRangeMax"]
    pytest.skip("the setup has no LED that the board can switch")


def set_light(name, value):
    client.get_json("/LaserController/setLaserValue", {"laserName": name, "value": value})
    client.get_json("/LaserController/setLaserActive", {"laserName": name, "active": value > 0})


def status():
    return client.get_json("/ExperimentController/getExperimentStatus")


def go_to(stage, x, y):
    client.get_json("/PositionerController/movePositionerXYZ", timeout=MOVE_TIMEOUT, params={
        "positionerName": stage, "x": x, "y": y, "isBlocking": True})


@pytest.fixture
def scope():
    """(stage, camera, light, value, places) with nine places from where the stage stands towards the
    middle of its travel; afterwards nothing runs, the light is off and the stage is back."""
    setup = client.setup()
    stage = next((name for name, positioner in setup["positioners"].items()
                  if positioner["managerName"] == "ESP32StageManager" and {"X", "Y"} <= set(positioner["axes"])), None)
    camera = next((name for name, detector in setup["detectors"].items() if detector["forAcquisition"]), None)
    if None in (stage, camera):
        pytest.skip("the setup has no ESP32 stage with X and Y, or no camera")
    light, value = lamp()
    limits = client.get_json("/PositionerController/getStageTravelLimits")[stage]
    here, places = client.get_json("/PositionerController/getPositionerPositions")[stage], {}
    for axis in "XY":
        low, high = limits[axis]["min"], limits[axis]["max"]
        if not limits[axis]["enabled"] or None in (low, high):
            pytest.skip(f"the travel range of {axis} is not known")
        step = STEP_UM if here[axis] < (low + high) / 2 else -STEP_UM
        places[axis] = [here[axis] + i * step for i in range(FIELDS)]
    set_light(light, 0)
    yield stage, camera, light, value, [(x, y) for y in places["Y"] for x in places["X"]]
    if status()["status"] != "idle":
        client.get_json("/ExperimentController/stopExperiment", timeout=MOVE_TIMEOUT)
    set_light(light, 0)
    go_to(stage, here["X"], here["Y"])


def run(places, light, value, trigger):
    """The scan of an experiment, as the web app starts it. The final status, and {place: picture}."""
    fields = [{"x": x, "y": y, "iX": i % FIELDS, "iY": i // FIELDS} for i, (x, y) in enumerate(places)]
    began = time.monotonic()
    started = client.post_json("/ExperimentController/startWellplateExperiment", timeout=MOVE_TIMEOUT, json={
        "name": "hil_performance_mode",
        "pointList": [{"name": "fields", "x": places[0][0], "y": places[0][1], "neighborPointList": fields}],
        "parameterValue": {
            "illumination": [light], "illuIntensities": [value], "timeLapsePeriod": 0, "numberOfImages": 1,
            "autoFocus": False, "autoFocusMin": 0, "autoFocusMax": 0, "autoFocusStepSize": 1,
            "zStack": False, "zStackMin": 0, "zStackMax": 0,
            "performanceMode": True, "performanceTriggerMode": trigger, "ome_write_individual_tiffs": True}})
    assert started.get("mode") == "performance", started
    assert client.wait_until(lambda: status()["status"] == "idle", SCAN_TIMEOUT), f"still runs after {SCAN_TIMEOUT} s"
    end = status()
    note(f"trigger by {trigger}: {end['frames_received']} pictures in {time.monotonic() - began:.1f} s")
    folder = client.get_json("/ExperimentController/getExperimentRuns", {"limit": 1})["runs"][0]["id"]
    pictures = {}
    for file in client.get_json("/FileManager/files", {"path": f"ExperimentController/{folder}"}):
        place = re.search(r"/t[^/]*_x(-?\d+)_y(-?\d+)_z[^/]*\.tif$", file["path"])
        if place:
            pictures[tuple(int(um) / 1000 for um in place.groups())] = file["path"]
    return end, pictures


def blocks(content):
    """A picture (the bytes of its file) as BLOCKS × n mean values, their mean 1."""
    picture = np.asarray(Image.open(io.BytesIO(content)), float)
    if picture.ndim == 3:
        picture = picture.mean(axis=2)
    size = max(picture.shape[1] // BLOCKS, 1)
    high, wide = (length // size for length in picture.shape)
    picture = picture[:high * size, :wide * size].reshape(high, size, wide, size).mean(axis=(1, 3))
    return picture / max(picture.mean(), 1e-9)


def likeness(one, other):
    return float(np.corrcoef(one.ravel(), other.ravel())[0, 1])


def snap(camera):
    """A new picture, as the bytes of a PNG."""
    time.sleep(LIGHT_SETTLE_S)
    response = client.get("/RecordingController/snapNumpyToFastAPI", timeout=MOVE_TIMEOUT, params={"detectorName": camera})
    assert response.status_code == 200, response.text
    return response.content


@pytest.mark.parametrize("trigger", ["software", "hardware"], ids=["by_computer", "by_cable"])
def test_nine_fields_nine_pictures(scope, trigger):
    stage, camera, light, value, places = scope
    end, files = run(places, light, value, trigger)
    if trigger == "hardware" and "no trigger signal" in str(end["error"]):
        pytest.skip(f"no cable from the board to the camera? {end['error']}")
    assert not end["error"], end["error"]
    counts = end["expected_frames"], end["triggers"], end["frames_received"], len(files)
    assert counts == (9, 9, 9, 9), f"asked for, triggered, received, saved: {counts}"
    saved = [min(files, key=lambda at: np.hypot(at[0] - x, at[1] - y)) for x, y in places]
    # the grid is one of whole motor steps
    assert np.abs(np.subtract(saved, places)).max() < 2 and len(set(saved)) == 9, f"planned {places}, saved {saved}"

    pictures = np.array([blocks(client.get(f"/FileManager/download{files[at]}").content) for at in saved])
    client.post_json("/LiveViewController/startLiveView", {"detectorName": camera}, timeout=MOVE_TIMEOUT)
    set_light(light, value)
    again = []                  # twice of each place
    for i in CHECKED:
        go_to(stage, *places[i])
        shots = snap(camera), snap(camera)
        attach(f"field {i}, taken again after the scan with {trigger} trigger", Image.open(io.BytesIO(shots[0])))
        again.append([blocks(shot) for shot in shots])
    # what is the same everywhere is the light, and dirt on the camera
    pictures -= pictures[list(CHECKED)].mean(axis=0)
    again = np.array(again) - np.mean(again, axis=0)
    for i, (one, other) in zip(CHECKED, again):
        if likeness(one, other) < SEEN:
            note(f"trigger by {trigger}: nothing to see at field {i}, so whether its picture shows it was not checked")
            continue
        alike = [likeness(one, picture) for picture in pictures]
        assert int(np.argmax(alike)) == i, (
            f"at field {i} it looks like the picture of field {int(np.argmax(alike))}; likeness {np.round(alike, 2)}")
        note(f"trigger by {trigger}: field {i} looks like its picture ({alike[i]:.2f}), "
             f"the next best is {sorted(alike)[-2]:.2f}")
