"""Setup files with one list per value of an objective become one record per objective."""
import copy
import json
from pathlib import Path

import pytest

import imswitch
from imswitch.imcontrol.model import Options, configfiletools
from imswitch.imcontrol.model.setup_conversion import convertSetup, isOldSetup
from imswitch.imcontrol.view.guitools.ViewSetupInfo import ViewSetupInfo

SETUPS = Path(imswitch.__file__).parent / "_data/user_defaults/imcontrol_setups"
OLD = {
    "pixelsizes": [1, 0.32], "NAs": [0.1, 0.75], "magnifications": [4, 20], "objectiveNames": ["4x", "20x Nikon"],
    "objectivePositions": [29000, 0], "zPositions": [0, 9746.25], "immersions": [], "exposures": [3, 14],
    "gains": [None, 0], "xyOffsets": [[0, 0], [12.5, -3]], "workingDistances": [16, 1], "noseDiameters": [None, 10],
    "limitModes": ["auto", "off"], "limitMargins": [None, 100],
    "guard": {"enabled": False, "parkedLens": False, "turretClearanceUm": 1500, "holder": {"enabled": True}},
    "homeDirection": 1, "moveSpeed": 15000, "calibrateOnStart": False, "active": True,
}
AFFINE = [[-0.12, 0.001, 0.0], [0.002, -0.12, 0.0]]


def _entry(matrix):
    return {"affine_matrix": matrix, "metrics": {"scale_x_um_per_pixel": 1.0}, "timestamp": "2026-12-01"}


def test_the_lists_become_one_record_per_lens():
    setup = ViewSetupInfo.from_dict(convertSetup({"objective": copy.deepcopy(OLD)}), infer_missing=True)
    four, twenty = setup.objective.slots
    assert (four.slot, four.name, four.magnification, four.NA, four.turretA) == (0, "4x", 4, 0.1, 29000)
    assert four.focusZ is None and four.gain is None and four.noseDiameterMm is None and four.xyOffset == [0, 0]
    assert (twenty.slot, twenty.focusZ, twenty.workingDistanceMm, twenty.noseDiameterMm) == (1, 9746.25, 1, 10)
    assert (twenty.xyOffset, twenty.exposureMs, twenty.gain, twenty.immersion) == ([12.5, -3], 14, 0, "")
    o = setup.objective
    assert o.protect and o.retractUm == 1500 and o.holder == {"enabled": True} and o.glassUm is None
    assert (o.homeDirection, o.moveSpeed, o.calibrateOnStart, o.active) == (1, 15000, False, True)


def test_a_calibration_goes_to_the_lens_it_was_made_with():
    setup = convertSetup({
        "detectors": {"Wide": {}, "ObservationCamera": {}}, "objective": copy.deepcopy(OLD),
        "PixelCalibration": {"defaultAffineMatrix": [[1, 0, 0], [0, 1, 0]], "affineCalibrations": {
            "Wide::1": _entry(AFFINE), "ObservationCamera::1": _entry([[9, 0, 0], [0, 9, 0]]),
            "0": _entry([[1, 0, 0], [0, 1, 0]])}}})
    four, twenty = setup["objective"]["slots"]
    assert twenty["cameras"] == {"Wide": AFFINE}        # measured: the pixel size of the list is not needed
    assert four["cameras"] == {"Wide": 1}               # not measured: only the pixel size is known
    assert twenty["calibrated"] == {"Wide": "2026-12-01"} and "calibrated" not in four
    assert setup["PixelCalibration"] == {"cameras": {"ObservationCamera": [[9, 0, 0], [0, 9, 0]]}}


def test_the_stored_z_limits_go_and_the_direction_is_kept_with_the_stage():
    lenses = {"slots": [{"name": "4x", "magnification": 4, "focusZ": 5000}]}
    cameras = {"cameras": {"ObservationCamera": AFFINE}}
    setup = {"objective": lenses, "PixelCalibration": cameras, "sila2": {"enabled": True, "zTowardSample": "negative", "focusCeilingZ": 900},
             "positioners": {"Stage": {"managerProperties": {"zTowardSample": "positive", "focusCeilingZ": 160000.0, "maxZ": 1}}}}
    assert isOldSetup(setup)            # a copy of the file is kept
    convertSetup(setup)
    assert not isOldSetup(setup) and setup["sila2"] == {"enabled": True}
    assert setup["positioners"]["Stage"]["managerProperties"] == {"zTowardSample": "negative", "maxZ": 1}
    assert setup["objective"] == lenses and setup["PixelCalibration"] == cameras        # already in today's form


def test_a_stand_without_objectives_keeps_its_calibration():
    setup = convertSetup({"detectors": {"Cam": {}}, "PixelCalibration": {"affineCalibrations": {
        "Cam::default": _entry(AFFINE)}}})
    assert setup["PixelCalibration"] == {"cameras": {"Cam": AFFINE}} and "objective" not in setup


def test_only_the_new_form_is_written_and_it_reads_the_same_again():
    setup = ViewSetupInfo.from_dict(convertSetup({
        "detectors": {"Wide": {"managerName": "VirtualCameraManager", "managerProperties": {}}},
        "objective": copy.deepcopy(OLD), "PixelCalibration": {"affineCalibrations": {"Wide::1": _entry(AFFINE)}}}),
        infer_missing=True)
    written = json.loads(setup.to_json())
    assert not isOldSetup(written) and not {"guard", "pixelsizes"} & set(written["objective"])
    assert written["objective"]["slots"][1]["cameras"] == {"Wide": AFFINE}
    assert "slot" not in written["objective"]["slots"][0]       # it is the place in the list
    before = copy.deepcopy(written)
    assert convertSetup(written) == before
    assert ViewSetupInfo.from_dict(written, infer_missing=True).objective == setup.objective


@pytest.mark.parametrize("path", sorted(SETUPS.glob("*.json")), ids=lambda p: p.stem)
def test_the_bundled_setups(path):
    old = json.loads(path.read_text())
    converted = convertSetup(copy.deepcopy(old))
    setup = ViewSetupInfo.from_dict(converted, infer_missing=True)
    if not old.get("objective"):
        assert setup.objective is None
        return
    if "slots" in old["objective"]:         # an ImSwitch of today has saved it
        assert converted == old
        return
    for slot, lens in enumerate(setup.objective.slots):
        assert lens.name == old["objective"]["objectiveNames"][slot]
        assert lens.turretA == old["objective"]["objectivePositions"][slot]
        assert lens.magnification == old["objective"]["magnifications"][slot]
        assert lens.configured == (bool(lens.name) and lens.magnification > 0)


def test_the_last_file_an_older_imswitch_can_read_is_kept(tmp_path, monkeypatch):
    monkeypatch.setattr(configfiletools, "_setupFilesDir", str(tmp_path))
    path, options = tmp_path / "frame.json", Options(setupFileName="frame.json")
    path.write_text(json.dumps({"objective": OLD}))
    setup = configfiletools.loadSetupInfo(options, ViewSetupInfo)
    for speed in (10000, 9000):
        setup.objective.moveSpeed = speed
        configfiletools.saveSetupInfo(options, setup)
    assert json.loads((tmp_path / "frame.json.before-objective-records").read_text()) == {"objective": OLD}
    assert configfiletools.loadSetupInfo(options, ViewSetupInfo).objective.moveSpeed == 9000
    assert configfiletools.getSetupList() == ["frame.json"]
