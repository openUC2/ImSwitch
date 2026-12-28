"""
ESP32StageManager with arbitrary axis letters mapped to firmware stepperids,
against the real uc2rest Motor/Home and a fake serial link (no hardware).
"""
from types import SimpleNamespace
from unittest import mock

import pytest
from uc2rest.home import Home
from uc2rest.motor import Motor

from imswitch.imcontrol.model.managers.positioners.ESP32StageManager import ESP32StageManager
from imswitch.imcontrol.model.managers.positioners.PositionerManager import (PositionerManager,
                                                                             StageLimitError)


class FakeParent:
    """Just enough of UC2Client for uc2rest: records every command, answers /motor_get."""

    def __init__(self):
        self.serial = mock.Mock(is_connected=False, use_qid_done=True, DEBUG=False)
        self.logger = mock.Mock()
        self.sent = []
        self.positions = {}  # stepperid -> firmware steps

    def post_json(self, path, payload, **kwargs):
        self.sent.append(payload)
        if path == "/motor_get":
            # as the firmware: a bare request is answered {"motor": {"steppers": ...}}; a filtered one (CAN)
            # {"steppers": ...} with every id asked for, {"isDone": -1} where it knows no position
            if "motor" not in payload:
                return [{"motor": {"steppers": [{"stepperid": i, "position": p} for i, p in self.positions.items()]}}]
            return [{"steppers": [{"stepperid": s["stepperid"], "position": self.positions[s["stepperid"]]}
                                  if s["stepperid"] in self.positions else {"stepperid": s["stepperid"], "isDone": -1}
                                  for s in payload["motor"]["steppers"]]}]
        return {}

    def last(self, key):
        return next(p[key] for p in reversed(self.sent) if key in p)["steppers"]


def make_stage(axes, name="ESP32Stage", parent=None, **props):
    if parent is None:
        parent = FakeParent()
        parent.motor = Motor(parent=parent)
        parent.home = Home(parent)
    info = SimpleNamespace(axes=axes, managerProperties={"rs232device": "ESP32", **props}, stageOffsets={},
                           forPositioning=True, forScanning=False, resetOnClose=True)
    emitted = []
    comm = SimpleNamespace(sigUpdateMotorPosition=SimpleNamespace(emit=emitted.append),
                           sigHomingState=SimpleNamespace(emit=lambda *a: None))
    esp32 = SimpleNamespace(motor=parent.motor, home=parent.home)
    stage = ESP32StageManager(info, name, rs232sManager={"ESP32": SimpleNamespace(_esp32=esp32)}, commChannel=comm)
    return stage, parent, emitted


def ids(steppers):
    return sorted(s["stepperid"] for s in steppers)


def test_legacy_xyza_stage_keeps_its_ids():
    stage, parent, _ = make_stage(["X", "Y", "Z", "A"], stepsizeX=0.5)
    stage.move(100, "X")
    assert [(s["stepperid"], s["position"]) for s in parent.last("motor")] == [(1, 200)]
    stage.move((10, 20), "XY")
    assert ids(parent.last("motor")) == [1, 2]


def test_dual_axis_z_drives_a_too():
    stage, parent, _ = make_stage(["X", "Y", "Z"], isDualaxis=True)
    stage.move(50, "Z")
    assert ids(parent.last("motor")) == [0, 3]


def test_satellite_stage_shares_the_board():
    main, parent, mainEmitted = make_stage(["X", "Y", "Z", "A"])
    sat, _, satEmitted = make_stage(["B", "C", "D", "E"], name="Satellite", parent=parent,
                                    stepsizeC=0.5, homeBenabled=True, homeSpeedB=4000)
    sat.move(10, "C")
    assert [(s["stepperid"], s["position"]) for s in parent.last("motor")] == [(5, 20)]

    parent.motor._callback_motor_status({"steppers": [{"stepperid": 5, "position": 40}]})
    assert satEmitted[-1]["Satellite"]["C"] == 20 and "ESP32Stage" in mainEmitted[-1]

    parent.positions = {4: 7}
    assert sat.getPosition()["B"] == 7
    assert ids(parent.sent[-1]["motor"]["steppers"]) == [4, 5, 6, 7]   # CAN ids asked for explicitly

    sat.doHome("B")
    home = parent.last("home")[0]
    assert (home["stepperid"], home["speed"]) == (4, 4000)

    sat.stopAll()
    assert ids(parent.last("motor")) == [4, 5, 6, 7]
    assert list(sat.getMotorSettings()["axes"]) == ["B", "C", "D", "E"]
    assert sat.getMotorSettingsForAxis("C")["stepperId"] == 5


def test_custom_letters_need_an_id():
    with pytest.raises(ValueError):
        make_stage(["Q"])
    stage, parent, _ = make_stage(["Q"], axisIds={"Q": 8})
    stage.move(5, "Q")
    assert ids(parent.last("motor")) == [8]


def test_relative_move_is_counted_once_when_the_board_reports_meanwhile():
    """uc2rest counts a move into its position before sending it; a status message that
    arrives during the send pushed that into the stage, and move() added the step again."""
    stage, parent, _ = make_stage(["X", "Y", "Z", "A"])
    send = parent.post_json

    def post_json(path, payload, **kwargs):
        parent.motor._callback_motor_status({"steppers": [{"stepperid": 0, "position": 0}]})
        return send(path, payload, **kwargs)
    parent.post_json = post_json
    stage.move(1000, "Z", is_blocking=False)
    assert stage.position["Z"] == 1000
    stage.move(1000, "Z", is_blocking=False)
    assert stage.position["Z"] == 2000


def test_position_push_sharing_the_qid_does_not_read_as_zero():
    """A motor's position push carries the qid of that motor's last move; after the 254-qid
    wrap it can share the qid of a /motor_get and arrive first. Taken as the answer, every
    other axis read 0 (FRAME calibration 2026-11-12: "X reads 728.2 after a move to 19394.5")."""
    import inspect
    if "missing" not in inspect.signature(Motor.get_position).parameters:
        pytest.skip("uc2rest without get_position(missing=...)")
    stage, parent, _ = make_stage(["X", "Y", "Z"])
    stage.move(100, "X", is_absolute=True)
    stage.move(200, "Y", is_absolute=True)
    push = {"steppers": [{"stepperid": 0, "position": -29000, "isDone": 1}], "qid": 7}
    parent.post_json = lambda path, payload, **kw: [push]      # the answer itself got lost
    pos = stage.getPosition()
    assert pos["X"] == 100 and pos["Y"] == 200, pos           # last known, not 0


def test_no_axis_is_homed_while_homing_is_locked(monkeypatch):
    """SLM/DMD active: not at start, whatever the setup says, and not on request."""
    def homed(parent):
        return [p for p in parent.sent if "home" in p]

    enabled = {f"home{axis}enabled": 1 for axis in "XYZA"}
    monkeypatch.setattr(PositionerManager, "homingLock", "a vat is in the way.")
    stage, parent, _ = make_stage(["X", "Y", "Z", "A"], homeOnStartZ=1, homeOnStartA=1,
                                  frameHomeOnStart=1, **enabled)
    assert not homed(parent) and not stage.isFrameHomingActive()
    for home in (lambda: stage.doHome("Z"), stage.home_a, stage.frameHomingProcedure,
                 stage.zStageSyncProcedure):
        with pytest.raises(StageLimitError, match="a vat is in the way") as refused:
            home()
        assert refused.value.reason == "homingLocked"
    assert not homed(parent) and not stage.isFrameHomingActive()
    monkeypatch.setattr(PositionerManager, "homingLock", "")
    stage.doHome("Z")
    assert len(homed(parent)) == 1
