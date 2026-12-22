"""ImSwitch core changes for the SiLA interface (IMPLEMENTATION.md step 3): the focus ceiling
with its reason code for every interface, sigTravelLimitsChanged, and the HTTP refusal
during a plate hand-over."""
from types import SimpleNamespace

import pytest

from imswitch.imcontrol._test.unit.test_stage_travel_limits import stage_with_signal
from imswitch.imcontrol.model import workcell_lock
from imswitch.imcontrol.model.managers.positioners.PositionerManager import StageLimitError


def test_focus_ceiling_refuses_z_past_it_with_a_reason():
    stage, parent, refused = stage_with_signal(minZ=-5000, maxZ=12000, limitZenabled=True)
    stage.focusCeilingZ, stage.zTowardSign = 4000.0, 1
    stage.move(3000, "Z", is_absolute=True)                 # below the ceiling: fine
    with pytest.raises(StageLimitError) as e:
        stage.move(4500, "Z", is_absolute=True)
    assert e.value.reason == "focusCeiling" and refused[-1]["reason"] == "focusCeiling"
    stage.zTowardSign = -1                                  # +Z now moves away
    stage.move(4500, "Z", is_absolute=True)


def test_travel_limit_reason_code():
    stage, parent, refused = stage_with_signal(minX=0, maxX=10000, limitXenabled=True)
    with pytest.raises(StageLimitError) as e:
        stage.move(20000, "X", is_absolute=True)
    assert e.value.reason == "travelLimit"


def test_set_travel_limits_emits_the_change():
    stage, parent, _ = stage_with_signal()
    seen = []
    stage._commChannel.sigTravelLimitsChanged = SimpleNamespace(emit=seen.append)
    stage.setTravelLimits("X", 10, 900, True)
    assert seen[-1]["axis"] == "X" and (seen[-1]["min"], seen[-1]["max"]) == (10, 900)


def test_http_refused_during_a_handover_reads_and_stops_open():
    workcell_lock.set_handover_state(lambda: "ready for input")
    try:
        move = "/imswitch/api/PositionerController/movePositioner"
        assert "hand-over" in workcell_lock.http_refusal(move)
        assert workcell_lock.http_refusal("/imswitch/api/PositionerController/stopAllAxes") == ""
        assert workcell_lock.http_refusal(
            "/imswitch/api/PositionerController/getPositionerPositions") == ""
        token = workcell_lock.sila_call.set(True)       # the SiLA hand-over itself passes
        try:
            assert workcell_lock.http_refusal(move) == ""
        finally:
            workcell_lock.sila_call.reset(token)
    finally:
        workcell_lock.set_handover_state(None)


def test_stage_reads_and_sets_its_focus_guard():
    stage, parent, refused = stage_with_signal(minZ=-5000, maxZ=12000, limitZenabled=True,
                                               zTowardSample="negative", focusCeilingZ=-4000)
    assert (stage.zTowardSign, stage.focusCeilingZ, stage.zTowardSampleKnown) == (-1, -4000, True)
    with pytest.raises(StageLimitError):
        stage.move(-4500, "Z", is_absolute=True)          # past the ceiling, toward the sample
    seen = []
    stage._commChannel.sigTravelLimitsChanged = SimpleNamespace(emit=seen.append)
    stage.setFocusGuard(-4800, -1)                        # e.g. after a FRAME calibration
    stage.move(-4500, "Z", is_absolute=True)
    assert seen[-1] == {"positioner": stage.name, "axis": "Z", "focusCeiling": -4800.0,
                        "zTowardSign": -1}


def test_the_focus_ceiling_is_a_motor_setting_of_z():
    from imswitch.imcontrol.controller.controllers.UC2ConfigController import UC2ConfigController
    stage, parent, refused = stage_with_signal(zTowardSample="positive", focusCeilingZ=11885.9)
    props = {"focusCeilingZ": 11885.9}
    saved = []
    fake = SimpleNamespace(stages=stage, _setupInfo=SimpleNamespace(
        positioners={stage._name: SimpleNamespace(managerProperties=props)}))
    fake.saveMotorSettings = lambda **kw: saved.append(kw)
    with pytest.raises(StageLimitError, match="11886 µm, a software limit"):
        stage.move(12732, "Z", is_absolute=True)
    assert refused[-1]["axis"] == "Z"                     # the toast offers its settings
    limits = stage.getMotorSettingsForAxis("Z")["limits"]
    assert (limits["focusCeiling"], limits["zTowardSign"]) == (11885.9, 1)
    assert "focusCeiling" not in stage.getMotorSettingsForAxis("X")["limits"]

    def put(axis, **limits):
        return UC2ConfigController.setMotorSettingsForAxis(fake, axis, {"limits": limits})
    assert put("Z", focusCeiling=13000)["success"] and stage.focusCeilingZ == 13000
    stage.move(12732, "Z", is_absolute=True)
    with pytest.raises(StageLimitError):
        stage.move(13001, "Z", is_absolute=True)
    put("X", enabled=False)
    assert saved == [{"includeFocusCeiling": True}, {"includeFocusCeiling": False}]
    put("Z", focusCeiling=None)                           # none
    stage.move(20000, "Z", is_absolute=True)


def test_the_focus_ceiling_is_saved_only_when_it_was_set(monkeypatch):
    from imswitch.imcommon.model import initLogger
    from imswitch.imcontrol.controller.controllers.UC2ConfigController import UC2ConfigController
    from imswitch.imcontrol.model import configfiletools
    stage, _, _ = stage_with_signal(zTowardSample="positive", focusCeilingZ=11885.9)
    props, files = {"focusCeilingZ": 11885.9}, []
    monkeypatch.setattr(configfiletools, "loadOptions", lambda: (None, None))
    monkeypatch.setattr(configfiletools, "saveSetupInfo", lambda o, info: files.append(dict(props)))
    fake = SimpleNamespace(stages=stage, _UC2ConfigController__logger=initLogger("test"),
                           _setupInfo=SimpleNamespace(positioners={
                               stage._name: SimpleNamespace(managerProperties=props)}))
    stage.focusCeilingZ = None                            # lifted by a running FRAME calibration
    UC2ConfigController.saveMotorSettings(fake)
    assert files[-1]["focusCeilingZ"] == 11885.9
    stage.focusCeilingZ = 13000.0
    UC2ConfigController.saveMotorSettings(fake, includeFocusCeiling=True)
    assert files[-1]["focusCeilingZ"] == 13000.0
    stage.focusCeilingZ = None
    UC2ConfigController.saveMotorSettings(fake, includeFocusCeiling=True)
    assert "focusCeilingZ" not in files[-1]


def test_sila_policy_follows_the_calibrated_stage_unless_overridden():
    pytest.importorskip("sila")
    from imswitch.imcontrol.controller.controllers.sila2.io.config import load_policy
    from imswitch.imcontrol.model.SetupInfo import SiLA2Info
    props = {"zTowardSample": "negative", "focusCeilingZ": -4000}
    p = load_policy(SiLA2Info(), props, virtual_stage=False)
    assert (p.z_toward_sample, p.focus_ceiling_z, p.direction_measured) == ("negative", -4000, True)
    assert not p.guard_overridden
    stage = SimpleNamespace(zTowardSign=1, zTowardSampleKnown=True, focusCeilingZ=3000.0)
    p.sync_guard(stage)                                   # a new calibration
    assert (p.z_toward_sample, p.focus_ceiling_z) == ("positive", 3000.0)
    own = load_policy(SiLA2Info(zTowardSample="positive", focusCeilingZ=10.0), props, False)
    assert own.guard_overridden and own.focus_ceiling_z == 10.0
    own.sync_guard(stage)
    assert own.focus_ceiling_z == 10.0                    # the sila2 block wins
    unknown = load_policy(SiLA2Info(), {}, virtual_stage=False)
    assert not unknown.direction_measured and unknown.focus_ceiling_z is None
