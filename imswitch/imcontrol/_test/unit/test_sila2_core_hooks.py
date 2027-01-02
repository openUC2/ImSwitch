"""ImSwitch core changes for the SiLA interface (IMPLEMENTATION.md step 3): the reason code of a
refused move, sigTravelLimitsChanged, and the HTTP refusal during a plate hand-over."""
from types import SimpleNamespace

import pytest

from imswitch.imcontrol._test.unit.simulated_stage import make_stage
from imswitch.imcontrol.model import workcell_lock
from imswitch.imcontrol.model.managers.positioners.PositionerManager import StageLimitError


def test_travel_limit_reason_code():
    stage, _ = make_stage(minX=0, maxX=10000, limitXenabled=True)
    with pytest.raises(StageLimitError) as e:
        stage.move(20000, "X", is_absolute=True)
    assert e.value.reason == "travelLimit"


def test_set_travel_limits_emits_the_change():
    stage, _ = make_stage()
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


def test_the_stage_reads_and_is_told_the_z_direction():
    stage, _ = make_stage(zTowardSample="negative")
    assert (stage.zTowardSign, stage.zTowardSampleKnown) == (-1, True)
    seen = []
    stage._commChannel.sigTravelLimitsChanged = SimpleNamespace(emit=seen.append)
    stage.setZTowardSample(1)                             # e.g. after a FRAME calibration
    assert stage.zTowardSign == 1 and stage._positionerInfo.managerProperties["zTowardSample"] == "positive"
    assert seen[-1] == {"positioner": stage.name, "axis": "Z", "zTowardSign": 1}


def test_sila_policy_follows_the_direction_of_the_stage():
    pytest.importorskip("sila")
    from imswitch.imcontrol.controller.controllers.sila2.io.config import load_policy
    from imswitch.imcontrol.model.SetupInfo import SiLA2Info
    p = load_policy(SiLA2Info(), {"zTowardSample": "negative"}, virtual_stage=False)
    assert (p.z_toward_sample, p.direction_measured) == ("negative", True)
    p.sync_direction(SimpleNamespace(zTowardSign=1, zTowardSampleKnown=True))       # a new calibration
    assert p.z_toward_sample == "positive"
    unknown = load_policy(SiLA2Info(), {}, virtual_stage=False)
    assert unknown.z_toward_sample == "positive" and not unknown.direction_measured
