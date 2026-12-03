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
