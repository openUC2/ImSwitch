"""The stage on the CAN bus without a master board (UC2CANOpenStageManager), with a client that notes
what is written."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from imswitch.imcontrol.controller.controllers.UC2ConfigController import UC2ConfigController
from imswitch.imcontrol.model.managers.positioners import UC2CANOpenStageManager as module

OD = pytest.importorskip("uc2canopen").OD
NODES = {"X": 11, "Y": 12, "Z": 13, "A": 14}


def _stage(written, **properties):
    rs232 = SimpleNamespace(client=MagicMock(), node_for_axis=NODES.get, axis_for_node=lambda node: None,
                            sdo_write=lambda *what: written.append(what))
    rs232.client.motor.get_position.return_value = 0
    info = SimpleNamespace(axes=list("XYZA"), stageOffsets={}, forPositioning=True, forScanning=False,
                           resetOnClose=False, managerProperties={"rs232device": "CAN", **properties})
    return module.UC2CANOpenStageManager(info, "Stage", rs232sManager={"CAN": rs232}, commChannel=MagicMock())


def test_apply_motor_settings_writes_the_travel_range_to_the_nodes():
    written = []
    stage = _stage(written, minX=0, maxX=5000)
    controller = UC2ConfigController.__new__(UC2ConfigController)
    controller.stages = stage
    written.clear()

    assert controller.applyMotorSettingsToDevice()["success"]
    assert written == [(11, OD.MOTOR_MIN_POSITION, 1, 0, "i32"), (11, OD.MOTOR_MAX_POSITION, 1, 5000, "i32")]

    written.clear()
    assert stage.setMotorSettingsForAxis("Y", {"motion": {"maxPos": 700}})["errors"] == []
    assert written == [(12, OD.MOTOR_MAX_POSITION, 1, 700, "i32")]
