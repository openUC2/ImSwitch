"""Encoder endpoints of UC2ConfigController: axis -> CAN node, modes, fault events."""
import logging
import types

from imswitch.imcontrol.controller.controllers.uc2config.encoder_api import EncoderApiMixin


class _Motor:
    def __init__(self):
        self.calls, self.callbacks = [], []

    def register_axis_event_callback(self, cb):
        self.callbacks.append(cb)

    def getAxisFeedback(self, node, axis=1):
        return {"mode": 2, "mode_name": "CORRECT", "positionErrorSteps": 3, "node_read": node}

    def getAxisCalibration(self, node, axis=1):
        return {"countsPerStep": 0.157, "calibrated": True}

    def setAxisMode(self, node, mode, axis=1):
        self.calls.append(("mode", node, mode))
        return True

    def resetAxis(self, node, policy="TRUST_ENCODER", axis=1):
        self.calls.append(("reset", node, policy))
        return True


class _Signal:
    def __init__(self):
        self.sent = []

    def emit(self, v):
        self.sent.append(v)


def _controller(axis_nodes=None):
    c = EncoderApiMixin()
    c._logger = logging.getLogger("test")
    motor = _Motor()
    c._master = types.SimpleNamespace(UC2ConfigManager=types.SimpleNamespace(
        ESP32=types.SimpleNamespace(motor=motor)))
    c._setupInfo = types.SimpleNamespace(uc2Config=types.SimpleNamespace(axisNodes=axis_nodes))
    c.sigAxisEncoderEvent = _Signal()
    c._initEncoderApi()
    return c, motor


def test_axes_map_to_the_firmware_default_nodes_or_the_setup():
    c, motor = _controller()
    assert c.getAxisEncoderStatus("x")["node"] == 11
    assert c.setAxisEncoderMode("Z", 1)["node"] == 13
    c, motor = _controller({"X": 21})
    assert c.getAxisEncoderStatus("X")["node"] == 21
    assert c.getAxisEncoderStatus("Q")["status"] == "error"


def test_modes_by_number_or_name_and_out_of_range_refused():
    c, motor = _controller()
    assert c.setAxisEncoderMode("X", "servo")["mode"] == 3
    assert c.setAxisEncoderMode("X", "2")["mode_name"] == "CORRECT"
    assert c.setAxisEncoderMode("X", 7)["status"] == "error"
    assert motor.calls == [("mode", 11, 3), ("mode", 11, 2)]


def test_status_carries_the_calibration_and_reset_passes_the_policy():
    c, motor = _controller()
    s = c.getAxisEncoderStatus("X")
    assert s["calibration"]["calibrated"] and s["mode_name"] == "CORRECT"
    assert c.resetAxisEncoder("X", "TRUST_STEPS")["status"] == "ok"
    assert motor.calls[-1] == ("reset", 11, "TRUST_STEPS")


def test_fault_events_are_kept_and_forwarded():
    c, motor = _controller()
    motor.callbacks[0]({"axis": 1, "fault": "STALL", "qid": 42, "node": 11})
    events = c.getAxisEncoderEvents()
    assert events[0]["fault"] == "STALL" and events[0]["qid"] == 42 and "time" in events[0]
    assert c.sigAxisEncoderEvent.sent[0]["fault"] == "STALL"


def test_a_board_without_encoder_support_answers_with_an_error():
    c, _ = _controller()
    c._master.UC2ConfigManager.ESP32.motor = None
    assert c.getAxisEncoderStatus("X")["status"] == "error"
