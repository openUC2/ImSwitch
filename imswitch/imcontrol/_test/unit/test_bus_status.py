"""getBusStatus: the E-stop as the board reads it now, also when it was pressed before connect."""
import types

from imswitch.imcontrol.controller.controllers.UC2ConfigController import UC2ConfigController
from imswitch.imcontrol.model.managers.UC2ConfigManager import UC2ConfigManager
from imswitch.imcontrol.model.managers.rs232.VirtualESP32Manager import VirtualESP32Manager


def _bus_status(manager):
    ctl = types.SimpleNamespace(_master=types.SimpleNamespace(UC2ConfigManager=manager))
    return UC2ConfigController.getBusStatus(ctl)


def test_press_and_release_on_the_virtual_board():
    esp = VirtualESP32Manager(types.SimpleNamespace(managerProperties={"noiseC": 0.0}), "ESP32")
    manager = UC2ConfigManager(None, {"rs232sManager": {"ESP32": esp}})
    try:
        assert _bus_status(manager)["emergencyActive"] is False
        esp._esp32.serial.writeSerial({"task": "/estop_sim", "active": 1})
        status = _bus_status(manager)
        assert status["emergencyActive"] is True and status["available"] is False
        esp._esp32.serial.writeSerial({"task": "/estop_sim", "active": 0})
        assert _bus_status(manager)["emergencyActive"] is False
    finally:
        esp.finalize()


def test_button_pressed_before_imswitch_connected():
    # the press event went out before the serial port was open: only the reading knows it
    manager = types.SimpleNamespace(getBusPower=lambda: 1, isEmergencyActive=lambda: False,
                                    getEstop=lambda: {"estopActive": 1})
    status = _bus_status(manager)
    assert status["emergencyActive"] is True and status["available"] is False


def test_firmware_without_the_estop_reading_falls_back_to_the_events():
    manager = types.SimpleNamespace(getBusPower=lambda: 1, isEmergencyActive=lambda: True,
                                    getEstop=lambda: {})
    assert _bus_status(manager)["emergencyActive"] is True
