"""ESP32Manager and UC2ConfigManager: a board that is there, is not there, or has another firmware."""
import types

import pytest
import uc2rest
from serial.tools import list_ports
from uc2rest.simulated import SimulatedBoard

from imswitch.imcontrol.model.managers.InstrumentMetadataManager import InstrumentMetadataManager
from imswitch.imcontrol.model.managers.UC2ConfigManager import UC2ConfigManager
from imswitch.imcontrol.model.managers.rs232.ESP32Manager import ESP32Manager


@pytest.fixture
def start():
    """start(serialport): the board's manager and the UC2ConfigManager on top of it."""
    managers = []

    def factory(serialport):
        info = types.SimpleNamespace(managerProperties={"serialport": serialport, "baudrate": 921600})
        board = ESP32Manager(info, "ESP32")
        managers.append(board)
        setup = types.SimpleNamespace(rs232devices={"ESP32": info})
        return board, UC2ConfigManager(None, {"rs232sManager": {"ESP32": board}}, setup)

    yield factory
    for board in managers:
        board.finalize()


def test_a_board_that_fits(start):
    board, config = start(SimulatedBoard())
    assert board._esp32 is board.client is config.ESP32
    assert board.problem() is config.problem() is None
    assert config.isConnected() and config.ping()
    info = config.getFirmwareInfo()
    assert info["fwVersion"] == "simulated" and info["isMaster"] and info["serialport"] == "mock"
    board.finalize()
    assert not config.isConnected() and not config.ping()


def test_no_board(start):
    board, config = start("/dev/not-there")
    assert board.problem()["solution"] is None and "/dev/not-there" in board.problem()["message"]
    with pytest.raises(RuntimeError, match="/dev/not-there"):
        board._esp32
    assert not hasattr(config, "ESP32") and not config.isConnected() and not config.ping()
    assert config.getFirmwareInfo() == {} and config.serialport is None
    assert config.getEstop() == {} and config.getBusPower() is None


def test_a_setup_from_another_computer(start, monkeypatch):
    """Its port does not exist here: the board is looked for on the ports that do."""
    hardware = SimulatedBoard()

    def open_port(port, *args, **kwargs):
        if port != "/dev/ttyUSB7":
            raise OSError(port)
        return hardware

    monkeypatch.setattr(list_ports, "comports", lambda: [types.SimpleNamespace(
        device=name, description="CP2102 USB to UART", serial_number=None) for name in ("/dev/ttyUSB6", "/dev/ttyUSB7")])
    monkeypatch.setattr("uc2rest.mserial.serial.Serial", open_port)
    board, config = start("/dev/cu.usbserial-0001")
    assert board._esp32 is board.client and board.problem() is None

    board, config = start("/dev/ttyUSB6")       # this one is here: it is not replaced by another
    assert "/dev/ttyUSB6" in board.problem()["message"] and not config.isConnected()


def test_a_board_with_another_firmware(start):
    board, config = start(SimulatedBoard(protocol=None))
    assert board.problem()["solution"] == "update"
    with pytest.raises(RuntimeError, match="firmware"):
        board._esp32
    assert not hasattr(config, "ESP32")
    info = config.getFirmwareInfo()         # what the update needs to know
    assert info["pindef"] == "UC2_canopen_master" and info["isMaster"] and not info["connected"]
    assert info["serialport"] == config.serialport == "mock"


def test_a_node_with_another_firmware(start):
    hardware = SimulatedBoard()
    hardware.nodes[11] = 2
    board, config = start(hardware)
    assert board.problem()["solution"] == "update" and "11" in board.problem()["message"]
    with pytest.raises(RuntimeError, match="11"):
        board._esp32
    assert config.isConnected() and config.ESP32 is board.client        # it can be updated

    hardware.nodes[11] = uc2rest.PROTOCOL
    config.initSerial()
    assert board._esp32 is board.client and board.problem()["solution"] == "restart"


def test_a_board_that_comes_later(start, monkeypatch):
    from imswitch.imcontrol.model import configfiletools
    saved = []
    monkeypatch.setattr(configfiletools, "loadOptions", lambda: ("options", False))
    monkeypatch.setattr(configfiletools, "saveSetupInfo", lambda options, setup: saved.append(
        setup.rs232devices["ESP32"].managerProperties["serialport"]))
    board, config = start("/dev/not-there")
    with pytest.raises(uc2rest.UC2Error, match="/dev/nor-there"):
        config.setSerialConfig(port="/dev/nor-there")
    assert saved == []

    hardware = SimulatedBoard()
    assert config.setSerialConfig(port=hardware)["connected"] is True
    assert saved == [hardware] and config.ESP32 is board._esp32
    assert board.problem()["solution"] == "restart"         # its stage and lasers were not made


def test_a_board_that_comes_later_with_another_firmware(start, monkeypatch):
    from imswitch.imcontrol.model import configfiletools
    saved = []
    monkeypatch.setattr(configfiletools, "loadOptions", lambda: ("options", False))
    monkeypatch.setattr(configfiletools, "saveSetupInfo", lambda *a: saved.append(a))
    board, config = start("/dev/not-there")
    assert config.setSerialConfig(port=SimulatedBoard(protocol=None))["connected"] is False
    assert len(saved) == 1 and config.problem()["solution"] == "update"


def test_the_emergency_stop(start):
    hardware = SimulatedBoard()
    board, config = start(hardware)
    events = []
    assert config.registerEmergencyCallback(events.append)
    hardware.event("estop", active=1)
    assert config.ping()                    # events before its answer have been read
    import time
    until = time.monotonic() + 2
    while not events and time.monotonic() < until:
        time.sleep(0.01)
    assert events[0]["active"] == 1 and config.isEmergencyActive()


def test_a_raw_command_returns_what_the_board_says(start):
    from imswitch.imcontrol.controller.controllers.UC2ConfigController import UC2ConfigController
    _, config = start(SimulatedBoard())
    ctrl = UC2ConfigController.__new__(UC2ConfigController)
    ctrl._master = types.SimpleNamespace(UC2ConfigManager=config)
    assert ctrl.writeSerial('{"task": "/state_get"}')["ok"] == 1
    refused = ctrl.writeSerial({"task": "/motr_act"})
    assert (refused["ok"], refused["error"]) == (0, "unknown_task")
    assert "error" in ctrl.writeSerial("{no JSON") and "error" in ctrl.writeSerial("{}")


def test_a_setup_without_a_board():
    config = UC2ConfigManager(None, {"rs232sManager": {}})
    assert not hasattr(config, "ESP32") and config.problem() is None
    assert config.getFirmwareInfo() == {} and config.serialport is None and not config.isConnected()


# Copyright (C) 2020-2026 ImSwitch developers
# This file is part of ImSwitch.
#
# ImSwitch is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# ImSwitch is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.


def test_the_metadata_of_the_pictures_name_the_firmware(start):
    board, _ = start(SimulatedBoard())
    known = InstrumentMetadataManager(lowLevelManagers={"rs232sManager": {"ESP32": board}})
    assert known._instrument_info.firmware_version == "simulated"
    assert InstrumentMetadataManager(lowLevelManagers={"rs232sManager": {}})._instrument_info.firmware_version == ""
