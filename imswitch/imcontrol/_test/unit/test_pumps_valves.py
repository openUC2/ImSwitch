"""Pump and valve managers: unit conversion, blocking and stopping, positions."""
import threading
import time
from types import SimpleNamespace

import pytest
from uc2rest import NoAnswer

from imswitch.imcontrol.model.SetupInfo import PeripheralInfo, SetupInfo
from imswitch.imcontrol.model.managers.PumpsManager import PumpsManager
from imswitch.imcontrol.model.managers.ValvesManager import ValvesManager
from imswitch.imcontrol.model.managers.pumps.DCMotorPumpManager import DCMotorPumpManager
from imswitch.imcontrol.model.managers.pumps.LaserPumpManager import LaserPumpManager
from imswitch.imcontrol.model.managers.pumps.PositionerPumpManager import PositionerPumpManager
from imswitch.imcontrol.model.managers.pumps.VirtualPumpManager import VirtualPumpManager
from imswitch.imcontrol.model.managers.valves.DigitalOutValveManager import DigitalOutValveManager
from imswitch.imcontrol.model.managers.valves.LaserValveManager import LaserValveManager


class Devices(dict):
    """A MultiManager stand-in: name -> device."""

    def getAllDeviceNames(self):
        return list(self)


class FakeLaser:
    valueRangeMax = 1023

    def __init__(self):
        self.calls = []

    def setValue(self, value):
        self.calls.append(("value", value))

    def setEnabled(self, enabled):
        self.calls.append(("enabled", enabled))


class FakeStage:
    axes = ["X", "Y", "Z", "A"]
    stepSizes = {"A": 2.0}

    def __init__(self):
        self.calls = []

    def move(self, **kw):
        self.calls.append(("move", kw))

    def moveForever(self, speed):
        self.calls.append(("forever", speed))

    def forceStop(self, axis):
        self.calls.append(("stop", axis))


def info(manager, **props):
    return PeripheralInfo(managerName=manager, managerProperties=props)


def test_laser_pump_sets_pwm_for_the_rate_and_times_the_volume():
    laser = FakeLaser()
    pump = LaserPumpManager(info("LaserPumpManager", laser="pump", maxRateUlMin=600), "p",
                            lasersManager=Devices(pump=laser))
    pump.pump_volume(1, 300)                         # 0.2 s at half speed
    assert laser.calls[:2] == [("value", 1023 / 2), ("enabled", True)]
    assert laser.calls[-2:] == [("enabled", False), ("value", 0)]
    pump.run(60)
    assert laser.calls[-2][1] == pytest.approx(102.3) and laser.calls[-1] == ("enabled", True)
    with pytest.raises(ValueError, match="one way"):
        pump.pump_volume(-1, 60)
    with pytest.raises(ValueError, match="one way"):
        pump.run(-60)
    threading.Timer(0.1, pump.stop).start()
    t0 = time.monotonic()
    pump.pump_volume(1000, 60)                       # would take 1000 s
    assert time.monotonic() - t0 < 2 and laser.calls[-1] == ("value", 0)


def test_positioner_pump_moves_its_axis_in_positioner_units():
    stage = FakeStage()
    pump = PositionerPumpManager(info("PositionerPumpManager", axis="A", stepsPerUl=100,
                                      maxRateUlMin=600), "p", positionersManager=Devices(s=stage))
    pump.pump_volume(-5, 300)                        # backwards, 300 µL/min
    kind, kw = stage.calls[0]
    assert kind == "move" and kw["axis"] == "A" and kw["is_blocking"] is True
    assert kw["value"] == -500 * 2.0                 # steps x stepSize
    assert kw["speed"] == 500                        # steps/s
    pump.run(-60)
    assert stage.calls[1] == ("forever", {"A": -100})
    pump.stop()
    assert stage.calls[2] == ("stop", "A")
    with pytest.raises(ValueError):
        pump.pump_volume(1, 601)
    with pytest.raises(ValueError, match="no axis B"):
        PositionerPumpManager(info("PositionerPumpManager", axis="B", stepsPerUl=1), "q",
                              positionersManager=Devices(s=stage))


def test_a_stepper_pump_whose_motor_did_not_arrive_says_so():
    stage = FakeStage()
    pump = PositionerPumpManager(info("PositionerPumpManager", stepsPerUl=1), "p", positionersManager=Devices(s=stage))
    stage.move = lambda **kw: "error"               # its motor board stopped answering
    with pytest.raises(RuntimeError, match="volume is wrong.*'error'"):
        pump.pump_volume(10, 600)
    stage.move = lambda **kw: "stopped"             # by stop()
    pump.pump_volume(10, 600)


def test_virtual_pump_counts_volume_and_stops_early():
    pump = VirtualPumpManager(info("VirtualPumpManager", speedup=600), "v")
    pump.pump_volume(100, 600)                       # 10 s of pumping in 1/60 s
    assert pump.pumpedUl == pytest.approx(100)
    slow = VirtualPumpManager(info("VirtualPumpManager"), "s")
    threading.Timer(0.2, slow.stop).start()
    t0 = time.monotonic()
    slow.pump_volume(1000, 60)                       # would take 1000 s
    assert time.monotonic() - t0 < 2
    assert 0 < slow.pumpedUl < 10 and not slow.running


def test_valves_switch_by_position_name():
    laser = FakeLaser()
    valve = LaserValveManager(info("LaserValveManager", laser="v",
                                   positions={"closed": 0, "open": 800}), "inlet",
                              lasersManager=Devices(v=laser))
    valve.set_position("open")
    valve.set_position("closed")
    assert laser.calls == [("value", 800.0), ("enabled", True), ("value", 0.0), ("enabled", False)]
    assert valve.position == "closed" and valve.positions == ["closed", "open"]
    with pytest.raises(ValueError, match="no position"):
        valve.set_position("half")

    out = SimpleNamespace(calls=[])
    out.set_digitalout = lambda **kw: out.calls.append(kw)
    board = {"rs232sManager": {"ESP32": SimpleNamespace(_esp32=SimpleNamespace(digitalout=out))}}
    multi = DigitalOutValveManager(info("DigitalOutValveManager", positions={
        "sample": {"1": 1, "2": 0}, "waste": {"1": 0, "2": 1}}), "inlet", **board)
    multi.set_position("waste")
    assert out.calls == [{"digitaloutid": 1, "digitaloutval": 0},
                         {"digitaloutid": 2, "digitaloutval": 1}]


def test_setup_blocks_become_managers():
    setup = SetupInfo.from_dict({
        "pumps": {"peristaltic": {"managerName": "LaserPumpManager",
                                  "managerProperties": {"laser": "pwm1", "maxRateUlMin": 500}}},
        "valves": {"inlet": {"managerName": "VirtualValveManager",
                             "managerProperties": {"positions": {"sample": 1, "waste": 0}}}},
    })
    pumps = PumpsManager(setup.pumps, lasersManager=Devices(pwm1=FakeLaser()))
    valves = ValvesManager(setup.valves)
    assert pumps.getAllDeviceNames() == ["peristaltic"]
    assert pumps["peristaltic"].laserName == "pwm1"
    valves["inlet"].set_position("sample")
    assert valves["inlet"].history == [1]
    assert SetupInfo.from_dict({}).pumps == {}


class FakeDCBoard:
    """uc2rest's view of the XIAO microscopy board: the motor runs for its on-time in real time."""

    def __init__(self):
        self.motor = self
        self.calls, self.answers, self.is_dc = [], True, True
        self.booked, self.duty, self.since, self.end = 0.0, 0, 0.0, 0.0

    def is_dc_board(self):
        return self.is_dc

    def _book(self):
        now = min(time.monotonic(), self.end)
        self.booked += max(0.0, now - self.since) * 1000 * ((self.duty > 0) - (self.duty < 0))
        self.since = now

    def run_dc(self, axis, duty, on_time_ms=None):
        self._book()
        self.calls.append((axis, duty, on_time_ms))
        self.duty, self.since = duty, time.monotonic()
        self.end = self.since + (1e9 if on_time_ms is None else on_time_ms / 1000) * (duty != 0)
        if not self.answers:
            raise NoAnswer("the board on COM3 did not answer")

    def get_dc(self, axis):
        self._book()
        return {"on_time_ms": self.booked, "isDone": time.monotonic() >= self.end}


def dc_pump(board, **props):
    props = {"rs232device": "ESP32Pump", "calibration": [[200, 60], [1000, 600]], **props}
    return DCMotorPumpManager(info("DCMotorPumpManager", **props), "p",
                              rs232sManager={"ESP32Pump": SimpleNamespace(_esp32=board)})


def test_dc_pump_turns_rate_into_duty_and_volume_into_on_time():
    board = FakeDCBoard()
    pump = dc_pump(board)
    pump.pump_volume(2, 600)                         # 2 µL at 10 µL/s
    pump.pump_volume(-1, 330)                        # half way between the points, backwards
    assert board.calls == [("A", 1000, 200), ("A", -600, 182)]
    assert not pump.running
    pump.run(-60)
    pump.stop()
    assert board.calls[2:] == [("A", -200, None), ("A", 0, None)]
    inverted = dc_pump(board, invert=True, axis="X")
    inverted.pump_volume(1, 600)
    assert board.calls[-1] == ("X", -1000, 100)
    for rate in (59, 601):                           # outside the calibration
        with pytest.raises(ValueError):
            pump.run(rate)
    with pytest.raises(ValueError, match="calibration"):
        dc_pump(board, calibration=[[200, 100], [400, 50]])


def test_dc_pump_stops_half_way():
    board = FakeDCBoard()
    pump = dc_pump(board)
    threading.Timer(0.2, pump.stop).start()
    t0 = time.monotonic()
    pump.pump_volume(1000, 60)                       # would take 1000 s
    assert time.monotonic() - t0 < 2
    assert board.calls[-1] == ("A", 0, None) and not pump.running


def test_dc_pump_reports_a_volume_it_did_not_pump():
    board = FakeDCBoard()
    pump = dc_pump(board)

    def reboot():                                    # e.g. a brown-out: counter and motor reset
        board.booked, board.duty, board.end = 0.0, 0, 0.0
    threading.Timer(0.2, reboot).start()
    with pytest.raises(RuntimeError, match="instead of 0.5 s"):
        pump.pump_volume(5, 600)
    board.answers = False
    with pytest.raises(RuntimeError, match="may still run.*COM3"):
        pump.pump_volume(5, 600)
    assert board.calls[-2:] == [("A", 0, None)] * 2         # the stop was sent twice


def test_dc_pump_whose_board_is_not_there_says_why():
    class Missing:                                          # an ESP32Manager without a board
        @property
        def _esp32(self):
            raise RuntimeError("There is no UC2 board on COM3")
    pump = DCMotorPumpManager(info("DCMotorPumpManager", rs232device="ESP32Pump", calibration=[[200, 60], [1000, 600]]),
                              "p", rs232sManager={"ESP32Pump": Missing()})
    with pytest.raises(RuntimeError, match="no UC2 board on COM3"):
        pump.pump_volume(5, 600)


def test_dc_pump_never_commands_the_stage_controller():
    board = FakeDCBoard()
    board.is_dc = False                              # its axis A is the objective turret
    pump = dc_pump(board)
    for action in (lambda: pump.pump_volume(5, 600), lambda: pump.run(600), pump.stop):
        with pytest.raises(RuntimeError, match="check its deviceID"):
            action()
    assert board.calls == []
