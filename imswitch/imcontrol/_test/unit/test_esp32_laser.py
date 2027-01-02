"""ESP32LEDLaserManager on uc2rest's simulated board (no hardware)."""
from types import SimpleNamespace

import pytest
from uc2rest import Refused
from uc2rest.simulated import _Refusal

from imswitch.imcontrol.model.managers.lasers.ESP32LEDLaserManager import ESP32LEDLaserManager
from imswitch.imcontrol.model.SetupInfo import LaserInfo

from .simulated_stage import Board, wait_for


def lasers(board, **channels):
    manager = SimpleNamespace(_esp32=board.client)
    return [ESP32LEDLaserManager(
        LaserInfo(analogChannel=None, digitalLine=None, managerName="ESP32LEDLaserManager",
                  managerProperties={"rs232device": "ESP32", "channel_index": channel},
                  valueRangeMin=0, valueRangeMax=1023, wavelength=488),
        name, rs232sManager={"ESP32": manager}) for name, channel in channels.items()]


def unreachable(request):
    raise _Refusal("unreachable", "node 30 does not answer")


def switched(board):
    return [(r["LASERid"], r["LASERval"]) for r in list(board.requests) if "LASERval" in r]


def test_the_gamepad_switches_one_laser_and_not_the_others():
    board = Board()
    red, blue = lasers(board, red=1, blue=2)
    red.setValue(100)
    red.setEnabled(True)
    board.event("laser", LASERid=2, LASERval=50)
    wait_for(lambda: blue.enabled)
    assert (blue.power, red.power, red.enabled) == (50, 100, True)
    board.event("laser", LASERid=2, LASERval=0)
    wait_for(lambda: not blue.enabled)
    assert blue.power == 50         # it comes back with this value when it is switched on


def test_a_laser_that_does_not_switch_is_an_error_for_the_one_who_waits():
    board = Board()
    laser, = lasers(board, red=1)
    board.answers["/laser_act"] = unreachable
    laser.setValue(100)
    laser.setEnabled(True)          # does not wait: only in the log
    with pytest.raises(Refused, match="node 30"):
        laser.setEnabled(True, getReturn=True)
    assert switched(board)[-1] == (1, 100)


def test_strobe_says_why_it_cannot():
    board = Board()
    laser, = lasers(board, red=4)
    board.answers["/laser_act"] = {"strobe": {"supported": 1, "enabled": 1}}
    assert laser.setStrobe(True, 1200.4, 20)["strobe"]["supported"] == 1
    assert board.requests[-1]["strobe"] == {"enable": 1, "delayUs": 1200, "widthUs": 20}
    board.answers["/laser_act"] = unreachable
    assert laser.setStrobe(False) == {"strobe": {}, "error": "node 30 does not answer (unreachable)"}
