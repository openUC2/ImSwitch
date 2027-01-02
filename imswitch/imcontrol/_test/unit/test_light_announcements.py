"""LaserController tells the UI about every light that changed, whoever switched it."""
from types import SimpleNamespace

from imswitch.imcontrol.controller.controllers.LaserController import LaserController


def test_only_changes_are_announced():
    sent = []
    red = SimpleNamespace(power=0, enabled=False)
    shutter = SimpleNamespace(enabled=0)                 # no power, and 0 for off
    ctrl = LaserController.__new__(LaserController)
    ctrl._announced = {}
    ctrl._master = SimpleNamespace(lasersManager=[("640", red), ("shutter", shutter)])
    ctrl._commChannel = SimpleNamespace(sigUpdateLaserPower=SimpleNamespace(emit=sent.append))

    ctrl.announceLights()
    assert sent.pop() == {"640": {"enabled": False, "power": 0.0}, "shutter": {"enabled": False}}
    ctrl.announceLights()
    assert sent == []
    red.enabled, red.power = 1, 300                      # a run sets the manager directly
    ctrl.announceLights()
    assert sent.pop() == {"640": {"enabled": True, "power": 300.0}}
    ctrl.announceLights(everything=True)                 # for pages that missed it
    assert set(sent.pop()) == {"640", "shutter"}
