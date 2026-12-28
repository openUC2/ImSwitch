"""Several LED matrices in one setup: the lamp and a light strip on a CAN node of its own.

The commands go through uc2rest's LedMatrix to the virtual ESP32, which answers like the CAN
master; ``shown`` is what each LED board was told last.
"""
import types

import pytest
import uc2rest
from fastapi import HTTPException

from imswitch.imcontrol.controller import lights
from imswitch.imcontrol.controller.controllers.LEDMatrixController import LEDMatrixController
from imswitch.imcontrol.controller.controllers.UC2ConfigController import UC2ConfigController
from imswitch.imcontrol.controller.controllers.experiment_controller.hardware_api import HardwareMixin
from imswitch.imcontrol.model.managers.LEDMatrixs.LEDMatrixManager import LEDMatrixError
from imswitch.imcontrol.model.managers.LEDMatrixsManager import LEDMatrixsManager
from imswitch.imcontrol.model.managers.rs232.VirtualESP32Manager import VirtualUC2Client
from imswitch.imcontrol.model.SetupInfo import LEDMatrixInfo

pytestmark = pytest.mark.skipif(not hasattr(uc2rest.UC2Client, "get_led"),
                                reason="a second LED board needs uc2-rest 0.2.0.52")
LAMP, STRIP = 30, 31    # CAN nodes


def _info(**properties):
    return LEDMatrixInfo(analogChannel=None, digitalLine=None, managerName="ESP32LEDMatrixManager",
                         managerProperties={"rs232device": "ESP32", **properties})


def _matrices(esp32, **infos):
    return LEDMatrixsManager(infos, rs232sManager={"ESP32": types.SimpleNamespace(_esp32=esp32)})


class Light:
    """A channel of the lasers manager."""
    valueRangeMin, valueRangeMax = 0, 1023

    def __init__(self, power=0, enabled=False):
        self.power, self.enabled = power, enabled

    def setValue(self, value):
        self.power = value

    def setEnabled(self, enabled):
        self.enabled = enabled


class Lasers(dict):
    def getAllDeviceNames(self):
        return list(self)


@pytest.fixture
def master():
    esp32 = VirtualUC2Client({})
    # the strip first: which one is the lamp must not depend on the order in the setup
    matrices = _matrices(esp32, Strip=_info(Nx=41, Ny=1, ledNodeId=STRIP), Ring=_info(Nx=8, Ny=8))
    return types.SimpleNamespace(
        LEDMatrixsManager=matrices, leds=esp32.leds,
        lasersManager=Lasers(LED=Light(400, True), Laser488=Light(0), Pump=Light(700, True)),
        pumpsManager=[("Pump A", types.SimpleNamespace(laserName="Pump"))])


@pytest.fixture
def logger():
    log = types.SimpleNamespace(warnings=[], debug=print, info=print)
    log.warning = log.warnings.append
    return log


def _rgb(command):
    return command["action"], command["r"], command["g"], command["b"]


def test_each_matrix_switches_its_own_board(master):
    strip, ring = master.LEDMatrixsManager["Strip"], master.LEDMatrixsManager["Ring"]
    # at the start the strip is dark, and the lamp gets no command
    assert list(master.leds.shown) == [STRIP] and strip.rgb == (0, 0, 0) and ring.rgb is None
    strip.setValue(255)
    ring.setHalves("left", (9, 9, 9))
    assert _rgb(master.leds.shown[STRIP]) == ("fill", 255, 255, 255) and strip.rgb == (255, 255, 255)
    assert _rgb(master.leds.shown[LAMP]) == ("halves", 9, 9, 9) and ring.rgb is None
    assert master.LEDMatrixsManager.lampName() == "Ring"
    assert strip.isStrip and not ring.isStrip


@pytest.mark.parametrize("switch", [
    lambda m: m.setValue(80), lambda m: m.setHalves("top", (1, 2, 3)), lambda m: m.setRing(2, 50),
    lambda m: m.setCircle(3, (5, 5, 5)), lambda m: m.setLEDs([1, 5], (7, 7, 7)),
    lambda m: (m.setAll(1, (9, 0, 0)), m.setLEDIntensity((0, 9, 0))), lambda m: m.setAll((0, 0, 0))])
def test_what_a_matrix_shows_can_be_put_back(master, switch):
    ring = master.LEDMatrixsManager["Ring"]
    switch(ring)
    shown, state = master.leds.shown[LAMP], ring.getState()
    ring.setValue(255)
    assert master.leds.shown[LAMP] != shown
    ring.setState(state)
    assert master.leds.shown[LAMP] == shown


def test_single_leds_are_put_back_on_top_of_the_others(master):
    ring, sent = master.LEDMatrixsManager["Ring"], []
    ring.setAll(0, (60, 60, 60))
    ring.setLEDSingle(3, 1)
    ring.setLEDSingle(4, 1)
    state = ring.getState()
    assert ring.rgb is None
    ring.setValue(255)
    ring.mLEDmatrix.send_LEDMatrix_full = lambda intensity, **_: sent.append(("all", *intensity))
    ring.mLEDmatrix.send_LEDMatrix_single = lambda indexled, intensity, **_: sent.append((indexled, *intensity))
    ring.setState(state)
    assert sent == [("all", 0, 0, 0), (3, 60, 60, 60), (4, 60, 60, 60)]


def test_a_board_that_does_not_answer_is_an_error():
    esp32 = VirtualUC2Client({"ledNodes": [LAMP]})
    strip = _matrices(esp32, Strip=_info(Nx=41, Ny=1, ledNodeId=STRIP))["Strip"]   # starts all the same
    assert strip.rgb is None
    with pytest.raises(LEDMatrixError, match="CAN node 31"):
        strip.setValue(255)
    assert strip.rgb is None and esp32.leds.shown == {}


# -- endpoints -----------------------------------------------------------------------------------
@pytest.fixture
def controller(master):
    return LEDMatrixController(None, None, master, widget=None, factory=None, moduleCommChannel=None)


def test_endpoints_mean_the_lamp_unless_a_matrix_is_named(controller, master):
    controller.setAllLED(state=1, intensity=100)
    assert _rgb(master.leds.shown[LAMP]) == ("fill", 100, 100, 100)
    assert _rgb(master.leds.shown[STRIP]) == ("fill", 0, 0, 0)
    controller.setAllLED(intensity_r=1, intensity_g=2, intensity_b=3, ledMatrixName="Strip")
    assert _rgb(master.leds.shown[STRIP]) == ("fill", 1, 2, 3)
    assert _rgb(master.leds.shown[LAMP]) == ("fill", 100, 100, 100)
    assert controller.getLEDMatrices() == [
        {"name": "Strip", "nLedsX": 41, "nLedsY": 1, "isStrip": True, "rgb": (1, 2, 3)},
        {"name": "Ring", "nLedsX": 8, "nLedsY": 8, "isStrip": False, "rgb": (100, 100, 100)}]


def test_endpoints_report_an_unknown_matrix_and_a_dead_board(controller, master):
    with pytest.raises(HTTPException) as e:
        controller.setAllLEDOn(ledMatrixName="nothing")
    assert e.value.status_code == 404
    master.leds.nodes.remove(STRIP)
    with pytest.raises(HTTPException) as e:
        controller.setAllLEDOn(ledMatrixName="Strip")
    assert e.value.status_code == 503 and "CAN node 31" in e.value.detail


# -- one light alone -----------------------------------------------------------------------------
def _lit(master):
    names = lights.light_names(master)
    return {n for n in names if lights._is_on(master, n)}


def test_only_one_light_is_on_and_all_come_back(master, logger):
    ring, strip = master.LEDMatrixsManager["Ring"], master.LEDMatrixsManager["Strip"]
    ring.setRing(2, 50)
    assert lights.light_names(master) == ["LED", "Laser488", "Strip", "Ring"]      # no pump
    with lights.only_light(master, "Strip", 200, logger):
        assert _lit(master) == {"Strip"} and strip.rgb == (200, 200, 200)
    lamp = master.lasersManager["LED"]
    assert lamp.enabled and lamp.power == 400 and strip.rgb == (0, 0, 0)
    assert _rgb(master.leds.shown[LAMP]) == ("rings", 50, 50, 50)
    with lights.only_light(master, "LED", 900, logger):
        assert _lit(master) == {"LED"} and lamp.power == 900
    assert lamp.enabled and lamp.power == 400 and ring.rgb is None
    assert master.lasersManager["Pump"].enabled and logger.warnings == []


def test_lights_come_back_after_an_error(master, logger):
    with pytest.raises(ZeroDivisionError):
        with lights.only_light(master, "Strip", 200, logger):
            1 / 0
    assert master.lasersManager["LED"].enabled
    assert master.LEDMatrixsManager["Strip"].rgb == (0, 0, 0)


def test_the_light_that_is_missing_is_an_error_another_one_is_not(master, logger):
    master.leds.nodes.remove(STRIP)
    for name in ("Strip", "nothing"):
        with pytest.raises(lights.LightError):
            with lights.only_light(master, name, 200, logger):
                pytest.fail("the picture would be dark")
        assert master.lasersManager["LED"].enabled
    with lights.only_light(master, "LED", 900, logger):     # the strip's state is not known now
        assert master.lasersManager["LED"].power == 900
    assert any("Strip" in w for w in logger.warnings)


# -- all off -------------------------------------------------------------------------------------
def test_a_scan_and_a_shutdown_switch_every_matrix_off(master, logger):
    ring, strip = master.LEDMatrixsManager["Ring"], master.LEDMatrixsManager["Strip"]
    experiment = types.SimpleNamespace(
        _master=master, _ledMatrix=ring, _logger=logger,
        set_led_matrix_pattern=lambda **_: ring.setAll((0, 0, 0)))
    for switch_off, owner in ((HardwareMixin._switch_off_all_illumination, experiment),
                              (UC2ConfigController._lightsOff, types.SimpleNamespace(_master=master))):
        ring.setValue(9)
        strip.setValue(9)
        switch_off(owner)
        assert ring.rgb == strip.rgb == (0, 0, 0)
        assert _rgb(master.leds.shown[STRIP]) == _rgb(master.leds.shown[LAMP]) == ("fill", 0, 0, 0)
    assert logger.warnings == []
