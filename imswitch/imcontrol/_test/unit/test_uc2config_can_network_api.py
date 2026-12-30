"""UC2ConfigController's CAN network endpoints (uc2config/can_network_api.py).

The controller is built without __init__ around fake ImSwitch parts (manager,
controller registry, lasers, positioners, signals). The package itself is
covered by test_canbus.py; this pins the ImSwitch side: routes delegate and
keep their shapes, the busy checks, lasers off, homing, the startup prompt.
"""
import logging
import threading
from types import SimpleNamespace

import pytest

from imswitch.imcontrol.controller.controllers.UC2ConfigController import UC2ConfigController
from imswitch.imcontrol.controller.controllers.uc2config import can_network_api
from imswitch.imcontrol.model.SetupInfo import UC2ConfigInfo


class Signal:
    def __init__(self):
        self.emitted = []

    def emit(self, payload):
        self.emitted.append(payload)


class Lasers:
    def __init__(self):
        self.enabled = {"488": True, "635": True}

    def getAllDeviceNames(self):
        return list(self.enabled)

    def __getitem__(self, name):
        return SimpleNamespace(setEnabled=lambda on: self.enabled.__setitem__(name, on))


def make_controller(controllers=None, positioners=None, scan=None, problem=None, **uc2Config):
    c = object.__new__(UC2ConfigController)
    c._logger = c._UC2ConfigController__logger = logging.getLogger("test")
    can = SimpleNamespace(scan=lambda timeout=5, probe_range=False: scan or {})
    manager = SimpleNamespace(ESP32=SimpleNamespace(can=can), isConnected=lambda: True,
                              serialport="/dev/ttyUSB0", problem=lambda: problem)
    registry = controllers or {}
    positioner_map = positioners or {}
    c.lasers = Lasers()
    c._master = SimpleNamespace(
        UC2ConfigManager=manager, getController=registry.get, lasersManager=c.lasers,
        positionersManager=type("PM", (), {
            "getAllDeviceNames": lambda self: list(positioner_map),
            "__getitem__": lambda self, k: positioner_map[k]})())
    c._setupInfo = SimpleNamespace(uc2Config=UC2ConfigInfo(firmwareServerUrl="http://fw/firmware", **uc2Config))
    c.sigOTAStatusUpdate, c.sigUSBFlashStatusUpdate = Signal(), Signal()
    c.sigFirmwareUpdatesAvailable = Signal()
    c.getFirmwareInfo = lambda: {"connected": True, "pindef": "UC2_canopen_master",
                                 "isMaster": True}
    c._init_can_network()
    return c


def test_routes_delegate_and_keep_their_shapes():
    c = make_controller(scan={"master": {"canId": 1}, "scan": [
        {"canId": 12, "deviceTypeStr": "motor", "statusStr": "idle"}]})
    assert c.getOTAFirmwareServer() == {"source": "local", "firmware_server_url": "http://fw/firmware",
                                        "github_repo": "youseetoo/uc2-esp32",
                                        "github_release": None}
    assert c.get_canbus_devices() == [12]
    assert c.getOTADeviceMapping()["mapping"]["motors"]["Y"] == 12
    assert c.getUSBFlashStatus()["status"] == "idle"
    assert c.getFirmwareUpdateStatus()["state"] == "idle"
    assert c.startMultipleCANStreamingOTA("12")["status"] == "error"


def test_ota_status_accepts_the_can_id_as_query_string():
    c = make_controller()
    c._can_network.ota.status[12] = {"canId": 12, "status": "success"}
    assert c.getOTAStatus(can_id="12")["ota_status"]["status"] == "success"
    assert c.clearOTAStatus(can_id="12")["status"] == "success"
    assert c.getOTAStatus()["device_count"] == 0


def test_usb_flash_is_refused_during_a_can_upload():
    c = make_controller()
    c._can_network.guard.can.acquire()
    assert c.flashMasterFirmwareUSB()["status"] == "busy"
    c._can_network.guard.can.release()
    c._can_network.guard.usb.acquire()
    assert c.startCANStreamingOTA(12)["status"] == "busy"


def test_busy_hardware_refuses_the_update():
    experiment = SimpleNamespace(getExperimentStatus=lambda: {"status": "running"})
    motor = SimpleNamespace(state=lambda: {0: SimpleNamespace(moving=False),
                                           1: SimpleNamespace(moving=True)})
    c = make_controller(controllers={"Experiment": experiment},
                        positioners={"ESP32Stage": SimpleNamespace(_motor=motor)})
    result = c.startFirmwareUpdate()
    assert result["status"] == "refused"
    assert {"An experiment is running.", "A stage is moving or homing."} <= set(result["reasons"])


def test_a_broken_busy_check_does_not_block():
    def broken():
        raise RuntimeError("no workflow manager")
    c = make_controller(controllers={"Recording": SimpleNamespace(isRecording=broken)})
    assert c._hardware_busy_reasons() == []


def test_lasers_off_and_homing_rearmed():
    toggled = []
    positioner = SimpleNamespace(_hasHomedSinceStartup=True, _homingRecommendationDismissed=True)
    laser_controller = SimpleNamespace(setLaserActive=lambda n, on: toggled.append((n, on)))
    c = make_controller(controllers={"Laser": laser_controller, "Positioner": positioner})
    c._lasers_off()
    c._rearm_homing()
    assert toggled == [("488", False), ("635", False)]
    assert not positioner._hasHomedSinceStartup and not positioner._homingRecommendationDismissed
    c._master.getController = {}.get  # no LaserController: straight to the manager
    c._lasers_off()
    assert c.lasers.enabled == {"488": False, "635": False}


def test_startup_check_offers_the_update():
    c = make_controller()
    c.checkFirmwareUpdates = lambda: {"updates_available": 2, "server_version": "v1", "devices": []}
    c._startup_firmware_check()
    assert c.sigFirmwareUpdatesAvailable.emitted[0]["updates_available"] == 2
    assert c.getFirmwareUpdatePrompt()["updates_available"] == 2


def test_startup_check_stays_quiet_while_busy():
    c = make_controller()
    c._can_network.guard.can.acquire()
    c.checkFirmwareUpdates = lambda: {"updates_available": 2}
    c._startup_firmware_check()
    assert c.sigFirmwareUpdatesAvailable.emitted == []
    assert c.getFirmwareUpdatePrompt() == {"updates_available": 0}


def test_prompt_says_why_there_is_no_stage():
    c = make_controller()
    problem = {"message": "The firmware of this board does not fit.", "solution": "update"}
    c._master.UC2ConfigManager.problem = lambda: problem
    assert c.getFirmwareUpdatePrompt() == {"updates_available": 0, "problem": {**problem, "automatic": None}}


@pytest.fixture
def misfit(monkeypatch):
    """(c, updater, restarts): a controller whose board does not fit, just started."""
    timers, restarts = [], []
    monkeypatch.setattr(threading.Timer, "start", lambda self: timers.append(self))
    monkeypatch.setattr(can_network_api.ostools, "restartSoftware", lambda forceConfigFile: restarts.append(1))
    monkeypatch.setattr(can_network_api, "RESTART_NOTICE_S", 0)
    c = make_controller(problem={"message": "It does not fit.", "solution": "update"}, autoUpdateFirmware=True)
    assert [timer.function for timer in timers] == [c._update_misfits]
    assert c.getFirmwareUpdatePrompt()["problem"]["automatic"] == {"state": "waiting"}
    updater = c._can_network.updater
    updater.thread = SimpleNamespace(join=lambda: None)
    return c, updater, restarts


def test_boards_that_do_not_fit_are_updated_after_the_start(misfit):
    c, updater, restarts = misfit
    updater.state = {"state": "success", "message": "", "steps": []}
    updater.start = lambda only_misfits: c._master.UC2ConfigManager.__dict__.update(
        problem=lambda: {"message": "It fits now.", "solution": "restart"}) or {"status": "started"}
    c._update_misfits()
    assert restarts == [1]
    assert [p["problem"]["automatic"]["state"] for p in c.sigFirmwareUpdatesAvailable.emitted] == ["running", "restarting"]

    c._hardware_busy_reasons = lambda: ["An experiment is running."]     # somebody has started one meanwhile
    updater.hooks.blockers = c._hardware_busy_reasons
    c._update_misfits()
    assert restarts == [1] and c.getFirmwareUpdatePrompt()["problem"]["automatic"]["state"] == "done"


def test_an_update_that_does_not_work_is_told_and_does_not_restart(misfit):
    c, updater, restarts = misfit
    updater.start = lambda only_misfits: {"status": "refused", "reasons": ["The firmware server is not reachable."]}
    c._update_misfits()
    assert c.getFirmwareUpdatePrompt()["problem"]["automatic"] == {
        "state": "failed", "message": "The firmware server is not reachable."}
    updater.start = lambda only_misfits: {"status": "started"}
    updater.state = {"state": "failed", "message": "Stopped.", "steps": [{"status": "failed", "message": "No answer."}]}
    c._update_misfits()
    assert c.getFirmwareUpdatePrompt()["problem"]["automatic"]["message"] == "Stopped. No answer."
    assert restarts == []


def test_nothing_is_flashed_before_the_user_says_so(monkeypatch):
    monkeypatch.setattr(threading.Timer, "start", lambda self: pytest.fail("it would flash"))
    c = make_controller(problem={"message": "It does not fit.", "solution": "update"})
    assert c.getFirmwareUpdatePrompt()["problem"]["automatic"] is None

    started = []
    monkeypatch.setattr(threading.Thread, "start", lambda self: started.append(self._target))
    assert c.updateFirmwareToFit()["problem"]["automatic"]["state"] == "waiting"
    c.updateFirmwareToFit()                     # a second click, or a second browser
    assert started == [c._update_misfits]
    c._tell_automatic("failed", "No server.")   # it can be tried again
    c.updateFirmwareToFit()
    assert len(started) == 2

    fits = make_controller()
    assert "problem" not in fits.updateFirmwareToFit() and len(started) == 2


def test_link_for_flashing():
    c = make_controller()
    calls, manager, link = [], c._master.UC2ConfigManager, c._can_network.usb.link
    manager.closeSerial, manager.initSerial = lambda: calls.append("close"), lambda: calls.append("connect")
    assert link.current_port() == "/dev/ttyUSB0"
    link.release()
    link.restore()

    def nothing_to_close():
        raise AttributeError("No UC2 board is connected")
    manager.closeSerial = nothing_to_close
    link.release()
    assert calls == ["close", "connect"]


def test_startup_timer_only_when_enabled(monkeypatch):
    started = []
    monkeypatch.setattr(threading.Timer, "start", lambda self: started.append(self))
    make_controller()
    assert started == []
    c = object.__new__(UC2ConfigController)
    c._setupInfo = SimpleNamespace(uc2Config=UC2ConfigInfo(checkFirmwareOnConnect=True))
    assert c._check_firmware_on_connect()


def test_check_on_connect_setting_is_saved_from_a_null_uc2config(monkeypatch):
    import imswitch.imcontrol.model.configfiletools as configfiletools
    saved = []
    monkeypatch.setattr(configfiletools, "loadOptions", lambda: ("options", False))
    monkeypatch.setattr(configfiletools, "saveSetupInfo",
                        lambda options, setup: saved.append(setup.uc2Config.checkFirmwareOnConnect))
    c = make_controller()
    c._setupInfo.uc2Config = None  # setup JSONs ship "uc2Config": null
    assert c.setFirmwareCheckOnConnect(True) == {"enabled": True}
    assert saved == [True] and isinstance(c._setupInfo.uc2Config, UC2ConfigInfo)
    assert c.getFirmwareCheckOnConnect() == {"enabled": True}


def test_check_on_connect_save_failure_is_reported(monkeypatch):
    import imswitch.imcontrol.model.configfiletools as configfiletools

    def fail(*args):
        raise OSError("read-only file system")
    monkeypatch.setattr(configfiletools, "loadOptions", fail)
    result = make_controller().setFirmwareCheckOnConnect(True)
    assert result["status"] == "error" and "read-only" in result["message"]


def test_recommended_firmware_for_the_connected_board_and_another_port(monkeypatch):
    c = make_controller()
    c.getFirmwareInfo = lambda: {"pindef": "UC2_canopen_master", "canId": 1}
    usb, server = c._can_network.usb, c._can_network.server
    monkeypatch.setattr(usb, "detect_chip", lambda port: "esp32")
    seen = []
    monkeypatch.setattr(server, "recommend", lambda identity: seen.append(identity) or {
        "status": "success", "recommended": {"filename": "x.bin"}})
    monkeypatch.setattr(usb, "identify", lambda port, **kw: pytest.fail("own port re-opened"))

    own = c.getRecommendedFirmware()            # ImSwitch's board: read over the open link
    assert own["source"] == "imswitch" and own["port"] == "/dev/ttyUSB0"
    assert own["recommended"]["filename"] == "x.bin"
    assert seen[-1]["canId"] == 1
    assert c.getRecommendedFirmware(port="/dev/ttyUSB0")["source"] == "imswitch"

    monkeypatch.setattr(usb, "identify", lambda port, **kw: {
        "status": "success", "port": port, "chip": "esp32s3",
        "identity": {"pindef": "UC2_canopen_slave_motor", "canId": 12}})
    other = c.getRecommendedFirmware(port="/dev/ttyACM0")
    assert other["source"] == "port" and other["chip"] == "esp32s3"
    assert seen[-1]["canId"] == 12

    monkeypatch.setattr(usb, "identify", lambda port, **kw: {"status": "busy", "message": "m"})
    assert c.getRecommendedFirmware(port="/dev/ttyACM0")["status"] == "busy"
    c.getFirmwareInfo = lambda: {}
    assert c.getRecommendedFirmware()["status"] == "error"
