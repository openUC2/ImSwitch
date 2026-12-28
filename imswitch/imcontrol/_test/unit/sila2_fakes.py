"""A small fake ImSwitch master for in-process SiLA server tests (no ImSwitch boot)."""
import asyncio
import socket
import threading
import time
from types import SimpleNamespace

import numpy as np

from imswitch.imcontrol.model.managers.positioners.PositionerManager import StageLimitError

INF = float("inf")


class FakeStage:
    name = "Stage"
    combinedAxes = ["XY"]
    zTowardSign = 1
    zTowardSampleKnown = False
    limit = None                # Z that may not be passed towards the sample
    back = None                 # Z where the lenses are clear of it

    def __init__(self, move_time=0.0):
        self._pos = {"X": 0.0, "Y": 0.0, "Z": 0.0, "A": 0.0}     # user frame
        self.stageOffsetPositions = {"X": 100.0, "Y": 0.0, "Z": 0.0, "A": 0.0}
        self.minPos = {"X": 0.0, "Y": 0.0, "Z": -3000.0, "A": -INF}
        self.maxPos = {"X": 50000.0, "Y": 40000.0, "Z": 2500.0, "A": INF}
        self.limitEnabled = {"X": True, "Y": True, "Z": True, "A": False}
        self.sampleLoadingPositions = {"X": 1000.0, "Y": 2000.0, "Z": -100.0}
        self.move_time = move_time
        self.moves = []
        self._stop = threading.Event()

    def getPosition(self):
        return dict(self._pos)

    def zLimit(self, targets=None):
        return None if self.limit is None else SimpleNamespace(z=self.limit)

    def retractZ(self):
        return None if self.back is None else SimpleNamespace(z=self.back)

    def setTravelLimits(self, axis, minPos=None, maxPos=None, enabled=None):
        if minPos is not None:
            self.minPos[axis] = float(minPos)
        if maxPos is not None:
            self.maxPos[axis] = float(maxPos)
        if enabled is not None:
            self.limitEnabled[axis] = bool(enabled)

    def move(self, value=0, axis="X", is_absolute=False, is_blocking=True, speed=None, **_):
        axes = list(axis)
        values = list(value) if len(axes) > 1 else [value]
        for ax, v in zip(axes, values):
            target = (v if is_absolute else self._pos[ax] + v) + self.stageOffsetPositions[ax]
            if self.limitEnabled.get(ax) and not self.minPos[ax] <= target <= self.maxPos[ax]:
                raise StageLimitError(f"{ax} target {target} outside")
        self._stop.clear()
        end = time.monotonic() + self.move_time
        while time.monotonic() < end and not self._stop.is_set():
            time.sleep(0.01)
        if self._stop.is_set():
            return
        for ax, v in zip(axes, values):
            self._pos[ax] = v if is_absolute else self._pos[ax] + v
        self.moves.append((axis, tuple(values)))

    def forceStop(self, axis="all"):
        self._stop.set()

    homingLock = ""

    def checkHoming(self):
        if self.homingLock:
            raise StageLimitError(self.homingLock, reason="homingLocked")

    def doHome(self, axis, isBlocking=True, **_):
        self._pos[axis] = 0.0 - self.stageOffsetPositions[axis]


class FakeLaser:
    def __init__(self, name):
        self.name = name
        self.valueRangeMin, self.valueRangeMax = 0, 1023
        self.valueUnits = ""
        self.wavelength = 0
        self.enabled = False
        self.power = 0

    def setValue(self, v, getReturn=False):
        self.power = v

    def setEnabled(self, e, getReturn=False):
        self.enabled = bool(e)


class FakeManager:
    def __init__(self, devices):
        self._d = devices

    def getAllDeviceNames(self, condition=None):
        return [n for n, d in self._d.items() if condition is None or condition(d)]

    def __getitem__(self, name):
        return self._d[name]

    def __contains__(self, name):
        return name in self._d

    def hasDevices(self):
        return bool(self._d)


class FakePositioner:
    def __init__(self):
        self._hasHomedSinceStartup = False

    def getHomingStatus(self):
        return {"hasHomedSinceStartup": self._hasHomedSinceStartup}

    def getFrameHomingState(self):
        return {"active": False}


class FakeObjective:
    def __init__(self, stage):
        self._stage = stage
        self.current = 0
        self.z = [10.0, None]

    def getstatus(self):
        return {"currentObjective": self.current, "isMovingObjective": False,
                "availableObjectivesNames": ["10x", "20x"],
                "availableObjectiveZPositions": list(self.z),
                "availableObjectiveMagnifications": [10, 20],
                "availableObjectiveNAs": [0.25, 0.4],
                "availableObjectivePixelSizes": [0.5, None],
                "lastObjectiveMoveError": None}

    def moveToObjective(self, slot, skipZ=False):
        self.current = slot
        return {"accepted": True}

    def saveCurrentZPosition(self, slot=None):
        self.z[slot] = self._stage.getPosition()["Z"]
        return {"success": True}


class _Param:
    def __init__(self, value, lo, hi):
        self.value, self.valueMin, self.valueMax = value, lo, hi


class FakeDetector:
    forAcquisition = True
    isPlaceholder = False
    isRGB = False
    bitDepth = 12
    supportedBinnings = [1, 2]
    binning = 1
    fullShape = shape = (96, 128)
    pixelSizeUm = [1, 0.5, 0.5]

    def __init__(self, name="Cam"):
        self.name = name
        self.parameters = {"exposure": _Param(10.0, 0.1, 1000.0), "gain": _Param(0.0, 0, 20)}


class FakeSettings:
    def __init__(self, master):
        self._m = master

    def setDetectorExposureTime(self, detectorName=None, exposureTime=None):
        self._m.detectorsManager[detectorName].parameters["exposure"].value = exposureTime

    def setDetectorGain(self, detectorName=None, gain=0):
        self._m.detectorsManager[detectorName].parameters["gain"].value = gain

    def setDetectorBinning(self, detectorName=None, binning=1):
        self._m.detectorsManager[detectorName].binning = binning
        return {"success": True}

    def getDetectorCurrentTriggerType(self, detectorName=None):
        return "Continuous"

    def setDetectorTriggerType(self, detectorName=None, triggerType="Continuous"):
        pass


class FakeRecording:
    def __init__(self, master, delay=0.0):
        self._m, self.delay, self.snaps = master, delay, 0

    def snapNumpy(self):
        time.sleep(self.delay)
        self.snaps += 1
        rng = np.random.default_rng(self.snaps)
        frame = rng.integers(0, 4095, size=(96, 128)).astype(np.uint16)
        return {n: frame for n in self._m.detectorsManager.getAllDeviceNames()}


class FakeMaster:
    def __init__(self, move_time=0.0, snap_delay=0.0):
        self.stage = FakeStage(move_time)
        self.positionersManager = FakeManager({"Stage": self.stage})
        self.lasersManager = FakeManager({"LED": FakeLaser("LED")})
        self.detectorsManager = FakeManager({"Cam": FakeDetector()})
        self.controllers = {"Positioner": FakePositioner(),
                            "Objective": FakeObjective(self.stage),
                            "Settings": FakeSettings(self),
                            "Recording": FakeRecording(self, snap_delay)}

    def getController(self, name):
        return self.controllers.get(name)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class ServerThread:
    """A sila Server with the given features on its own event loop thread."""

    def __init__(self, features):
        from sila import server
        self.port = free_port()
        self.loop = asyncio.new_event_loop()
        self.server = server.Server(server.ServerConfig(
            hostname="127.0.0.1", port=self.port, name="test", type="Test",
            uuid="2c4f1b9a-7e1e-4f0a-9c6e-111111111111"))
        for f in features.values():
            self.server.register_feature(f)
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)

    def __enter__(self):
        from imswitch.imcontrol.model import workcell_lock
        self.thread.start()

        async def start():
            workcell_lock.sila_call.set(True)
            await self.server.start()
        asyncio.run_coroutine_threadsafe(start(), self.loop).result(timeout=20)
        return self

    def __exit__(self, *exc):
        asyncio.run_coroutine_threadsafe(self.server.stop(grace=0.5), self.loop).result(20)
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(timeout=5)
