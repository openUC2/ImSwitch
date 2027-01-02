"""An ESP32StageManager on uc2rest's simulated board, for the tests of all that moves a stage
(no hardware). The step sizes are 1 µm unless a test says otherwise, so steps are µm."""
import time
from types import SimpleNamespace

from uc2rest import PROTOCOL, UC2Client
from uc2rest.simulated import SimulatedBoard

from imswitch.imcontrol.model.managers.positioners.ESP32StageManager import ESP32StageManager

AT_ONCE = 1e9       # steps/s: a move with this speed, the default here, takes no time
NAMES = "AXYZBCDEFG"
_clients = []


class Board(SimulatedBoard):
    """The board, and what a test wants to know of it."""

    def __init__(self, axes=(0, 1, 2, 3), homed=False, **kwargs):
        """homed: the axes were homed, and their end switches are at 0 and a metre from there."""
        super().__init__(axes=axes, **kwargs)
        self.nodes.update({10 + axis: PROTOCOL for axis in axes})
        for axis in self.axes.values():
            if homed:
                axis.homed, axis.switches = True, [0, 1000000]
        self.client = UC2Client(serialport=self)
        _clients.append(self.client)

    def sent(self, key="motor"):
        """The entries of all requests of a kind: "motor" (moves, jogs, stops), "home", "hardlimits", ..."""
        return [request[key]["steppers"] for request in list(self.requests) if key in request]

    def moves(self):
        """All moves, [{axis: where it was sent}]."""
        return [{NAMES[s["stepperid"]]: s["position"] for s in steppers} for steppers in self.sent() if "position" in steppers[0]]

    def jogs(self):
        """All endless jogs, [{axis: speed}]."""
        return [{NAMES[s["stepperid"]]: s["speed"] for s in steppers} for steppers in self.sent() if "isforever" in steppers[0]]

    def stops(self):
        """All Stops, ["axes"]."""
        return ["".join(NAMES[s["stepperid"]] for s in steppers) for steppers in self.sent() if "isStop" in steppers[0]]

    def at(self, axis):
        """Where an axis really is."""
        return self.axes[NAMES.index(axis)].now()

    def put(self, **places):
        """Somebody else on the bus has moved these axes there, put(Z=5000)."""
        for axis, place in places.items():
            self.drive(NAMES.index(axis), place, bridge=True)


def make_stage(axes=("X", "Y", "Z", "A"), name="ESP32Stage", board=None, offsets=None, **props):
    """Returns (stage, board). stage.ui has what the web app was told: .positions, .refused
    (messages of refused moves) and .homing, each the newest last."""
    board = board or Board()
    props = {**{f"{key}{ax}": AT_ONCE for key in ("speed", "homeSpeed") for ax in axes}, **props}
    info = SimpleNamespace(axes=list(axes), managerProperties={"rs232device": "ESP32", **props},
                           stageOffsets={f"stageOffsetPosition{ax}": v for ax, v in (offsets or {}).items()},
                           forPositioning=True, forScanning=False, resetOnClose=True)
    ui = SimpleNamespace(positions=[], refused=[], homing=[])
    comm = SimpleNamespace(sigUpdateMotorPosition=SimpleNamespace(emit=ui.positions.append),
                           sigStageLimit=SimpleNamespace(emit=ui.refused.append),
                           sigHomingState=SimpleNamespace(emit=lambda state: ui.homing.append(state["phase"])))
    stage = ESP32StageManager(info, name, rs232sManager={"ESP32": SimpleNamespace(_esp32=board.client)}, commChannel=comm)
    stage.ui = ui
    return stage, board


def wait_for(what, seconds=3):
    until = time.monotonic() + seconds
    while not what():
        assert time.monotonic() < until, "it did not happen"
        time.sleep(0.01)


def close_all():
    """After every test (conftest.py): the clients have threads of their own."""
    while _clients:
        _clients.pop().close()
