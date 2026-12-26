"""Lens protection on the motor boards (positioners/BoardLimits.py), against a fake board with
the soft limits of uc2-esp32 motor/SoftLimit.h (no hardware)."""
import random
import time

import pytest

from imswitch.imcontrol._test.unit import test_stage_travel_limits as travel
from imswitch.imcontrol._test.unit.test_esp32_stage_axes import FakeParent
from imswitch.imcontrol._test.unit.test_objective_guard_api import F4, F20, make
from imswitch.imcontrol.controller.controllers import objective_guard_api as api
from imswitch.imcontrol.model.managers.positioners.PositionerManager import StageLimitError

IDS = dict(A=0, X=1, Y=2, Z=3)
STEP = dict(A=1.0, X=-0.5, Y=2.0, Z=0.4)        # µm per step, X turned round
TRAVEL = dict(minX=-60000, maxX=60000, limitXenabled=True, minY=-40000, maxY=40000, limitYenabled=True)
WINDOW = {"enabled": True, "openings": [[-50000, -30000, 50000, 30000]], "rimDepthUm": 2800.0}


class Board(FakeParent):
    """Motor boards that jump to where they are sent, and refuse what leaves their range."""

    def __init__(self):
        super().__init__()
        self.positions = {i: 0 for i in IDS.values()}
        self.limits, self.refused, self.log = {}, [], []
        self.knows = set(IDS.values())
        self.silent = False
        self.onRanges = lambda: None

    def um(self, axis):
        return self.positions[IDS[axis]] * STEP[axis]

    def put(self, **um):
        self.positions.update({IDS[ax]: round(v / STEP[ax]) for ax, v in um.items()})

    def range(self, axis):
        held = self.limits.get(IDS[axis])
        return None if held is None else tuple(sorted(v * STEP[axis] for v in held))

    def restart(self, axis):
        self.limits.pop(IDS[axis], None)
        self.positions[IDS[axis]] = 0

    def post_json(self, path, payload, **kwargs):
        if self.silent:
            return "communication interrupted"
        soft = payload.get("softlimits")
        if path == "/motor_act" and soft:
            for s in soft["steppers"]:
                i = s["stepperid"]
                if i not in self.knows:
                    continue
                self.log.append((i, (s["min"], s["max"]) if s["isen"] else None))
                self.limits.pop(i, None)
                if s["isen"]:
                    self.limits[i] = (s["min"], s["max"])
                self.onRanges()
        if soft:
            self.sent.append(payload)
            if not self.knows:          # firmware before the soft limits
                return [{"motor": {"steppers": []}}]
            return [{"softlimits": {"steppers": [
                {"stepperid": s["stepperid"], "min": (self.limits.get(s["stepperid"]) or (0, 0))[0],
                 "max": (self.limits.get(s["stepperid"]) or (0, 0))[1], "isen": int(s["stepperid"] in self.limits)}
                if s["stepperid"] in self.knows else {"stepperid": s["stepperid"], "supported": 0}
                for s in soft["steppers"]]}}]
        for s in payload.get("motor", {}).get("steppers", []) if path == "/motor_act" else []:
            i = s["stepperid"]
            if "position" not in s:
                continue
            target = s["position"] + (0 if s.get("isabs") else self.positions[i])
            lo, hi = self.limits.get(i, (-2 ** 31, 2 ** 31))
            if (target > hi and target > self.positions[i]) or (target < lo and target < self.positions[i]):
                self.refused.append(s)
            else:
                self.positions[i] = target
        return super().post_json(path, payload, **kwargs)


@pytest.fixture
def frame(monkeypatch):
    """make() on such a board; the limits are brought up to date by hand (no thread)."""
    monkeypatch.setattr(travel, "FakeParent", Board)
    monkeypatch.setattr("imswitch.imcontrol.model.managers.positioners.BoardLimits.REST_S", 0.0)
    monkeypatch.setattr("imswitch.imcontrol.model.managers.positioners.BoardLimits.CHECK_S", 0.0)

    def create(limits=True, holder=None, knows=None, left=None, **kwargs):
        props = {**{f"stepsize{ax}": v for ax, v in STEP.items()}, **TRAVEL}
        c, stage, board = make(**{**props, **kwargs})
        link = stage.boardLimits
        link._closed = True
        link._wake.set()
        link._thread.join()
        link._closed, link.update = False, lambda: None
        link._askAt, link._sent, link._lacking = None, {}, set()
        board.limits.clear()
        board.log.clear()
        if knows is not None:
            board.knows = {IDS[ax] for ax in knows}
        board.limits.update(left or {})
        board.put(**{ax: stage._position[ax] for ax in "AXYZ"})
        for ax in "AXYZ":               # uc2rest does not send a move to where it believes to be
            stage._motor.currentPosition[IDS[ax]] = board.um(ax)
        stage._readDevicePositions = lambda: [board.um(ax) for ax in "AXYZ"]
        if holder:
            c.setObjectiveGuardSettings(api.ObjectiveGuardSettings(holder=dict(enabled=True)))
            c._guard.configure({**c._guard.toConfig(), "holder": {**c._guard.config["holder"], **holder}})
            c._guardChanged()
        c.setObjectiveGuardSettings(api.ObjectiveGuardSettings(firmwareLimits=limits))
        settle(link)
        return c, stage, board, link
    return create


def settle(link):
    for _ in range(3):
        link.refresh()


def jogTo(board, stage, link, **um):
    """The gamepad: each axis goes as far as its board lets it."""
    for ax, v in um.items():
        lo, hi = board.range(ax) or (-1e9, 1e9)
        here = board.um(ax)
        v = max(v, min(lo, here)) if v < here else min(v, max(hi, here))
        board.put(**{ax: v})
        stage._motor.currentPosition[IDS[ax]] = board.um(ax)
        settle(link)


def safe(stage, x, y, z, a, slack=6.0):
    """Whether the guard lets the lenses stand there."""
    guard = stage._activeGuard()
    slot = next((i for i, at in enumerate(stage.turretPositions) if abs(at - a) <= 1010), None)
    bound = (guard.clearZ((x, y, x, y)) if slot is None else
             guard.limit((x, y, x, y), slot, stage.parkedDistance))
    return bound is None or guard.sign * (z - bound.z) <= slack


def checkBox(board, stage, n=300):
    """No combination of the ranges on the boards is dangerous."""
    rng = random.Random(1)
    ends = {ax: board.range(ax) or (-70000, 70000) for ax in "AXYZ"}
    for ax in "XY":                 # the ranges are a step or two wider, for rounding
        ends[ax] = (min(ends[ax][0] + 5, ends[ax][1]), max(ends[ax][1] - 5, ends[ax][0]))
    for i in range(n):
        point = {ax: rng.choice(ends[ax]) if i % 2 else rng.uniform(*ends[ax]) for ax in "AXY"}
        assert safe(stage, point["X"], point["Y"], ends["Z"][1], point["A"]), (point, ends)


# --------------------------------------------------------------------------------- the box

def test_z_ends_at_the_limit_and_the_turret_stays(frame):
    c, stage, board, link = frame()
    assert board.range("Z")[1] == pytest.approx(F20 + 500, abs=1)
    assert board.range("A") == pytest.approx((-1000, 1000), abs=2)
    assert board.range("X") == pytest.approx((-60000, 60000), abs=2)
    checkBox(board, stage)
    assert c.getObjectiveGuard()["firmware"] == {"wanted": True, "supported": True, "active": True, "lacking": []}


def test_off_by_default_and_gone_when_switched_off(frame):
    c, stage, board, link = frame(limits=False)
    assert board.limits == {} and board.log == []
    c.setObjectiveGuardSettings(api.ObjectiveGuardSettings(firmwareLimits=True))
    settle(link)
    assert "Z" in link._sent
    c.setObjectiveGuardEnabled(False)
    settle(link)
    assert board.limits == {}
    c.setObjectiveGuardEnabled(True)
    settle(link)
    assert board.limits
    stage.finalize()
    assert board.limits == {}


def test_under_a_holder_the_gamepad_goes_out_only_with_the_lens_back(frame):
    c, stage, board, link = frame(holder=WINDOW)
    checkBox(board, stage)
    reach = board.range("X")[1]
    assert 30000 < reach < 50000
    jogTo(board, stage, link, X=60000)
    assert board.um("X") == pytest.approx(reach, abs=2)         # held at the window's edge
    checkBox(board, stage)
    jogTo(board, stage, link, Z=0)
    checkBox(board, stage)
    jogTo(board, stage, link, X=59000)
    assert board.um("X") == pytest.approx(59000, abs=2)
    jogTo(board, stage, link, Z=9000)                           # and not up again out there
    assert safe(stage, board.um("X"), 0, board.um("Z"), board.um("A"))
    checkBox(board, stage)
    jogTo(board, stage, link, X=0)
    jogTo(board, stage, link, Z=9000)
    assert board.um("Z") == pytest.approx(F20 + 500, abs=2)
    checkBox(board, stage)


def test_the_gamepad_at_random_never_gets_too_close(frame):
    c, stage, board, link = frame(holder=WINDOW)
    rng = random.Random(3)
    out = 0
    board.onRanges = lambda: checkNow(board, stage)
    for _ in range(150):
        ax = rng.choice("XYZ")
        end = rng.choice((0, 0, 3000, 9000)) if ax == "Z" else (
            {"X": 60000, "Y": 40000}[ax] * rng.choice((-1, -0.5, 0, 0.5, 1)))
        jogTo(board, stage, link, **{ax: end})
        checkNow(board, stage)
        checkBox(board, stage, n=40)
        out += abs(board.um("X")) > 50000 or abs(board.um("Y")) > 30000
    assert out > 10


def checkNow(board, stage):
    assert safe(stage, board.um("X"), board.um("Y"), board.um("Z"), board.um("A"))


def test_a_tilted_sample(frame):
    c, stage, board, link = frame(slot=1)
    for x, y, z in ((0, 0, F20), (30000, 0, F20 + 300), (0, 20000, F20 - 100)):
        stage._position.update(X=x, Y=y, Z=z)
        board.put(X=x, Y=y, Z=z)
        c.addObjectiveGuardPoint(api.SurfacePointRequest(glassUm=0))
    assert c.getObjectiveGuard()["surface"]["kind"] == "plane"
    for x in (-50000, 0, 30000):
        stage._position.update(X=x, Y=0, Z=5000)
        board.put(X=x, Y=0, Z=5000)
        settle(link)
        checkBox(board, stage)
        lo, hi = board.range("X")
        assert lo - 5 <= x <= hi + 5 and hi - lo > 5000


# ------------------------------------------------------------------ ImSwitch's own moves

def test_the_board_never_refuses_a_move_imswitch_has_checked(frame):
    c, stage, board, link = frame(holder=WINDOW)
    rng = random.Random(5)
    done = refused = 0
    for i in range(250):
        kind = rng.choice(("z", "xy", "xyz", "a", "jog"))
        try:
            if kind == "z":
                stage.move(rng.choice((0, 2000, F4, F20, F20 + 499, 9000)), "Z", is_absolute=True)
            elif kind == "xy":
                stage.move((rng.uniform(-60000, 60000), rng.uniform(-40000, 40000)), "XY", is_absolute=True)
            elif kind == "xyz":
                stage.move((rng.uniform(-60000, 60000), rng.uniform(-40000, 40000), rng.uniform(0, 8000)), "XYZ",
                           is_absolute=True)
            elif kind == "a":
                c.moveToObjectiveThread(rng.choice((0, 1)), skipZ=rng.random() < 0.5)
            else:
                ax = rng.choice("XYZ")
                stage.moveForever({ax: rng.choice((-1, 1)) * 5000})
                stage.moveForever({ax: 0})
            done += 1
        except StageLimitError:
            refused += 1
        if rng.random() < 0.4:
            settle(link)
            checkBox(board, stage, n=30)
        checkNow(board, stage)
    assert board.refused == []
    assert done > 60 and refused > 20


def test_what_narrows_goes_before_what_widens(frame):
    c, stage, board, link = frame(holder=WINDOW)
    stage.move(0, "Z", is_absolute=True)
    stage.move(58000, "X", is_absolute=True)
    settle(link)
    assert board.range("X")[1] > 59000 and board.range("Z")[1] < F20 - 500
    # on the way back in the X range has to shrink before Z opens
    seen = []
    board.onRanges = lambda: seen.append((board.range("X"), board.range("Z")))
    stage.move(0, "X", is_absolute=True)
    settle(link)
    assert board.range("Z")[1] == pytest.approx(F20 + 500, abs=1) and seen
    for (x0, x1), (z0, z1) in seen:
        assert x1 < 50000 or z1 < F20 - 500


# ------------------------------------------------------------------------- boards that differ

def test_firmware_without_soft_limits(frame):
    c, stage, board, link = frame(knows="")
    state = c.getObjectiveGuard()["firmware"]
    assert state["wanted"] and state["supported"] is False and not state["active"]
    n = len(board.sent)
    settle(link)
    assert not any("softlimits" in p for p in board.sent[n:])   # not asked all the time
    stage.move(F20 + 400, "Z", is_absolute=True)
    assert board.um("Z") == pytest.approx(F20 + 400, abs=1)


def test_an_axis_whose_board_does_not_know_them(frame):
    c, stage, board, link = frame(knows="AXZ")
    assert c.getObjectiveGuard()["firmware"]["lacking"] == ["Y"]
    assert board.range("Z")[1] == pytest.approx(F20 + 500, abs=1)
    board.knows = set(IDS.values())                             # flashed since
    link._askAt = 0.0
    settle(link)
    assert board.range("Y") and c.getObjectiveGuard()["firmware"]["lacking"] == []


def test_a_board_that_restarted_gets_its_range_again(frame):
    c, stage, board, link = frame()
    board.limits.pop(IDS["Z"])
    for _ in range(5):
        settle(link)
    assert board.range("Z")[1] == pytest.approx(F20 + 500, abs=1)


def test_ranges_of_an_imswitch_that_crashed(frame):
    c, stage, board, link = frame(limits=False, left={IDS["Z"]: (0, 100), IDS["X"]: (-5, 5)})
    assert board.limits == {}


def test_no_answer(frame):
    c, stage, board, link = frame()
    board.silent = True
    c._guard.lenses[1].margin, c._guard.lenses[1].mode = 200, "custom"
    settle(link)
    board.silent = False
    settle(link)
    assert board.range("Z")[1] == pytest.approx(F20 + 200, abs=1)


def test_a_new_zero_needs_the_range_again(frame):
    c, stage, board, link = frame()
    board.limits.pop(IDS["X"])          # as the firmware does with setpos
    stage.setPositionOnDevice(0, "X")
    assert "X" not in link._sent
    settle(link)
    assert board.range("X") == pytest.approx((-60000, 60000), abs=2)


def test_z_that_was_not_homed_only_goes_back(frame):
    c, stage, board, link = frame()
    stage._motor.homed = {i: True for i in IDS.values()}
    stage._motor.homed[IDS["Z"]] = False
    stage.isAxisHomed = lambda ax: stage._motor.homed[IDS[ax]]
    settle(link)
    here = board.um("Z")
    assert board.range("Z")[1] == pytest.approx(here, abs=1)
    lo, hi = board.range("X")
    assert hi - lo < 5
    stage._motor.homed[IDS["Z"]] = True
    settle(link)
    assert board.range("Z")[1] == pytest.approx(F20 + 500, abs=1)


def test_a_board_that_does_not_answer_is_not_asked_over_and_over(monkeypatch):
    class Silent(Board):
        asked = 0

        def post_json(self, path, payload, **kwargs):
            if payload.get("softlimits"):
                self.asked += 1
                return "communication interrupted"
            return super().post_json(path, payload, **kwargs)

    monkeypatch.setattr(travel, "FakeParent", Silent)
    c, stage, board = make()
    time.sleep(1.0)
    assert 1 <= board.asked <= 2
    before = board.asked
    assert c.getObjectiveGuard()["firmware"]["supported"] is None       # asked again when somebody looks
    time.sleep(0.5)
    assert before < board.asked <= before + 2
    stage.boardLimits.close()
