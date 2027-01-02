"""Lens protection against random commands: several threads send moves, jogs, stops, scans and
lens changes to uc2rest's simulated board, where moves take time and some end early (a stall, an
end switch). All the time a judge who knows where the axes really are compares that with what the
stage takes for possible, and measures the distance of the lenses."""
import math
import random
import threading
import time

import pytest
from uc2rest.simulated import _Motion

from imswitch.imcontrol._test.unit.simulated_stage import Board, make_stage
from imswitch.imcontrol._test.unit.test_guarded_stage import F20, TURRET, WINDOW, lenses
from imswitch.imcontrol.model.managers.positioners.PositionerManager import StageLimitError
from imswitch.imcontrol.model.SetupInfo import ObjectiveInfo
from imswitch.imcontrol.model.stage_limits import FocusPoint

SECONDS = 6
TILT = (0.01, -0.004)       # of the slide, µm per µm
SHORT = 0.1                 # far more often than on a FRAME
SPEED = {"X": 300000, "Y": 300000, "Z": 80000, "A": 200000}
TRAVEL = {"X": (-90000, 90000), "Y": (-45000, 45000), "Z": (0, 7900)}
PLACES = {"X": (0, 0, 70000), "Y": (0, 35000), "Z": (1000, 7100)}      # the window and the rim, far and near
AT_THE_SAMPLE = 0.05            # there: how far XY and how fast the jogs go, against the whole travel


class RoughBoard(Board):
    short = SHORT

    def write(self, data):
        time.sleep(random.uniform(0, 0.003))
        return super().write(data)

    def _start(self, axis, goal, speed, word, group):
        super()._start(axis, goal, speed, word, group)
        if random.random() < self.short:        # it gets stuck on its way
            motion = self.axes[axis].motion
            way = min(abs(goal - motion.start), 50000) * random.random()
            self.axes[axis].motion = _Motion(motion.start, round(motion.start + math.copysign(way, goal - motion.start)),
                                             speed, "error", group)


class Judge(threading.Thread):
    def __init__(self, stage, board, turret):
        super().__init__(daemon=True)
        self.stage, self.board, self.turret, self.lenses = stage, board, turret, stage.objectives.slots
        self.astray, self.tooClose, self.looks, self.over = [], [], 0, False

    def places(self):
        with self.board._changed:
            return [self.board.axes[i].now() for i in range(4)]

    def run(self):
        doubts = dict.fromkeys("AXYZ", 0)
        while not self.over:
            time.sleep(0.001)
            self.looks += 1
            before = self.places()
            ranges = [self.stage._guardRange(ax) for ax in "AXYZ"]
            for ax, (lo, hi), *seen in zip("AXYZ", ranges, before, self.places()):
                out = not any(lo - 1 <= place <= hi + 1 for place in seen)
                doubts[ax] = doubts[ax] + 1 if out else 0       # once: it started or ended just between
                if doubts[ax] == 3:
                    self.astray.append((ax, seen, "is not in", round(lo), round(hi), self.latest()))
            self.measure(*before)

    def measure(self, a, x, y, z):
        for lens in self.lenses if self.turret else self.lenses[1:]:
            beside = a - TURRET[lens.slot] if self.turret else 0.0
            for at in (x + beside, x - beside):         # which way the slider goes is not known
                r, wd = lens.noseDiameterMm * 500, lens.workingDistanceMm * 1000
                underRim = abs(at) + r > 74000 or abs(y) + r > 32500
                room = lens.focusZ + TILT[0] * at + TILT[1] * y + wd - z
                room -= WINDOW.depthUm if underRim else 0
                if room < (300 if underRim else wd / 2) - 5 and len(self.tooClose) < 3:
                    self.tooClose.append((lens.name, "rim" if underRim else "sample", round(room), (a, x, y, z), self.latest()))

    def latest(self):
        return [r for r in self.board.requests[-40:] if r["task"] != "/motor_get"][-12:]


@pytest.mark.parametrize("turret, near", [(True, False), (False, False), (False, True)])
def test_no_lens_ever_comes_too_close(turret, near):
    """``near``: all of it close to the sample, with Z around its limit."""
    board = RoughBoard(homed=True)
    stage, _ = make_stage(board=board, zTowardSample="positive", homeDirectionZ=-1)
    stage.objectives, stage.holder, stage.inBeam = ObjectiveInfo(slots=lenses()), WINDOW, None if turret else 1
    for x, y in ((0, 0), (30000, 0), (0, 20000), (-30000, -10000)):
        stage.sample.add(FocusPoint(x, y, F20 + TILT[0] * x + TILT[1] * y, 1))
    judge = Judge(stage, board, turret)
    judge.start()
    until, errors, part = time.monotonic() + SECONDS, [], AT_THE_SAMPLE if near else 1
    pace = {ax: v * part for ax, v in SPEED.items()}
    refused, done = [], []

    def attempt(act, *args):
        try:
            act(*args)
            done.append(act.__name__)
        except StageLimitError as e:
            refused.append(e.reason)
        except Exception as e:
            errors.append(repr(e))

    def anywhere(ax):
        if near and ax == "Z":
            return random.uniform(6500, 7900)
        return part * (random.choice(PLACES[ax]) if random.random() < 0.8 else random.uniform(*TRAVEL[ax]))

    def moves():
        axis = random.choice(("XYZ", "XY", "Y", "Z", "Z"))
        to, speed = tuple(anywhere(ax) for ax in axis), tuple(SPEED[ax] for ax in axis)
        stage.move(to if len(axis) > 1 else to[0], axis, is_absolute=True, is_blocking=random.random() < 0.7, speed=speed)

    def steps():
        ax = random.choice("XYZ")
        stage.move(random.uniform(-0.1, 0.1) * pace[ax], ax, is_blocking=random.random() < 0.5, speed=SPEED[ax])

    def jogs():
        ax = random.choice("XYYZZZ")
        stage.moveForeverByAxis(speed=random.choice((-1, 1)) * pace[ax] * random.uniform(0.3, 1), axis=ax)
        time.sleep(random.uniform(0.02, 0.2))
        stage.moveForeverByAxis(speed=0, axis=ax)

    def joystick():
        """The one on the page: every 0.1 s other speeds, each a request of its own, then the release."""
        speeds = [(0, *(random.choice((0, 1)) * random.uniform(-1, 1) * pace[ax] for ax in "XYZ"))
                  for _ in range(random.randint(2, 6))]
        requests = [threading.Thread(target=attempt, args=(stage.moveForever, *what), daemon=True)
                    for what in [(speed,) for speed in speeds] + [((0, 0, 0, 0), True)]]
        for request in requests:
            request.start()
            time.sleep(0.1)
        for request in requests:
            request.join()

    def stops():
        time.sleep(random.uniform(0.1, 0.5))
        stage.stopAll()

    def scans():
        fromHere = random.random() < 0.3
        (x, dx), (y, dy) = ((part * random.uniform(*start), part * random.uniform(100, step))
                            for start, step in (((-60000, 30000), 12000), ((-20000, 10000), 8000)))
        stage.start_stage_scanning(xstart=None if fromHere else x, xstep=dx, nx=random.randint(2, 4),
                                   ystart=None if fromHere else y, ystep=dy, ny=random.randint(2, 4), speed=SPEED["X"],
                                   tsettle=random.uniform(0, 30), tExposure=random.uniform(10, 50))
        time.sleep(random.uniform(0, 0.6))
        if random.random() < 0.5:
            stage.stop_stage_scanning()

    def changes():
        stage.guardRetract()
        stage.move(random.choice(TURRET), "A", is_absolute=True, speed=SPEED["A"])
        time.sleep(random.uniform(0.1, 0.3))

    def repeat(act):
        while time.monotonic() < until:
            attempt(act)
            time.sleep(random.uniform(0, 0.05))

    acts = [moves, jogs, steps] * 2 + [joystick, scans, stops] + [changes] * turret
    threads = [threading.Thread(target=repeat, args=(act,), name=act.__name__, daemon=True) for act in acts]
    for t in threads:
        t.start()
    for t in threads:
        t.join(SECONDS + 10)
    counts = {what: (done + refused).count(what) for what in dict.fromkeys(done + refused)}
    print(judge.looks, "looks;", counts)        # with pytest -s
    assert not judge.astray and not judge.tooClose and not errors and not any(t.is_alive() for t in threads)
    assert judge.looks > 100 * SECONDS and all(counts.get(act.__name__) for act in acts)

    stage.stopAll()         # a scan may still run
    board.short = 0         # and nothing stays blocked
    stage.guardRetract()
    if turret:
        stage.move(0, "A", is_absolute=True, speed=SPEED["A"])
    stage.move((1000, 1000), "XY", is_absolute=True, speed=SPEED["X"])
    stage.move(7100, "Z", is_absolute=True, speed=SPEED["Z"])
    assert judge.places() == [0, 1000, 1000, 7100]
    judge.over = True
    judge.join()
