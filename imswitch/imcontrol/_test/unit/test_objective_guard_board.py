"""Lens protection against a simulated motor board: moves take time, some end early (an end
switch, a stall), some messages get lost and some positions are another axis' (as on the FRAME).
Several threads send random moves, jogs, stops, scans and lens changes. All the time a judge who
knows where the axes really are compares that with what the stage takes for possible, and
measures the distance of the lenses."""
import random
import threading
import time

import pytest

from imswitch.imcontrol._test.unit.test_objective_guard import NO_ANSWER, WINDOW, protected
from imswitch.imcontrol.model.managers.positioners import GuardedStage
from imswitch.imcontrol.model.managers.positioners.PositionerManager import StageLimitError

SECONDS = 8
TURRET = (29000, 0)
TILT = (0.01, -0.004)       # of the slide, µm per µm
LOST, MIXED_UP, SHORT = 0.3, 0.1, 0.1       # far more often than on a FRAME
SPEED = {"X": 300000, "Y": 300000, "Z": 80000, "A": 200000}
TRAVEL = {"X": (-90000, 90000), "Y": (-45000, 45000), "Z": (0, 7900)}
PLACES = {"X": (0, 0, 70000), "Y": (0, 35000), "Z": (1000, 7100)}      # the window and the rim, far and near
AT_THE_SAMPLE = 0.05            # there: how far XY and how fast the jogs go, against the whole travel


class SimulatedBoard:
    def __init__(self, stage, parent, turret, line=0.0):
        """``line``: how long a command takes on the serial line (s), one after the other."""
        self.stage, self.motor, self.lenses, self.turret = stage, parent.motor, stage.objectiveGuard.lenses, turret
        self.lock, self.wire, self.line = threading.RLock(), threading.Lock(), line
        self.pos = dict.fromkeys(range(4), 0.0)
        self.target, self.speed, self.waiting = {}, {}, {}
        self.scanning = self.scanStopped = False
        self.short = SHORT
        self.log, self.astray, self.tooClose, self.running = [], [], [], True
        parent.serial.is_connected = True       # uc2rest waits for blocking moves only then
        parent.post_json = self.post_json
        threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        last = time.monotonic()
        while self.running:
            time.sleep(0.001)
            now = time.monotonic()
            dt, last = now - last, now
            with self.lock:
                parts = max(1, int(dt / 0.001))
                for _ in range(parts):
                    for i, target in list(self.target.items()):
                        way, step = target - self.pos[i], self.speed[i] * dt / parts
                        self.pos[i] = target if abs(way) <= step else self.pos[i] + (step if way > 0 else -step)
                        if self.pos[i] == target:
                            self.ends(i)
                    self.judge()

    def ends(self, i):
        """Axis ``i`` stands: the board says where, mostly, and then that it is done."""
        self.target.pop(i, None)
        if random.random() > LOST:
            told = self.pos[0 if random.random() < MIXED_UP else i]
            self.motor._callback_motor_status({"steppers": [{"stepperid": i, "position": told, "isDone": 1}]})
        self.over(i)

    def over(self, i, told=True):
        """The move that ``i`` was on is over. It is answered when that holds for all its axes."""
        axes, done = self.waiting.pop(i, (set(), None))
        axes.discard(i)
        if done and not axes and told:
            done.set()

    def go(self, i, target, speed):
        """Another command takes the axis over. The end of the one before is told, or not."""
        self.over(i, random.random() < 0.5)
        self.target[i], self.speed[i] = target, speed

    def judge(self):
        for i, ax in enumerate("AXYZ"):
            lo, hi = self.stage._guardRange(ax)
            if not lo - 10 <= self.pos[i] <= hi + 10 and len(self.astray) < 3:
                self.astray.append((ax, round(self.pos[i]), "is not in", round(lo), round(hi), self.log[-24:]))
        a, x, y, z = (self.pos[i] for i in range(4))
        for lens in self.lenses if self.turret else self.lenses[1:]:
            beside = a - TURRET[lens.slot] if self.turret else 0.0
            for at in (x + beside, x - beside):         # which way the slider goes is not known
                r = lens.noseDiameter / 2
                underRim = abs(at) + r > 74000 or abs(y) + r > 32500
                room = lens.focus + TILT[0] * at + TILT[1] * y + lens.workingDistance - z
                room -= WINDOW["rimDepthUm"] if underRim else 0
                if room < (300 if underRim else lens.workingDistance / 2) - 5 and len(self.tooClose) < 3:
                    self.tooClose.append((lens.name, "rim" if underRim else "sample", round(room),
                                          [round(self.pos[i]) for i in range(4)], self.log[-24:]))

    def scan(self, p):
        """From picture to picture, whatever else happens to the axes. A start while it runs is
        ignored, but its steps count from then on and it undoes a stop (uc2-esp32, StageScan.cpp)."""
        for n in range(p["nX"] * p["nY"]):
            if self.scanStopped:
                break
            row, column = divmod(n, p["nX"])
            column = p["nX"] - 1 - column if row % 2 else column
            with self.lock:
                self.go(1, p["xStart"] + column * self.scanSteps[0], p["speed"])
                self.go(2, p["yStart"] + row * self.scanSteps[1], p["speed"])
            latest = time.monotonic() + 1.5
            while self.target.keys() & {1, 2} and not self.scanStopped and time.monotonic() < latest:
                time.sleep(0.002)
            time.sleep((p["tPre"] + p["tPost"]) / 1000)
        self.scanning = False
        if random.random() > LOST:
            self.motor._callback_stagescan_complete({"stagescan": True, "success": 1})

    def post_json(self, path, payload, getReturn=True, timeout=1, **kwargs):
        with self.wire:
            time.sleep(self.line)
        time.sleep(random.uniform(0.0005, 0.004))
        if path == "/motor_get":
            with self.lock:
                told = dict(self.pos)
            if random.random() < LOST / 3:
                return NO_ANSWER
            if random.random() < MIXED_UP:
                told[random.choice((1, 2, 3))] = told[0]
            return [{"motor": {"steppers": [{"stepperid": i, "position": p} for i, p in told.items()]}}]
        if "stagescan" in payload:
            p = payload["stagescan"]
            self.scanStopped = bool(p.get("stopped"))
            if self.scanStopped:
                return {}
            with self.lock:     # a start of less than a step: from here
                p = {**p, "xStart": int(p["xStart"]) or self.pos[1], "yStart": int(p["yStart"]) or self.pos[2]}
            self.scanSteps = p["xStep"], p["yStep"]
            if not self.scanning:
                self.scanning = True
                threading.Thread(target=self.scan, args=(p,)).start()
            return {}
        axes, done = set(), threading.Event()
        with self.lock:
            for s in payload["motor"]["steppers"]:
                i = s["stepperid"]
                self.log.append((round(time.monotonic() % 100, 3), threading.current_thread().name, "AXYZ"[i], round(self.pos[i]), s))
                if "isstop" in s or s.get("isforever") == 0:
                    if i in self.target:
                        self.ends(i)
                    continue
                way = 1e6 if s["speed"] > 0 else -1e6
                if "position" in s:
                    way = s["position"] - (self.pos[i] if s["isabs"] else 0)
                if random.random() < self.short:
                    way *= random.random()
                self.go(i, self.pos[i] + way, abs(s["speed"]))
                self.waiting[i] = axes, done
                axes.add(i)
        if not getReturn or not timeout:
            return 7
        return [{"qid": 7, "state": "done"}] if done.wait(min(timeout, 0.5)) and random.random() > 0.05 else NO_ANSWER


@pytest.mark.parametrize("turret, line, near", [(True, 0.0, False), (False, 0.02, False), (False, 0.0, True)])
def test_no_lens_ever_comes_too_close(turret, line, near, monkeypatch):
    """``line``: see SimulatedBoard. ``near``: all of it close to the sample, with Z around its limit."""
    monkeypatch.setattr(GuardedStage, "SCAN_ENDS_S", 1.0)       # the scans here end faster
    if not line:        # and so does everything else: more happens in the same time
        monkeypatch.setattr(GuardedStage, "IN_TRANSIT_S", 0.08)
        monkeypatch.setattr(GuardedStage, "AT_REST_S", 0.3)
    surface = [{"x": x, "y": y, "dz": TILT[0] * x + TILT[1] * y} for x, y in ((0, 0), (30000, 0), (0, 20000), (-30000, -10000))]
    stage, parent, _ = protected(config={"holder": WINDOW, "surface": surface}, turret=TURRET if turret else None)
    board = SimulatedBoard(stage, parent, turret, line)
    until, errors, part = time.monotonic() + SECONDS, [], AT_THE_SAMPLE if near else 1
    pace = {ax: v * part for ax, v in SPEED.items()}

    def attempt(act, *args):
        try:
            act(*args)
        except StageLimitError:
            pass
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
        stage.moveForeverByAxis(speed=0, axis=ax, is_stop=True)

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
        stage.start_stage_scanning(xstart=0 if fromHere else x, xstep=dx, nx=random.randint(2, 4),
                                   ystart=0 if fromHere else y, ystep=dy, ny=random.randint(2, 4), speed=SPEED["X"],
                                   tsettle=random.uniform(0, 50), tExposure=random.uniform(20, 100))
        time.sleep(random.uniform(0, 1))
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
    time.sleep(SECONDS)
    stage.stop_stage_scanning()         # also one that waits for its turn
    for t in threads:
        t.join(20)
    assert not board.astray and not board.tooClose and not errors and not any(t.is_alive() for t in threads)

    latest, board.short = time.monotonic() + 5, 0       # and nothing stays blocked
    while True:
        try:
            stage.guardRetract()
            if turret:
                stage.move(0, "A", is_absolute=True, speed=SPEED["A"])
            stage.move((1000, 1000), "XY", is_absolute=True, speed=SPEED["X"])
            stage.move(7100, "Z", is_absolute=True, speed=SPEED["Z"])
            break
        except StageLimitError:
            if time.monotonic() > latest:
                raise
            time.sleep(0.1)
    board.running = False
    assert [round(p) for p in board.pos.values()] == [0, 1000, 1000, 7100]
