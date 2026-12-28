"""The new limits (model/stage_limits.py) against the lens protection they replace
(model/objective_guard.py), at random places of random stands. Goes together with the old module.

Where the two differ on purpose: the old one took the lowest sample and the deepest rim of all the
places a lens may stand at together, the new one looks at each place, so on a tilted slide in a holder
it may allow more, never less; and the retract height ends where the Z axis does.
"""
import random

import pytest

from imswitch.imcontrol.model.objective_guard import Lens, ObjectiveGuard
from imswitch.imcontrol.model.stage_limits import Limits, Objective, SampleInHolder, Window, plane_through


def stand(rng):
    """The same random stand twice: (old, new, how far the lenses are apart)."""
    towards, apart = rng.choice((1, -1)), rng.choice((0.0, 29000.0, 38000.0))
    lenses = [dict(slot=k, name=name, focus=rng.uniform(3000, 9000), wd=rng.uniform(150, 20000), nose=rng.uniform(8000, 30000))
              for k, name in enumerate(("4x", "20x"))]
    glass = rng.choice((None, 0.0, 170.0, 1000.0))
    tilt = [rng.uniform(-0.04, 0.04) for _ in "xy"]
    points = [(x := rng.uniform(0, 90000), y := rng.uniform(0, 60000), tilt[0] * x + tilt[1] * y + rng.uniform(-300, 300))
              for _ in range(rng.choice((0, 1, 2, 3, 4, 9)))]
    holder = rng.random() < 0.4
    window, depth = [15000.0, 10000.0, 85000.0, 50000.0], rng.uniform(500, 4000)
    travel = (0.0, 0.0, 100000.0, 70000.0) if rng.random() < 0.7 else None

    old = ObjectiveGuard({"enabled": True, "glassUm": glass, "turretClearanceUm": 2500.0,
                          "surface": [{"x": x, "y": y, "dz": towards * rise} for x, y, rise in points],
                          "holder": {"enabled": holder, "openings": [window], "rimDepthUm": depth}},
                         [Lens(k["slot"], k["name"], k["focus"], k["wd"], k["nose"]) for k in lenses], sign=towards)
    old.setFrame(towards, 0.0, travel)
    new = Limits({"X": (0.0, 100000.0), "Y": (0.0, 70000.0)} if travel else {}, towards,
                 [Objective(k["slot"], k["name"], 1, turretA=k["slot"] * apart, focusZ=k["focus"],
                            workingDistanceMm=k["wd"] / 1000, noseDiameterMm=k["nose"] / 1000) for k in lenses],
                 SampleInHolder(plane_through(points), Window([tuple(window)], depth if holder else 0.0)),
                 glass, 2500.0)
    return old, new, apart, holder and bool(points)


@pytest.mark.parametrize("seed", range(8))
def test_old_and_new_limits_agree(seed):
    rng, asked, looser = random.Random(seed), 0, 0
    for _ in range(400):
        old, new, apart, both = stand(rng)
        t = new.towards
        for _ in range(12):
            x, y = sorted(rng.uniform(0, 100000) for _ in "ab"), sorted(rng.uniform(0, 70000) for _ in "ab")
            rect = (x[0], y[0], x[1], y[1]) if rng.random() < 0.5 else (x[0], y[0], x[0], y[0])
            slot = rng.choice((0, 1, None))
            if not apart and slot is not None:
                new.inBeam = slot       # the old one counts only the lens in the beam when there is no other
            was, now = old.limit(rect, slot, apart), new.zLimit(rect, slot)
            asked += 1
            if both and abs(was.z - now.z) > 1e-6:
                assert t * (now.z - was.z) > 0
                looser += 1
                continue
            assert now.z == pytest.approx(was.z)
            assert now.lens.slot == was.slot and {"focus": "sample"}.get(was.why, was.why) == now.why
            new.inBeam = None
            assert new.retractZ(rect).z == pytest.approx(old.clearZ(rect, apart).z)
    assert asked == 4800 and looser < asked / 4
