"""The crash-detector wizard: rest noise, step-wise approach, contact, push, retract."""
import random
import threading

import pytest

from imswitch.imcontrol.model.collision_probe import (
    CollisionProbe, ProbeParams, contact_level, recommend_threshold, rest_statistics)


class _Rig:
    """Stage axis + collision sensor: rest 1800 counts, noise ~5 counts, and
    once Z passes the contact the sensor falls by ``per_um`` counts per µm."""

    def __init__(self, contact=150.0, per_um=-12.0, z=0.0, trip_at=None, refuse_back=False):
        self.z, self.contact, self.per_um = z, contact, per_um
        self.trip_at, self.refuse_back = trip_at, refuse_back
        self.moves = []
        self.rng = random.Random(1)
        self.t = 0.0

    def read(self):
        push = max(0.0, self.z - self.contact)
        dev = self.per_um * push
        return {"filtered": 1800 + dev + self.rng.gauss(0, 5),
                "trip": int(self.trip_at is not None and abs(dev) > self.trip_at)}

    def move_rel(self, axis, um):
        if self.refuse_back and um < 0:
            raise RuntimeError("bus power off")
        self.moves.append((axis, um))
        self.z += um

    def position(self, axis):
        return self.z

    def sleep(self, s):
        self.t += s

    def clock(self):
        self.t += 0.01
        return self.t


def _probe(rig, stop=None):
    return CollisionProbe(rig.read, rig.move_rel, rig.position, stop=stop,
                          sleep=rig.sleep, clock=rig.clock)


def test_rest_statistics_are_robust_to_a_spike():
    rest, noise = rest_statistics([100, 101, 99, 100, 102, 98, 100, 900])
    assert rest == 100 and noise < 3


def test_contact_is_found_within_one_step_and_the_axis_returns():
    rig = _Rig(contact=150.0, z=1000.0, per_um=-12.0)
    rig.contact = 1150.0
    r = _probe(rig).run(ProbeParams(stepUm=5, maxTravelUm=400, pushUm=10, idleS=2))
    assert r.status == "contact"
    assert 150 <= r.contactTravelUm <= 160          # contact at 150 µm, reported within a step
    assert r.contactPosition == pytest.approx(1000 + r.contactTravelUm)
    assert r.pushedUm == pytest.approx(10)
    assert r.countsPerUm == pytest.approx(12, rel=0.25)
    assert r.retracted and rig.z == pytest.approx(1000.0)
    # half of the deviation 10 µm past contact, above the noise floor
    assert 30 <= r.recommendedThreshold <= r.deviationAfterPush


def test_no_contact_within_the_travel_retracts_and_says_so():
    rig = _Rig(contact=10_000.0)
    r = _probe(rig).run(ProbeParams(stepUm=10, maxTravelUm=100, idleS=1))
    assert r.status == "no_contact" and "100" in r.message
    assert rig.z == pytest.approx(0.0) and r.retracted


def test_the_direction_is_respected():
    rig = _Rig(contact=-80.0, per_um=12.0)
    rig.read = lambda: {"filtered": 1800 + 12 * max(0.0, -80.0 - rig.z), "trip": 0}
    r = _probe(rig).run(ProbeParams(direction=-1, stepUm=5, maxTravelUm=200, pushUm=0, idleS=1))
    assert r.status == "contact" and r.contactPosition < 0
    assert all(um < 0 for _, um in rig.moves[:-1]) and rig.moves[-1][1] > 0


def test_a_board_trip_counts_as_contact_at_once():
    rig = _Rig(contact=50.0, per_um=-40.0, trip_at=30)
    r = _probe(rig).run(ProbeParams(stepUm=5, maxTravelUm=200, pushUm=0, idleS=1))
    assert r.status == "contact" and r.contactTravelUm == pytest.approx(55)


def test_a_stop_ends_the_approach_and_retracts():
    rig = _Rig(contact=10_000.0)
    stop = threading.Event()
    probe = _probe(rig, stop)
    original = rig.move_rel

    def move_then_stop(axis, um):
        original(axis, um)
        if len(rig.moves) == 3:
            stop.set()
    rig.move_rel = move_then_stop
    probe._move_rel = move_then_stop
    r = probe.run(ProbeParams(stepUm=5, maxTravelUm=500, idleS=1))
    assert r.status == "stopped" and rig.z == pytest.approx(0.0)


def test_a_failed_retract_after_a_trip_is_reported():
    rig = _Rig(contact=50.0, per_um=-40.0, trip_at=30, refuse_back=True)
    r = _probe(rig).run(ProbeParams(stepUm=5, maxTravelUm=200, pushUm=0, idleS=1))
    assert r.status == "tripped" and not r.retracted
    assert "could not move back" in r.message


def test_parameters_that_cannot_stop_in_time_are_refused():
    with pytest.raises(ValueError):
        ProbeParams(stepUm=200).checked()
    with pytest.raises(ValueError):
        ProbeParams(direction=0).checked()


def test_threshold_recommendation():
    assert contact_level(2) == 15 and contact_level(10) == 50
    assert recommend_threshold(5, None) == 40          # 8 x noise
    assert recommend_threshold(2, None) == 30          # firmware floor
    assert recommend_threshold(5, 600) == 300          # half the push response


def test_the_virtual_sensor_and_the_probe_find_its_contact():
    """The virtual microscope's sensor drives the same probe end to end."""
    from imswitch.imcontrol.model.managers.rs232.VirtualESP32Manager import _CollisionSensor
    stage = {"Z": 0.0}
    sensor = _CollisionSensor({"collisionContactZ": 120, "collisionCountsPerUm": -8},
                              stage_z=lambda: stage["Z"], rng=random.Random(2))
    events = []
    sensor.register_collision_callback(events.append)

    def move_rel(axis, um):
        stage[axis] += um
    t = [0.0]
    probe = CollisionProbe(sensor.get_status, move_rel, lambda axis: stage[axis],
                           sleep=lambda s: t.__setitem__(0, t[0] + s),
                           clock=lambda: t.__setitem__(0, t[0] + 0.01) or t[0])
    r = probe.run(ProbeParams(stepUm=5, maxTravelUm=300, pushUm=10, idleS=1))
    assert r.status == "contact" and 120 <= r.contactPosition <= 130
    assert stage["Z"] == pytest.approx(0.0)
    assert r.countsPerUm == pytest.approx(8, rel=0.3)
    assert any(e["trip"] for e in events)       # the simulated board tripped too
