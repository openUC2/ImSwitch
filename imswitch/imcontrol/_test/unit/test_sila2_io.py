"""SiLA io layer: policy loading, frames, plate offsets, objective keys, motion reservation.

No SiLA library needed: io/ has no SiLA imports.
"""
import pytest

from imswitch.imcontrol._test.unit.sila2_fakes import FakeMaster
from imswitch.imcontrol.controller.controllers.sila2.io import frames
from imswitch.imcontrol.controller.controllers.sila2.io.config import ConfigError, load_policy
from imswitch.imcontrol.controller.controllers.sila2.io.errors import Busy, HomingFailed, NotAvailable
from imswitch.imcontrol.controller.controllers.sila2.io.motion import MotionReservation
from imswitch.imcontrol.controller.controllers.sila2.io.stage import StageIO
from imswitch.imcontrol.model.SetupInfo import SiLA2Info


# --- policy ---------------------------------------------------------------------------------

def test_defaults_follow_the_stage_kind():
    virtual = load_policy(SiLA2Info(), virtual_stage=True)
    real = load_policy(SiLA2Info(), virtual_stage=False)
    assert not virtual.require_homing and not virtual.require_travel_limits
    assert real.require_homing and real.require_travel_limits
    assert real.require_pixel_size_calibration
    assert virtual.max_relative_z == 100 and virtual.max_positions == 10000


@pytest.mark.parametrize("key,value", [
    ("focusMargin", -1.0),
    ("maxRelativeZ", "100"),
    ("maxPositions", 0),
    ("requireHoming", "yes"),
    ("maxIntensityPercent", {"LED": 150}),
    ("fallbackTravel", {"X": [10, 0]}),
    ("maxPendingBinaryBytes", 1024 * 1024),
])
def test_invalid_value_names_the_key(key, value):
    with pytest.raises(ConfigError) as e:
        load_policy(SiLA2Info(**{key: value}))
    assert str(e.value).startswith(f"sila2.{key}")


def test_toward_sample_direction():
    pos = load_policy(SiLA2Info(), {"zTowardSample": "positive"})
    neg = load_policy(SiLA2Info(), {"zTowardSample": "negative"})
    assert pos.is_toward_sample(0, 10) and not pos.is_toward_sample(10, 0)
    assert neg.is_toward_sample(10, 0) and neg.beyond(-5, 0) and pos.beyond(5, 0)


# --- frames -----------------------------------------------------------------------------------

def test_device_user_round_trip_with_offset():
    offset = {"X": 1000.0, "Y": -250.0, "Z": 30.0}
    device = {"X": 5000.0, "Y": 100.0, "Z": -20.0}
    user = frames.device_to_user(device, offset)
    assert user == {"X": 4000.0, "Y": 350.0, "Z": -50.0}
    assert frames.user_to_device(user, offset) == device


@pytest.fixture(scope="module")
def plate():
    from imswitch.imcontrol.model.labware import LabwareManager
    return LabwareManager().get("corning_96_wellplate_360ul_flat")


@pytest.mark.parametrize("angle", [0.0, 180.0])
def test_unitelabs_offsets_land_on_the_imswitch_wells(plate, angle):
    """A client sends its library well centre minus the A1 centre (UniteLabs frame, Y toward
    row A); the server must put it where ImSwitch's placement puts that well."""
    from imswitch.imcontrol.model.labware.placement import PlatePlacement, to_stage
    placement = PlatePlacement(a1=(14380.0, 11240.0), angle_deg=angle, calibrated=True)
    a1 = plate.wells["A1"]
    for well in ("A1", "A12", "H1", "H12"):
        w = plate.wells[well]
        offset = (w.x - a1.x, w.y - a1.y)          # library frame: row H has negative Y
        got = frames.plate_offset_to_user(offset, placement.a1, placement.angle_deg)
        want = to_stage(plate, placement, well)
        assert got == pytest.approx(want, abs=1e-6), well


def test_plate_offset_to_device_adds_the_offset(plate):
    got = frames.plate_offset_to_device((9000.0, 0.0), (100.0, 200.0), 0.0, {"X": 5.0, "Y": 7.0})
    assert got == pytest.approx((9105.0, 207.0))


def test_objective_keys():
    assert frames.objective_keys(["10x", "20x"]) == ["10x", "20x"]
    assert frames.objective_keys(["No Name", "20x"]) == ["1", "2"]
    assert frames.objective_keys(["", "20x"]) == ["1", "2"]
    assert frames.objective_keys(["10x", "10X"]) == ["1", "2"]
    assert frames.objective_index("20x", ["10x", "20x"]) == 1
    assert frames.objective_index("2", ["No Name", "20x"]) == 1
    with pytest.raises(ValueError):
        frames.objective_index("3", ["a", "b"])


# --- motion reservation -------------------------------------------------------------------------

def test_second_reserve_is_busy():
    m = MotionReservation()
    t = m.reserve("StageController.MoveTo")
    with pytest.raises(Busy) as e:
        m.reserve("StageController.MoveTo")
    assert "MoveTo" in str(e.value)
    m.claim(t)
    m.release(t)
    m.release(m.reserve("again"))


def test_busy_reasons_refuse():
    m = MotionReservation(busy_check=lambda: ["an experiment is running"])
    with pytest.raises(Busy) as e:
        m.reserve("x")
    assert "experiment" in str(e.value)
    m.release(m.reserve("refresh", check_busy=False))


def test_watchdog_releases_an_unclaimed_token():
    now = [0.0]
    m = MotionReservation(claim_timeout=5.0, clock=lambda: now[0])
    m.reserve("refused later")
    now[0] = 4.0
    assert m.holder() == "refused later"
    now[0] = 5.5
    assert m.holder() is None
    m.reserve("next")


def test_claimed_token_survives_the_watchdog_and_finally_releases():
    now = [0.0]
    m = MotionReservation(claim_timeout=5.0, clock=lambda: now[0])
    t = m.reserve("long move")
    m.claim(t)
    now[0] = 100.0
    assert m.holder() == "long move"
    try:
        raise RuntimeError("body failed")
    except RuntimeError:
        pass
    finally:
        m.release(t)
    assert m.holder() is None


def test_wait_idle_takes_it_when_free():
    m = MotionReservation(busy_check=lambda: ["ignored"])
    t = m.wait_idle("refresh", timeout=0.1)
    assert t is not None and m.holder() == "refresh"
    assert m.wait_idle("other", timeout=0.05) is None
    m.release(t)


def test_finite():
    assert frames.finite([1.0, 2]) and not frames.finite([float("nan")])


# --- homing ---------------------------------------------------------------------------------

def test_it_retracts_to_where_the_stage_takes_the_lenses_back():
    master = FakeMaster()
    stage = StageIO(master, load_policy(SiLA2Info(), virtual_stage=False))
    assert stage.safe_z() == -3000                  # no focus is stored: the end of the Z travel
    master.stage.back = -1500.0
    assert stage.safe_z() == -1500 and stage.retract()["Z"] == -1500
    master.stage.back, master.stage.limitEnabled["Z"] = None, False
    with pytest.raises(NotAvailable, match="store the focus"):
        stage.safe_z()


def test_a_locked_homing_is_refused_before_z_moves():
    """The SLM/DMD locks homing: Z must not go away from the sample first, and nothing failed."""
    master = FakeMaster()
    stage = StageIO(master, policy=None)
    stage.homed = {"Z"}
    master.stage.homingLock = "the SLM/DMD is active"
    with pytest.raises(HomingFailed, match="the SLM/DMD is active"):
        stage.home(["X"])
    assert master.stage.moves == [] and not stage.homing and not stage.homing_failed
