"""The request->plan step is pure; these pin the decisions the acquisition loop relies on."""
import pytest

from imswitch.imcontrol.controller.controllers.experiment_controller.models import ParameterValue, SyntheticChannel
from imswitch.imcontrol.controller.controllers.experiment_controller.scan_plan import (
    burst_limits, resolve_channels, z_offsets, writer_flags)


_REQUIRED = dict(timeLapsePeriod=0, numberOfImages=1, autoFocus=False, autoFocusMin=0, autoFocusMax=0,
                 autoFocusStepSize=1, zStack=False, zStackMin=0, zStackMax=0)


def _p(**kw):
    return ParameterValue(**{**_REQUIRED, **kw})


def test_synthetic_channels_append_in_lockstep():
    plan = resolve_channels(_p(
        illumination=["LED", "Laser"], illuIntensities=[100, 0], exposureTimes=[10, 20], gains=[1, 2],
        syntheticChannels=[SyntheticChannel(name="ring", kind="ring", enabled=True, intensityR=200, radius=3),
                           SyntheticChannel(name="dpc", kind="dpc", enabled=False, intensityG=50)],
        performanceMode=True))
    assert plan.sources == ["LED", "Laser", "ring"]
    assert plan.kinds == ["default", "default", "ring"]
    assert plan.intensities == [100, 0, 200]
    assert len(plan.gains) == len(plan.exposures) == 3
    assert plan.params["ring"]["radius"] == 3 and plan.params["ring"]["intensityR"] == 200
    assert plan.performance_mode is False          # LED-matrix channel forces normal mode
    assert plan.keep_illumination_on is False      # auto + 2 active channels
    assert not plan.passthrough


def test_passthrough_collapses_to_one_inert_sentinel():
    plan = resolve_channels(_p(illumination=["LED"], illuIntensities=[0]))
    assert plan.passthrough
    assert plan.sources == ["LED"] and plan.gains == [-1] and plan.exposures == [0]
    assert plan.keep_illumination_on is True
    assert resolve_channels(_p()).sources == ["default"]



def test_unset_channel_keeps_the_camera_settings():
    # The UI sends None for a channel nobody set an exposure/gain for: the camera
    # stays as it is (exposure <= 0 and gain < 0 are left alone by the setter).
    plan = resolve_channels(_p(illumination=["LED", "Laser"], illuIntensities=[10, 5],
                               exposureTimes=[None, 20], gains=[None, 3]))
    assert plan.exposures == [0, 20] and plan.gains == [-1, 3]

def test_keep_on_setting_overrides_auto():
    assert resolve_channels(_p(illumination=["a"], illuIntensities=[5], keepIlluminationOn="off")).keep_illumination_on is False
    assert resolve_channels(_p(illumination=["a"], illuIntensities=[5])).keep_illumination_on is True


def test_z_offsets_are_relative_and_sorted():
    assert z_offsets(_p(zStack=False, zStackMin=-10, zStackMax=10, zStackStepSize=5)) == [0.0]
    assert z_offsets(_p(zStack=True, zStackMin=-10, zStackMax=10, zStackStepSize=10)) == [-10.0, 0.0, 10.0]
    assert z_offsets(_p(zStack=True, zStackMode="individual", zStackOffsets=[4, -2, 0])) == [-2.0, 0.0, 4.0]


def test_single_position_scan_never_stitches():
    p = _p(ome_write_stitched_tiff=True, ome_write_zarr=True)
    single = writer_flags(p, [[{}], [{}]])
    grid = writer_flags(p, [[{}, {}], [{}]])
    assert single["write_single_tiff"] and not single["write_stitched_tiff"]
    assert grid["write_stitched_tiff"] and not grid["write_single_tiff"]


def test_single_position_scan_is_saved_with_only_the_stitched_tiff_chosen():
    """The default format; such a run used to end without any image."""
    single = writer_flags(_p(ome_write_stitched_tiff=True, ome_write_zarr=False), [[{}], [{}]])
    assert single["write_tiff"] and not single["write_stitched_tiff"]
    grid = writer_flags(_p(ome_write_stitched_tiff=True, ome_write_zarr=False), [[{}, {}]])
    assert grid["write_stitched_tiff"] and not grid["write_tiff"]


def test_performance_mode_reads_the_plan_not_phantom_fields():
    # zStackEnabled/zStackStart/illuExposures never existed on ParameterValue: perf
    # mode scanned one plane at a 50 ms default until it was pointed at the plan.
    from imswitch.imcontrol.controller.controllers.experiment_controller.experiment_performance_mode import (
        ExperimentPerformanceMode)
    perf = object.__new__(ExperimentPerformanceMode)
    assert perf._extract_z_stack_parameters({"z_positions": [-10.0, 0.0, 10.0]}) == {"zstart": -10.0, "zstep": 10.0, "nz": 3}
    assert perf._extract_z_stack_parameters({}) == {"zstart": 0.0, "zstep": 0.0, "nz": 1}
    assert perf._exposures_ms({"exposures": [20, 0, None, 35.5]}) == [20.0, 35.5]


def test_period_0_at_one_position_is_a_burst():
    def limits(tiles=([{}],), **kw):
        p = _p(**{"illumination": ["Laser"], "illuIntensities": [5], "numberOfImages": 500, **kw})
        return burst_limits(p, list(tiles), z_offsets(p), resolve_channels(p))

    assert limits() == {"n_frames": 500, "duration_s": None}
    assert limits(burstStop="duration", burstDurationS=20) == {"n_frames": None, "duration_s": 20}
    assert limits(burstStop="manual", numberOfImages=1) == {"n_frames": None, "duration_s": None}
    assert limits(illuIntensities=[0]) is not None          # the light set by hand
    two_channels = dict(illumination=["a", "b"], illuIntensities=[1, 1])
    for scan in (dict(numberOfImages=1), dict(timeLapsePeriod=1), dict(tiles=[[{}], [{}]]),
                 two_channels,
                 dict(zStack=True, zStackMin=-1, zStackMax=1), dict(keepIlluminationOn="off")):
        assert limits(**scan) is None, scan
    with pytest.raises(ValueError, match="more than one channel"):
        limits(burstStop="manual", **two_channels)
