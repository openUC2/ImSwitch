"""Drift of localization data: both estimators find a drift that was put in."""
import numpy as np
import pytest

from imswitch.imcontrol.model.smlm_drift import (DriftTracker, halves_disagree, interpolate,
                                                 overlap_drift, segments)

SIZE = 12_000       # nm


def _recording(drift, n_frames=4000, per_frame=8, filaments=True, precision=10.0, seed=1):
    """Blinks of molecules on filaments (or spots), moved by ``drift(frame) -> (n, 2)``."""
    rng = np.random.default_rng(seed)
    if filaments:
        molecules = []
        for _ in range(14):
            angle = rng.uniform(0, np.pi) + np.cumsum(rng.normal(0, 0.02, 800))
            path = rng.uniform(0, SIZE, 2) + 20 * np.cumsum(
                np.column_stack([np.cos(angle), np.sin(angle)]), axis=0)
            molecules.append(path[rng.integers(0, 800, 300)] + rng.normal(0, 8, (300, 2)))
        molecules = np.concatenate(molecules)
        molecules = molecules[((molecules > 0) & (molecules < SIZE)).all(axis=1)]
    else:
        molecules = rng.uniform(0, SIZE, (400, 2))
    frames = np.repeat(np.arange(n_frames), per_frame)
    points = molecules[rng.integers(0, len(molecules), len(frames))]
    noise = rng.uniform(0, SIZE, (len(frames) // 10, 2))        # unbound dyes, anywhere
    points = np.concatenate([points + rng.normal(0, precision, points.shape), noise])
    frames = np.concatenate([frames, rng.integers(0, n_frames, len(noise))])
    order = np.argsort(frames, kind="stable")
    return frames[order], (points + drift(frames))[order]


def _slow(frame):
    """300 nm away over the run, with a swing on top."""
    t = np.asarray(frame) / 4000
    return np.column_stack([300 * t, -180 * t + 40 * np.sin(2 * np.pi * 2 * t)])


def _rms(trace, drift, n_frames=4000):
    at = np.linspace(200, n_frames - 200, 100)
    error = interpolate(trace, at) - drift(at)
    return float(np.sqrt(((error - error.mean(axis=0)) ** 2).sum(axis=1).mean()))


@pytest.mark.parametrize("filaments", [True, False])
def test_the_live_tracker_follows_the_drift(filaments):
    frames, points = _recording(_slow, filaments=filaments)
    tracker = DriftTracker((SIZE, SIZE))
    for part in np.split(np.arange(len(frames)), range(100, len(frames), 100)):
        tracker.add(frames[part], points[part])
    tracker.finish()
    assert len(tracker.trace) > 30 and tracker.refused == 0
    assert _rms(np.array(tracker.trace), _slow) < 15
    assert tracker.error < 20


@pytest.mark.parametrize("filaments", [True, False])
def test_pair_overlap_is_finer(filaments):
    frames, points = _recording(_slow, filaments=filaments)
    trace = overlap_drift(frames, points)
    assert _rms(trace, _slow) < 5
    assert np.allclose(trace[0, 1:], 0)


def test_no_drift_stays_no_drift():
    frames, points = _recording(lambda f: np.zeros((len(f), 2)))
    trace = overlap_drift(frames, points)
    assert np.abs(trace[:, 1:] - trace[:, 1:].mean(axis=0)).max() < 12


def test_the_tracker_refuses_what_it_cannot_know():
    """Only unbound dyes: nothing repeats, so no shift is better than another."""
    rng = np.random.default_rng(0)
    tracker = DriftTracker((SIZE, SIZE))
    for i in range(80):
        tracker.add(np.full(100, i), rng.uniform(0, SIZE, (100, 2)))
    assert tracker.refused >= len(tracker.trace) // 2
    assert np.abs(tracker.drift).max() < 250


def test_the_halves_tell_how_well_it_is_known():
    frames, points = _recording(_slow)
    assert halves_disagree(frames, points) < 6


def test_segments_keep_frames_whole():
    frames = np.repeat(np.arange(10), [500, 1, 1, 1, 300, 5, 5, 5, 5, 100])
    number, centres = segments(frames, 100)
    assert all(len(set(number[frames == f])) == 1 for f in range(10))
    assert np.all(np.diff(centres) > 0) and len(centres) == number.max() + 1


def test_too_little_data_gives_no_drift():
    assert len(overlap_drift(np.arange(50), np.zeros((50, 2)))) == 0
    assert np.array_equal(interpolate(np.zeros((0, 3)), np.arange(3)), np.zeros((3, 2)))
