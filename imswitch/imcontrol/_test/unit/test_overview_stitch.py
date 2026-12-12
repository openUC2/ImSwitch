"""Overview camera: one calibration places snapshots taken anywhere; they stitch to the tray."""
import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from imswitch.imcontrol.model import overview_stitch as ov  # noqa: E402

UPP = 50.0
TRAY = {"minX": 0.0, "maxX": 130000.0, "minY": 0.0, "maxY": 90000.0}
CAM_W, CAM_H = 640, 480
# a slightly tilted camera: 100 µm per pixel, some perspective, axes flipped in Y
H_REF = np.array([[100.0, 4.0, 20000.0],
                  [3.0, -98.0, 60000.0],
                  [1e-6, 2e-6, 1.0]])
S_REF = (50000.0, 30000.0)


def _tray():
    """A smooth texture on the tray at UPP µm/px (what the stage coordinates look like)."""
    h, w = int(TRAY["maxY"] / UPP), int(TRAY["maxX"] / UPP)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = 120 + 60 * np.sin(xx / 37.0) * np.cos(yy / 23.0) + 40 * np.sin((xx + yy) / 91.0)
    return np.clip(img, 0, 255).astype(np.uint8)


def _snap(tray, stage):
    """What the camera shows with the stage at ``stage``: pixel p sees s = H_ref(p) + S - S_ref."""
    to_tray = np.array([[1 / UPP, 0, 0], [0, 1 / UPP, 0], [0, 0, 1]])
    M = to_tray @ ov.at_stage(H_REF, S_REF, stage)
    return cv2.warpPerspective(tray, M, (CAM_W, CAM_H),
                               flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)


def test_fit_recovers_the_homography_from_four_corners():
    px = [[10, 20], [600, 15], [620, 470], [5, 460]]
    H, rms = ov.fit_homography(px, ov.apply(H_REF, px))
    assert rms < 0.01                                # µm, on coordinates of ~1e5 µm
    assert np.allclose(ov.apply(H, [[320, 240]]), ov.apply(H_REF, [[320, 240]]), atol=1e-3)


def test_fit_refuses_points_on_one_line():
    with pytest.raises(ValueError):
        ov.fit_homography([[0, 0], [1, 1], [2, 2], [3, 3]], [[0, 0], [1, 1], [2, 2], [3, 3]])


def test_moving_the_stage_shifts_what_a_pixel_sees_by_the_same_distance():
    moved = ov.at_stage(H_REF, S_REF, (S_REF[0] + 1000.0, S_REF[1] - 500.0))
    before, after = ov.apply(H_REF, [[100, 100]])[0], ov.apply(moved, [[100, 100]])[0]
    assert np.allclose(after - before, [1000.0, -500.0])


def test_snapshots_from_several_stage_positions_stitch_to_the_tray():
    tray = _tray()
    area = {"minX": 30000.0, "maxX": 100000.0, "minY": 20000.0, "maxY": 70000.0}
    positions = ov.capture_positions(H_REF, S_REF, CAM_W, CAM_H, area, S_REF, overlap=0.2)
    assert len(positions) > 1                       # field ~64 x 47 mm, the area 70 x 50
    shots = [(_snap(tray, p), p) for p in positions]
    picture, bounds = ov.stitch(shots, H_REF, S_REF, upp=UPP, bounds=area)
    r0, c0 = int(area["minY"] / UPP), int(area["minX"] / UPP)
    truth = tray[r0:r0 + picture.shape[0], c0:c0 + picture.shape[1]].astype(float)
    inner = (slice(5, -5), slice(5, -5))           # interpolation at the very edge
    assert picture.shape == truth.shape
    assert (picture[inner] > 0).all()                # every part of the area was seen
    assert np.abs(picture[inner].astype(float) - truth[inner]).mean() < 4.0
    assert bounds == area


def test_one_shot_when_the_camera_already_sees_the_area():
    # the camera field at S_REF is about 22-84 mm in X and 15-60 mm in Y
    area = {"minX": 40000.0, "maxX": 50000.0, "minY": 30000.0, "maxY": 40000.0}
    assert ov.capture_positions(H_REF, S_REF, CAM_W, CAM_H, area, S_REF) == [S_REF]


def test_a_broken_calibration_does_not_allocate_a_huge_picture():
    with pytest.raises(ValueError):
        ov.stitch([(np.zeros((CAM_H, CAM_W), np.uint8), S_REF)], H_REF * [[100], [100], [1]],
                  S_REF, upp=UPP)
