"""Overview camera model: distortion and homography fitted together, masks, coverage, stitching."""
import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
pytest.importorskip("scipy")

from imswitch.imcontrol.model import overview_camera as oc  # noqa: E402
from imswitch.imcontrol.model import overview_stitch as ovs  # noqa: E402

UPP = 50.0
SIZE = (1280, 800)


def tilted_camera(size=SIZE, f_px=900.0, k=(-0.18, 0.03)):
    """The FRAME's overview webcam as a pinhole: 75 mm above the slide, 50 mm behind the
    objective axis (+y), tilted 15° towards it, with barrel distortion. Offsets are the
    sample points' positions relative to the objective axis, in µm."""
    t = np.radians(15.0)
    R = np.array([[1.0, 0.0, 0.0],                      # image right = +x
                  [0.0, -np.cos(t), np.sin(t)],          # image down
                  [0.0, -np.sin(t), -np.cos(t)]])        # optical axis: down, towards the objective
    C = np.array([0.0, 50e3, 75e3])
    K = np.array([[f_px, 0, (size[0] - 1) / 2], [0, f_px, (size[1] - 1) / 2], [0, 0, 1]])
    H = K @ np.c_[R[:, 0], R[:, 1], -R @ C]
    return oc.CameraModel(H, size, k)


def calibration_points(model, n=(9, 7), noise_px=0.0, seed=0, margin=0.03):
    """A mark moved by the stage so that it lands on a grid over the image (the stage
    positions planned from a first fit): (pixels as found, offsets)."""
    w, h = model.size
    gx, gy = np.meshgrid(np.linspace(margin * w, (1 - margin) * w, n[0]),
                         np.linspace(margin * h, (1 - margin) * h, n[1]))
    offsets = model.to_offset(np.c_[gx.ravel(), gy.ravel()])
    rng = np.random.default_rng(seed)
    return model.to_pixel(offsets) + rng.normal(0.0, noise_px, offsets.shape), offsets


def image_error(model, truth, n=(33, 21)):
    """|pixel the model predicts - pixel the camera shows| over a grid on the whole image."""
    w, h = truth.size
    cols, rows = np.meshgrid(np.linspace(0, w - 1, n[0]), np.linspace(0, h - 1, n[1]))
    pixels = np.c_[cols.ravel(), rows.ravel()]
    return np.linalg.norm(model.to_pixel(truth.to_offset(pixels)) - pixels, axis=1)


def test_undistort_inverts_distort():
    model = tilted_camera()
    p = np.random.default_rng(1).uniform([0, 0], SIZE, (500, 2))
    assert np.abs(model.distort(model.undistort(p)) - p).max() < 1e-6


def test_without_distortion_the_model_is_the_homography():
    M = np.linalg.inv(tilted_camera(k=(0, 0)).H)           # pixel -> offset, as clicked calibrations store it
    model = oc.CameraModel.from_pixel_to_offset(M, SIZE)
    p = [[10.0, 20.0], [640.0, 400.0], [1200.0, 790.0]]
    expected = cv2.perspectiveTransform(np.asarray([p], np.float64), M / M[2, 2])[0]
    assert np.allclose(model.to_offset(p), expected, rtol=1e-9, atol=1e-6)
    assert np.allclose(oc.CameraModel.from_dict(model.to_dict()).H, model.H)


def test_fit_recovers_a_tilted_distorted_camera():
    truth = tilted_camera()
    pixels, offsets = calibration_points(truth)
    pixels[3] += [8.0, 0.0]                                 # two marks found wrongly
    pixels[20] += [0.0, -6.0]
    model, report = oc.fit(pixels, offsets, SIZE)
    assert image_error(model, truth).max() < 0.2            # px, corners included (W2's criterion)
    assert model.k == pytest.approx(truth.k, abs=1e-3)
    assert report["nInliers"] == len(pixels) - 2
    assert not report["inliers"][3] and not report["inliers"][20]
    again = oc.CameraModel.from_dict(model.to_dict())
    assert again.to_pixel(offsets[:5]) == pytest.approx(model.to_pixel(offsets[:5]))


def test_fit_with_noisy_marks():
    truth = tilted_camera()
    pixels, offsets = calibration_points(truth, noise_px=0.1, seed=1)
    model, report = oc.fit(pixels, offsets, SIZE)
    err = image_error(model, truth)
    assert np.sqrt(np.mean(err ** 2)) < 0.1                 # the noise averages out
    assert 0.07 < report["rmsPx"] < 0.15
    um_per_px = np.mean(oc.pixel_size_um(truth, (640, 400)))
    assert report["rmsUm"] == pytest.approx(report["rmsPx"] * um_per_px, rel=0.3)


def test_a_plain_homography_misses_the_distortion():
    truth = tilted_camera()
    pixels, offsets = calibration_points(truth)
    model, report = oc.fit(pixels, offsets, SIZE, distortion=False, outlier_px=1e6)
    assert image_error(model, truth).max() > 2.0
    assert report["maxUm"] > 200.0


def test_capture_positions_use_only_usable_pixels():
    model = tilted_camera()
    usable = np.ones(SIZE[::-1], bool)
    usable[int(0.55 * SIZE[1]):, :] = False                  # the diffuser in front of the lower part
    area = {"minX": 10000.0, "maxX": 60000.0, "minY": 20000.0, "maxY": 60000.0}
    positions, share = oc.capture_positions(model, area, (0.0, 0.0), usable)
    assert share == 1.0
    xs, ys = np.meshgrid(np.linspace(area["minX"], area["maxX"], 30), np.linspace(area["minY"], area["maxY"], 30))
    points = np.c_[xs.ravel(), ys.ravel()]
    seen = np.zeros(len(points), bool)
    for sx, sy in positions:
        px = model.to_pixel(points - [sx, sy])
        inside = (px[:, 0] >= 0) & (px[:, 0] <= SIZE[0] - 1) & (px[:, 1] >= 0) & (px[:, 1] <= SIZE[1] - 1)
        r = np.clip(np.round(px[:, 1]).astype(int), 0, SIZE[1] - 1)
        c = np.clip(np.round(px[:, 0]).astype(int), 0, SIZE[0] - 1)
        seen |= inside & usable[r, c]
    assert seen.all()


def _slides(*slots):
    return [{"minX": 2900.0 + 30000 * (k - 1), "maxX": 33900.0 + 30000 * (k - 1), "minY": 1600.0, "maxY": 79600.0}
            for k in slots]


def test_the_shape_of_the_white_saves_positions():
    """Two objectives in front of the white: counted in their true shape they cost a few more
    positions; the largest rectangle beside them costs three times as many."""
    model = oc.CameraModel([[0.0155, 0.0, 600.0], [0.0, 0.0137, 380.0], [0.0, -2.6e-6, 1.0]], SIZE)
    usable = np.ones(SIZE[::-1], np.uint8)
    for centre in ((587, 347), (1005, 385)):
        cv2.circle(usable, centre, 165, 0, -1)
    limits = (1500.0, 127200.0, -5700.0, 81500.0)
    tray = {"minX": 2900.0, "maxX": 123900.0, "minY": 1600.0, "maxY": 79600.0}
    clear, _ = oc.capture_positions(model, _slides(1, 2, 3, 4), (60000.0, 40000.0), None, limits)
    few, share = oc.capture_positions(model, _slides(1, 2, 3, 4), (60000.0, 40000.0), usable > 0, limits)
    boxes = ovs.tile(tray, oc.usable_box(model, usable > 0), (60000.0, 40000.0))
    assert len(clear) <= 4 and len(few) <= 8 and share == 1.0 and len(boxes) > len(few) + 4
    assert all(limits[0] <= x <= limits[1] and limits[2] <= y <= limits[3] for x, y in few)


def test_what_the_stage_cannot_reach_is_said_and_the_rest_is_taken():
    model = oc.CameraModel([[0.0155, 0.0, 640.0], [0.0, 0.0137, 400.0], [0.0, 0.0, 1.0]], SIZE)
    usable = np.zeros(SIZE[::-1], bool)
    usable[400:] = True                                       # shows only what lies above the axis in Y
    positions, share = oc.capture_positions(model, _slides(2), (48000.0, 40000.0), usable,
                                            (1500.0, 127200.0, 20000.0, 81500.0))
    assert 0.6 < share < 0.85 and min(y for _, y in positions) >= 20000.0
    with pytest.raises(ValueError, match="stage cannot bring"):
        oc.capture_positions(model, _slides(2), (48000.0, 40000.0), usable, (1500.0, 127200.0, 81000.0, 81500.0))
    assert oc.capture_positions(model, _slides(2), (48400.0, 40000.0))[1] == 1.0


def _tray(bounds):
    h, w = int(bounds["maxY"] / UPP), int(bounds["maxX"] / UPP)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = 120 + 60 * np.sin(xx / 37.0) * np.cos(yy / 23.0) + 40 * np.sin((xx + yy) / 91.0)
    return np.clip(img, 0, 255).astype(np.uint8)


def _render(model, tray, stage, blocked=None):
    """What the camera shows with the stage at ``stage``: pixel p sees s = S + o(p)."""
    w, h = model.size
    cols, rows = np.meshgrid(np.arange(w), np.arange(h))
    s = model.to_offset(np.c_[cols.ravel(), rows.ravel()]) + stage
    mx, my = (s[:, 0] / UPP).astype(np.float32).reshape(h, w), (s[:, 1] / UPP).astype(np.float32).reshape(h, w)
    frame = cv2.remap(tray, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    if blocked is not None:
        frame[blocked] = 255                                  # the bright knurled diffuser
    return frame


def test_stitch_through_the_model_leaves_the_blocked_pixels_out():
    model = tilted_camera(size=(640, 400), f_px=450.0)
    tray_bounds = {"minX": 0.0, "maxX": 200000.0, "minY": 0.0, "maxY": 160000.0}
    tray = _tray(tray_bounds)
    usable = np.ones((400, 640), bool)
    usable[220:, :] = False
    area = {"minX": 60000.0, "maxX": 110000.0, "minY": 60000.0, "maxY": 100000.0}
    positions, _ = oc.capture_positions(model, area, (0.0, 0.0), usable, rim_px=25)
    assert len(positions) > 1
    shots = [(_render(model, tray, p, blocked=~usable), p) for p in positions]
    picture, bounds = oc.stitch(shots, model, upp=UPP, bounds=area, usable=usable)
    r0, c0 = int(area["minY"] / UPP), int(area["minX"] / UPP)
    truth = tray[r0:r0 + picture.shape[0], c0:c0 + picture.shape[1]].astype(float)
    inner = (slice(5, -5), slice(5, -5))
    assert picture.shape == truth.shape and bounds == area
    assert (picture[inner] > 0).all()
    assert np.abs(picture[inner].astype(float) - truth[inner]).mean() < 4.0


def test_masks_from_a_sweep():
    rng = np.random.default_rng(2)
    frames = []
    for i in range(12):
        f = rng.integers(0, 200, (60, 80)).astype(np.uint8)   # the moving slot: changes everywhere
        f[40:, :] = 90                                        # the diffuser: never changes
        if i % 2 == 0:
            f[5:15, 30:45] = 255                              # glare while glass is under it
        frames.append(f)
    m = oc.masks_from_sweep(frames)
    assert m["blocked"][45:, 10:70].all() and not m["usable"][45:, 10:70].any()
    assert m["glare"][7:13, 32:43].all() and not m["usable"][7:13, 32:43].any()
    assert m["usable"][20:35, 5:75].all()


# -- the white background ------------------------------------------------------------------------
def _lit_frames(shade=None):
    """A sweep of 5 x 5 frames over slides with a white sheet behind the lower half of the
    picture and an objective in front of its edge: (frames, stages, model). The slides carry a
    tape (black), a label (yellowish) and a section; ``shade(y_px, stage)`` darkens the sheet."""
    w, h = 640, 400
    model = oc.CameraModel(np.array([[1 / 130.0, 0, 319.5], [0, 1 / 130.0, 199.5], [0, 0, 1]]), (w, h))
    cols, rows = np.meshgrid(np.arange(w), np.arange(h))
    o = model.to_offset(np.c_[cols.ravel(), rows.ravel()]).reshape(h, w, 2)
    sheet = np.where(rows >= 200, 190.0, 12.0)
    sheet[np.hypot(cols - 420, rows - 190) < 45] = 25.0
    frames, stages = [], []
    for sy in np.linspace(5000, 75000, 5):
        for sx in np.linspace(5000, 115000, 5):
            x, y = o[..., 0] + sx, o[..., 1] + sy
            img = sheet * (1.0 if shade is None else np.where(rows >= 200, shade(rows, sy), 1.0))
            img = np.where((abs(x - 45000) < 9000) & (abs(y - 25000) < 9000), 8.0, img)             # tape
            img = np.where(((x - 80000) / 7000) ** 2 + ((y - 40000) / 3000) ** 2 < 1, img * 0.7, img)
            img = np.repeat(np.clip(img, 0, 255).astype(np.uint8)[..., None], 3, axis=2)
            img[(abs(x - 18000) < 11000) & (abs(y - 15000) < 10000)] = 180, 175, 140                # label
            frames.append(img)
            stages.append((sx, sy))
    return frames, stages, model


AREA = {"minX": 0.0, "maxX": 125000.0, "minY": 0.0, "maxY": 82000.0}


def test_what_lies_on_the_slides_leaves_no_holes_in_the_white():
    frames, stages, model = _lit_frames()
    white, usable = oc.white_reference(frames, stages, model, AREA)
    assert usable[212:390, 10:355].all() and usable[250:390, 10:630].all()
    assert abs(white[usable] - 190).max() < 8                   # under the gaps too
    assert not usable[:195].any()                               # the bright label passed there
    assert not usable[200:228, 395:445].any()                   # the objective stands there


def test_shadows_of_the_holder_are_taken_out_and_the_section_stays():
    def shade(rows, sy):
        return np.where(abs(rows - (250 + sy / 1000)) < 12, 0.75, 1.0) * (1 - 0.1 * sy / 75000)
    clear, stages, model = _lit_frames()
    white, usable = oc.white_reference(clear, stages, model, AREA)
    frames, _, _ = _lit_frames(shade)
    for frame, stage in zip(frames, stages):
        if stage[1] > 60000:          # only black beyond the slides' end in reality: skip
            continue
        light = oc.light_on_white(frame, white, usable)[..., 1]
        glass = usable & (frame[..., 1] > 120) & (clear[stages.index(stage)][..., 1] > 185)
        level = frame[..., 1][glass] / white[..., 1][glass] / light[glass]
        assert np.percentile(abs(level - 1), 90) < 0.06
    near = stages.index((87500.0, 40000.0))
    light = oc.light_on_white(frames[near], white, usable)
    x, y = model.to_pixel([[80000 - 87500, 42000 - 40000]])[0].astype(int)
    if usable[y, x]:
        assert frames[near][y, x, 1] / white[y, x, 1] / light[y, x, 1] < 0.8


def _texture(seed=5, shape=(900, 1200)):
    rng = np.random.default_rng(seed)
    noise = rng.integers(0, 255, shape).astype(np.uint8)
    return cv2.normalize(cv2.GaussianBlur(noise, (0, 0), 3), None, 0, 255, cv2.NORM_MINMAX)


def test_the_microscope_picture_is_found_where_the_overview_shows_it():
    tray = _texture()                                   # 50 µm/px from (0, 0)
    bounds = {"minX": 0.0, "maxX": 1200 * UPP, "minY": 0.0, "maxY": 900 * UPP}
    # the microscope saw rows 300-500, cols 400-560 at 10 µm/px; the overview shows them
    # 2.25 mm right and 1.5 mm up of where the stage put them
    crop = cv2.resize(tray[300:500, 400:560], (800, 1000), interpolation=cv2.INTER_CUBIC)
    put = {"minX": 400 * UPP - 2250, "maxX": 560 * UPP - 2250, "minY": 300 * UPP + 1500, "maxY": 500 * UPP + 1500}
    found = oc.find_shift(np.repeat(tray[..., None], 3, axis=2), bounds, UPP, crop, put)
    assert found["dx"] == pytest.approx(2250, abs=10) and found["dy"] == pytest.approx(-1500, abs=10)
    assert found["score"] > 0.95 and found["runnerUp"] < 0.5
    covered = np.ones(crop.shape, bool)
    covered[:, :500] = False                            # only part of it scanned
    part = oc.find_shift(tray, bounds, UPP, np.where(covered, crop, 0), put, covered)
    assert part["dx"] == pytest.approx(2250, abs=25) and part["dy"] == pytest.approx(-1500, abs=25)


def test_clear_glass_gives_no_clear_match_and_a_small_picture_is_refused():
    tray = _texture()
    bounds = {"minX": 0.0, "maxX": 1200 * UPP, "minY": 0.0, "maxY": 900 * UPP}
    glass = np.full((400, 400), 200, np.uint8) + np.random.default_rng(1).integers(0, 3, (400, 400)).astype(np.uint8)
    put = {"minX": 20000.0, "maxX": 24000.0, "minY": 20000.0, "maxY": 24000.0}
    found = oc.find_shift(tray, bounds, UPP, glass, put)
    assert found["score"] - found["runnerUp"] < 0.1
    with pytest.raises(ValueError):
        oc.find_shift(tray, bounds, UPP, glass[:40, :40], {**put, "maxX": 20400.0, "maxY": 20400.0})
    with pytest.raises(ValueError):                     # beyond the overview
        oc.find_shift(tray, bounds, UPP, glass, {"minX": 90000.0, "maxX": 94000.0, "minY": 0.0, "maxY": 4000.0})


def test_slides_taken_again_replace_only_their_part_of_the_picture():
    old = np.full((100, 200, 3), 10, np.uint8)          # 10 x 5 mm from (1000, 2000)
    old_bounds = {"minX": 1000.0, "maxX": 11000.0, "minY": 2000.0, "maxY": 7000.0}
    new = np.full((60, 100), 200, np.uint8)             # 5 x 3 mm from (8025, 5000): grey
    new_bounds = {"minX": 8025.0, "maxX": 13025.0, "minY": 5000.0, "maxY": 8000.0}
    area = {"minX": 9025.0, "maxX": 12025.0, "minY": 5000.0, "maxY": 8000.0}
    picture, bounds = oc.merge(old, old_bounds, new, new_bounds, [area], UPP)
    assert bounds["minX"] == pytest.approx(975.0) and bounds["maxX"] >= 13025.0   # the new grid
    assert bounds["minY"] == pytest.approx(2000.0) and bounds["maxY"] == pytest.approx(8000.0)
    assert picture.shape == (120, int(round((bounds["maxX"] - bounds["minX"]) / UPP)), 3)
    px = lambda x, y: picture[int((y - bounds["minY"]) / UPP), int((x - bounds["minX"]) / UPP)]
    assert px(2000, 3000).tolist() == [10, 10, 10]      # old, outside the area
    assert px(8500, 6000).tolist() == [10, 10, 10]      # new picture, but not its area
    assert px(10000, 6000).tolist() == [200, 200, 200]  # the area taken again
    assert px(10000, 7500).tolist() == [200, 200, 200]  # below the old picture
    assert px(2000, 7500).tolist() == [0, 0, 0]         # neither
