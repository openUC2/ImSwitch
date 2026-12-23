"""SLM / DMD display: patterns, the camera->display mapping, the framebuffer packing
and the window protocol framing. No display, no camera."""
import struct
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import HTTPException

from imswitch.imcontrol.model.managers import slm_display
from imswitch.imcontrol.model.managers.SLMManager import (
    SLMManager, calibration_points, fit_frame, make_pattern, spot_centroid)


@pytest.fixture
def slm(tmp_path, monkeypatch):
    from imswitch.imcommon.model import dirtools
    monkeypatch.setattr(dirtools.UserFileDirs, "Root", str(tmp_path))
    info = SimpleNamespace(display="virtual", displayIndex=0, width=200, height=100,
                           settleTimeMs=0, calibrationDetector=None)
    return SLMManager(info, name="TestSLM")


def test_patterns_have_display_shape_and_range():
    for kind in ("blank", "checkerboard", "grating", "disk", "grid"):
        img = make_pattern(kind, 64, 32, value=200, period=8, radius=5)
        assert img.shape == (32, 64) and img.dtype == np.uint8
        assert img.max() <= 200
    assert make_pattern("blank", 8, 8, value=7).min() == 7
    g = make_pattern("grating", 64, 1, period=8, duty=0.5)[0]
    assert g[:4].min() == 255 and g[4:8].max() == 0  # one period = 4 on, 4 off
    with pytest.raises(ValueError):
        make_pattern("nope", 8, 8)


def test_fit_frame_center_keeps_pixels_and_stretch_resizes():
    small = np.full((10, 20), 255, np.uint8)
    centered = fit_frame(small, (40, 20), "center")
    assert centered.shape == (20, 40) and centered[5:15, 10:30].min() == 255
    assert centered[0].max() == 0
    assert fit_frame(small, (40, 20), "stretch").min() == 255
    big = np.arange(50 * 60, dtype=np.uint8).reshape(50, 60)
    assert fit_frame(big, (20, 10), "center").shape == (10, 20)


def test_virtual_show_and_affine_roundtrip(slm):
    seq = slm.show_pattern("disk", cx=50, cy=20, radius=5)
    assert seq == 2 and slm.current.shape == (100, 200)  # init blank was seq 1
    assert slm.current[20, 50] == 255
    # calibration: camera is a scaled, shifted, flipped view of the display
    disp = calibration_points(5, slm.size)
    cam = [(2 * x + 30, -2 * y + 500) for x, y in disp]
    result = slm.compute_affine(cam, disp, (640, 480))
    assert result["calibrated"] and result["calibration"]["residual_px"] < 1e-6
    x, y = slm.camera_to_display(2 * 70 + 30, -2 * 40 + 500)
    assert (round(x), round(y)) == (70, 40)
    cx, cy = slm.display_to_camera(70, 40)
    assert (round(cx), round(cy)) == (170, 420)
    # persisted and reloaded
    again = SLMManager(slm.info, name="TestSLM")
    assert again.affine.to_dict() == slm.affine.to_dict()


def test_camera_mask_lands_at_the_calibrated_display_spot(slm):
    disp = calibration_points(4, slm.size)
    cam = [(2 * x, 2 * y) for x, y in disp]          # camera = 2x display
    slm.compute_affine(cam, disp, (400, 200))
    mask = np.zeros((50, 100), np.uint8)              # mask at 1/4 camera resolution
    # camera (120..128, 40..48) -> display (60..64, 20..24)
    mask[10:12, 30:32] = 255
    frame = slm.camera_mask_to_display(mask, (400, 200), value=200)
    ys, xs = np.nonzero(frame)
    assert frame.max() == 200
    assert 60 <= xs.min() and xs.max() < 64 and 20 <= ys.min() and ys.max() < 24
    inverted = slm.camera_mask_to_display(mask, (400, 200), invert=True)
    assert inverted[22, 62] == 0 and inverted[0, 0] == 255


class Devices(dict):
    """A detectors or positioners manager."""
    def getAllDeviceNames(self):
        return list(self)

    def allowHoming(self, allowed):  # PositionersManager
        self.homing = allowed

    def getCurrentDetectorName(self):
        return next(iter(self))


def test_clicks_and_drawings_on_a_subsampled_stream_count_in_camera_pixels(slm):
    import base64
    from imswitch.imcontrol.controller.controllers.SLMController import (
        SLMAffineRequest, SLMCameraMaskRequest, SLMController)
    from imswitch.imcontrol.model.managers.SLMManager import encode_png
    c = object.__new__(SLMController)  # these calls need no more of an ImSwitch master
    det = SimpleNamespace(name="cam", shape=(1920, 1200))
    c._slm, c._master = slm, SimpleNamespace(detectorsManager=Devices(cam=det))
    c._acq, c._cal, c._play = {}, {}, {}
    slm.camera_size = c._camera_size
    disp = calibration_points(5, slm.size)
    cam = [(1200 - 8 * x, 1000 - 8 * y) for x, y in disp]
    clicks = [((x + 0.5) / 4, (y + 0.5) / 4) for x, y in cam]  # on a 480 x 300 stream
    r = c.computeSLMAffine(SLMAffineRequest(camera_points=clicks, display_points=disp,
                                            image_size=[480, 300]))
    assert r["affine"]["a11"] == pytest.approx(-1 / 8) and r["calibration"]["residual_px"] < 1e-6
    assert r["calibrated"] and r["calibration"]["camera_px"] == [1920, 1200]
    # a drawing on the stream lands where the calibration says, whatever the stream's size
    for w, h in ((480, 300), (960, 600)):
        mask = np.zeros((h, w), np.uint8)
        x, y = (v * w // 1920 for v in cam[1])
        mask[y - 2:y + 3, x - 2:x + 3] = 255
        c.showSLMCameraMask(SLMCameraMaskRequest(
            mask_b64=base64.b64encode(encode_png(mask)).decode()))
        rows, cols = np.nonzero(slm.current)
        assert abs(cols.mean() - disp[1][0]) < 1 and abs(rows.mean() - disp[1][1]) < 1
    # a cropped stream does not show the whole camera image
    with pytest.raises(HTTPException, match="crop"):
        c.computeSLMAffine(SLMAffineRequest(camera_points=clicks, display_points=disp,
                                            image_size=[300, 300]))
    # binning: other camera pixels, the calibration does not count; nor does one from before
    # the camera image was stored, when clicks on the stream could pass as camera pixels
    det.shape = (960, 600)
    assert not slm.calibrated and "1920x1200" in slm.calibration_mismatch()
    det.shape = (1920, 1200)
    assert slm.calibrated
    del slm.calibration["camera_px"]
    assert not slm.calibrated and "older version" in slm.calibration_mismatch()


def test_the_area_of_the_display_that_the_camera_sees_and_where_its_light_arrives(slm):
    import logging
    import cv2
    from imswitch.imcontrol.controller.controllers.SLMController import SLMController
    assert slm.area_on_camera() is None  # not calibrated
    c = object.__new__(SLMController)
    c._slm, c._acq, c._cal, c._play = slm, {}, {}, {}
    c._logger = logging.getLogger("test")
    slm.camera_size = lambda: (300, 240)
    disp = calibration_points(5, slm.size)  # 200 x 100 px, 2 camera px each ...
    slm.compute_affine([(2 * x - 60, 2 * y + 20) for x, y in disp], disp, (300, 240))
    assert slm.area_on_camera() == [32, 0, 184, 96]  # ... x from 30 to 179.5 in view
    # only the middle of it is lit, whatever else the dark image shows
    scene = np.zeros((240, 300), np.float32)
    cv2.circle(scene, (150, 120), 60, 1, -1)  # display (105, 50), radius 30 px

    def snap(timeout):
        seen = cv2.warpAffine(slm.current, cv2.invertAffineTransform(slm.affine.to_matrix()),
                              (300, 240))
        return (seen * scene + 20).astype(np.uint16)
    det = SimpleNamespace(name="cam", shape=(300, 240), setTriggerSource=lambda mode: True,
                          getParameter=lambda name: 10.0, snapSync=snap)
    devices = Devices(cam=det)
    devices.startAcquisition, devices.stopAcquisition = lambda: 1, lambda handle: None
    c._master = SimpleNamespace(detectorsManager=devices)
    x0, y0, x1, y1 = c.measureSLMArea()["area"]
    assert 75 <= x0 < x1 <= 135 and 20 <= y0 < y1 <= 80  # in the circle ...
    assert (x1 - x0) * (y1 - y0) > 0.75 * 2 * 30 ** 2     # ... and nearly its largest square
    assert slm.current.max() == 0 and not c.isSLMInUse()
    scene[:] = 0
    with pytest.raises(HTTPException, match="no lit area"):
        c.measureSLMArea()


def test_spot_centroid_finds_the_spot_and_rejects_noise():
    rng = np.random.default_rng(0)
    dark = rng.normal(100, 2, (120, 160)).astype(np.float32)
    frame = dark.copy()
    yy, xx = np.mgrid[0:120, 0:160]
    frame += 800 * np.exp(-((xx - 100.3) ** 2 + (yy - 40.6) ** 2) / (2 * 3 ** 2))
    x, y, snr = spot_centroid(frame, dark)
    assert abs(x - 100.3) < 0.5 and abs(y - 40.6) < 0.5 and snr > 5
    assert spot_centroid(dark, dark) is None


def test_sequences_roundtrip_on_disk(slm):
    frames = [("a.png", np.full((100, 200), 10, np.uint8)),
              ("b", np.full((100, 200), 20, np.uint8))]
    info = slm.save_sequence("My Seq!", frames)
    assert info["name"] == "My_Seq" and info["count"] == 2 and info["size"] == [200, 100]
    assert [n for n, _ in slm.load_sequence("My_Seq")] == ["a", "b"]
    assert slm.load_sequence("My_Seq")[1][1][0, 0] == 20
    assert [s["name"] for s in slm.list_sequences()] == ["My_Seq"]
    slm.delete_sequence("My_Seq")
    assert slm.list_sequences() == []


def test_framebuffer_packing_rgb565_and_xrgb8888():
    fb = slm_display.FramebufferDisplay.__new__(slm_display.FramebufferDisplay)
    fb.size, fb.bpp, fb.stride = (2, 1), 16, 8          # stride wider than the row
    rows = fb.pack(np.array([[255, 0]], np.uint8))
    assert rows.shape == (1, 8)
    assert struct.unpack("<HH", rows[0, :4].tobytes()) == (0xFFFF, 0)
    fb.bpp, fb.stride = 32, 8
    px = fb.pack(np.array([[[255, 128, 0]]], np.uint8))  # R, G, B -> B, G, R, X
    assert px[0, :4].tolist() == [0, 128, 255, 255]


def test_window_protocol_framing(monkeypatch):
    """The parent writes 'frame W H C SEQ' + bytes and expects 'shown SEQ'."""
    import io
    sent = io.BytesIO()
    wd = slm_display.WindowDisplay.__new__(slm_display.WindowDisplay)
    wd.proc = SimpleNamespace(stdin=sent, poll=lambda: None)
    wd._seq, wd.size = 0, (3, 2)
    wd._lock = __import__("threading").Lock()
    wd._readline = lambda: "shown 1"
    frame = np.arange(6, dtype=np.uint8).reshape(2, 3)
    wd.show(frame)
    assert sent.getvalue() == b"frame 3 2 1 1\n" + frame.tobytes()
    wd._readline = lambda: "error boom"
    with pytest.raises(RuntimeError):
        wd.show(frame)


@pytest.fixture
def dmd_stub():
    """A photondmd server reduced to what NetworkDisplay uses (64x32 display)."""
    import json
    import threading
    import zlib
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    dev = SimpleNamespace(frames=[], posts=[], light={"on": False, "pwm": 50})

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def reply(self, obj, code=200):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def body(self):
            return self.rfile.read(int(self.headers.get("Content-Length") or 0))

        def do_GET(self):
            self.reply({"width": 64, "height": 32, "light": dev.light})

        def do_PUT(self):
            raw = zlib.decompress(self.body())
            if len(raw) != 64 * 32:
                return self.reply({"error": "bad size"}, 400)
            dev.frames.append(np.frombuffer(raw, np.uint8).reshape(32, 64))
            self.reply({"seq": len(dev.frames)})

        def do_POST(self):
            p = json.loads(self.body())
            dev.posts.append((self.path, p))
            if self.path == "/api/light":
                dev.light.update({k: v for k, v in p.items() if v is not None})
                return self.reply(dev.light)
            self.reply({"frames": round(p["ms"] * 60 / 1000), **dev.light})

    server = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    dev.port = server.server_address[1]
    yield dev
    server.shutdown()


def test_network_dmd_frames_light_and_fallback(tmp_path, monkeypatch, dmd_stub):
    from imswitch.imcommon.model import dirtools
    from imswitch.imcontrol.controller.controllers.SLMController import SLMController
    monkeypatch.setattr(dirtools.UserFileDirs, "Root", str(tmp_path))
    info = SimpleNamespace(display="network", host="127.0.0.1", port=dmd_stub.port,
                           displayIndex=0, width=1920, height=1080, settleTimeMs=0,
                           calibrationDetector=None)
    slm = SLMManager(info)
    assert slm.size == (64, 32) and slm.has_light and not slm.error  # the device's size
    slm.show_pattern("disk", cx=10, cy=20, radius=3)
    assert len(dmd_stub.frames) == 2 and dmd_stub.frames[-1][20, 10] == 255  # init blank + disk
    assert slm.light(pwm=200) == {"on": False, "pwm": 200}
    assert slm.expose(100)["frames"] == 6
    assert slm.status()["device"]["light"]["pwm"] == 200
    # a run that images the display switches the light on and restores it
    dmd_stub.posts.clear()
    with SLMController._lit(SimpleNamespace(_slm=slm)):
        assert dmd_stub.light["on"] is True
    assert dmd_stub.posts == [("/api/light", {}), ("/api/light", {"on": True}),
                              ("/api/light", {"on": False})]  # read, on, restore
    slm.close()  # never leaves the light on
    assert dmd_stub.posts[-1] == ("/api/light", {"on": False})
    # unreachable device: virtual fallback, light calls say why
    info.port = 9  # discard port, nothing listens
    gone = SLMManager(info)
    assert gone.error and not gone.has_light and gone.size == (1920, 1080)
    with pytest.raises(RuntimeError, match="not connected"):
        gone.light(on=True)


def test_calibration_counts_only_on_the_display_it_was_made_on(slm):
    import json
    slm.compute_affine([(0, 0), (10, 0), (0, 10)], [(5, 5), (25, 5), (5, 25)], (64, 32))
    assert slm.status()["calibrated"] and slm.status()["calibrationMismatch"] == ""
    # the same file with another display (an HDMI projector before, the DMD now)
    info = SimpleNamespace(display="virtual", displayIndex=0, width=64, height=32,
                           settleTimeMs=0, calibrationDetector=None)
    dmd = SLMManager(info, name="TestSLM")
    st = dmd.status()
    assert not st["calibrated"] and "200x100 virtual" in st["calibrationMismatch"]
    mask = np.zeros((32, 64), np.uint8)
    mask[3, 7] = 1
    out = dmd.camera_mask_to_display(mask, (64, 32))  # not through the old affine: 1:1
    assert out[3, 7] == 255 and np.count_nonzero(out) == 1
    # a file from before the backend was stored: the size alone decides
    path = dmd._affine_path()
    with open(path) as f:
        data = json.load(f)
    del data["display_backend"]
    with open(path, "w") as f:
        json.dump(data, f)
    assert "made on a 200x100 display" in SLMManager(info, name="TestSLM").calibration_mismatch()
    dmd.compute_affine([(0, 0), (10, 0), (0, 10)], [(5, 5), (25, 5), (5, 25)], (64, 32))
    assert dmd.status()["calibrated"]  # calibrated again on this display


def test_network_dmd_light_pulses_inside_each_camera_exposure(tmp_path, monkeypatch, dmd_stub):
    import logging
    from imswitch.imcommon.model import dirtools
    from imswitch.imcontrol.controller.controllers.SLMController import SLMController
    monkeypatch.setattr(dirtools.UserFileDirs, "Root", str(tmp_path))
    info = SimpleNamespace(display="network", host="127.0.0.1", port=dmd_stub.port,
                           displayIndex=0, width=1920, height=1080, settleTimeMs=0,
                           calibrationDetector=None)
    c = object.__new__(SLMController)  # these helpers need no ImSwitch master
    c._slm, c._triggered, c._logger = SLMManager(info), True, logging.getLogger("test")
    exposure = {"ms": 200.0}
    det = SimpleNamespace(getParameter=lambda name: exposure["ms"],
                          snapSync=lambda timeout: np.zeros((4, 4), np.uint8))
    dmd_stub.posts.clear()
    with c._lit(det):
        grab = c._grab_factory(det)
        grab(), grab()
    # 200 ms = 12 video frames at 60 Hz: 3 dark (the camera starts), 7 lit, 2 spare
    assert [p for p in dmd_stub.posts if p[0] == "/api/expose"] == \
        [("/api/expose", {"ms": pytest.approx(7000 / 60), "dark_frames": 3})] * 2
    assert [p for p in dmd_stub.posts if p[0] == "/api/light"] == [("/api/light", {})]  # read
    # too short an exposure for a pulse: the light is on for the run, then off again
    exposure["ms"] = 50.0
    with c._lit(det):
        assert c._pulse is None and dmd_stub.light["on"] is True
    assert dmd_stub.light["on"] is False


@pytest.fixture
def printer(tmp_path, monkeypatch, dmd_stub):
    """A DMDPrintController on the 64 x 32 px stub, its stage at Z 100 and the moves made."""
    import logging
    import threading
    from imswitch.imcommon.model import dirtools
    from imswitch.imcontrol.controller.controllers.DMDPrintController import DMDPrintController
    monkeypatch.setattr(dirtools.UserFileDirs, "Root", str(tmp_path))
    info = SimpleNamespace(display="network", host="127.0.0.1", port=dmd_stub.port,
                           displayIndex=0, width=1920, height=1080, settleTimeMs=0,
                           calibrationDetector=None)
    stage = SimpleNamespace(axes=["X", "Y", "Z"], pos={"X": 0.0, "Y": 0.0, "Z": 100.0},
                            getTravelLimitsUser=lambda: {}, checkTravelLimits=lambda t: None)
    stage.getPosition = lambda: dict(stage.pos)
    c = object.__new__(DMDPrintController)  # no ImSwitch master needed
    c.moves = []

    def move(value, axis, is_absolute, is_blocking, speed=None):
        c.moves.append((axis, value))
        stage.pos[axis] = value
    stage.move = move
    c._slm, c._logger = SLMManager(info), logging.getLogger("test")
    c._master = SimpleNamespace(positionersManager=Devices(Stage=stage))
    c._stop, c._pause, c._thread = threading.Event(), threading.Event(), None
    c._state, c._plan = {"running": False}, None
    return c


def test_dmd_print_steps_z_exposes_every_layer_pauses_and_stops(printer, dmd_stub):
    import time
    from imswitch.imcontrol._test.unit.test_dmd_print import binary_stl, box
    from imswitch.imcontrol.controller.controllers.DMDPrintController import DMDPrintRequest
    c, moves = printer, printer.moves
    stage = c._master.positionersManager["Stage"]
    c._slm.save_model("cube", binary_stl(box(0, 0.02, 0, 0.02, 0, 0.003)))  # 20x20x3 µm in mm
    req = DMDPrintRequest(model="cube", pixelSizeUm=1.0, layerUm=1.0, zDirection=-1,
                          exposureMs=50, baseLayers=1, baseExposureMs=100, waitMs=0)
    plan = c.planPrint(req)
    assert plan["layers"] == 3 and (plan["z_start"], plan["z_end"]) == (100, 98)
    assert plan["size_px"] == pytest.approx([20, 20]) and plan["um_per_px"] == pytest.approx(1)
    # 64 x 32 px at 1 µm/px, centred on the DMD: 16 px of room up and down for a 20 px part
    assert plan["size_um"] == pytest.approx([20, 20, 3])
    assert plan["fits"] and plan["fit_scale"] == pytest.approx(1.6 * 0.9)
    # turned on its side it is 20 µm high; moved, it is cut (the fit stays the centred one)
    side = c.planPrint(req.model_copy(update={"tiltXDeg": 90.0}))
    assert side["size_um"] == pytest.approx([20, 3, 20]) and side["layers"] == 20
    moved = c.planPrint(req.model_copy(update={"offsetXUm": 10.0, "offsetYUm": 8.0}))
    assert not moved["fits"] and "cut" in moved["warnings"][0]
    assert moved["fit_scale"] == pytest.approx(1.6 * 0.9)
    rows, cols = np.nonzero(c._layer_frame(c._plan, 0))
    assert (cols.min(), cols.max()) == (32, 51)  # 10 px right of the DMD's centre (31.5)
    assert (rows.min(), rows.max()) == (0, 17)   # 8 px up: the top 2 rows are cut
    away = c.planPrint(req.model_copy(update={"offsetXUm": 500.0}))
    assert "outside" in away["warnings"][0]
    c.planPrint(req)
    field = c.getPrintField(pixelSizeUm=1.0)
    assert np.allclose(field["dmd_um"], [[-32, 16], [32, 16], [32, -16], [-32, -16]])
    assert field["camera_um"] is None and field["display_to_camera"] is None  # uncalibrated
    assert "Calibrate" in c.getPrintField()["error"]
    # calibrated: a camera of 2 µm px sees the DMD turned by 180°, 1.5 camera px per DMD px;
    # 0 is still the DMD's centre, here left of and above the middle of the camera image
    c._master.detectorsManager = Devices(cam=SimpleNamespace(name="cam", shape=(160, 100),
                                                             pixelSizeUm=[1, 2.0, 2.0]))
    dmd_pts = np.array([(0, 0), (60, 0), (0, 30)], float)
    c._slm.compute_affine((100, 60) - 1.5 * dmd_pts, dmd_pts, (160, 100))
    field = c.getPrintField()
    assert field["um_per_px"] == pytest.approx(3) and not field["error"]
    assert np.allclose(field["dmd_um"], [[96, -48], [-96, -48], [-96, 48], [96, 48]])
    cam_um = np.array(field["camera_um"])
    assert np.allclose(np.ptp(cam_um, axis=0), (320, 200))  # 160 x 100 px of 2 µm
    assert np.allclose(cam_um.mean(axis=0), (2 * (79.5 - 52.75), -2 * (49.5 - 36.75)))
    c.planPrint(req.model_copy(update={"pixelSizeUm": 0, "offsetYUm": 30.0}))
    rows, _ = np.nonzero(c._layer_frame(c._plan, 0))
    assert rows.mean() > 15.5  # up on the camera is down on this DMD
    c._slm.reset_affine()
    c.planPrint(req)
    dmd_stub.posts.clear()
    c.startPrint(req)
    c._thread.join(5)
    st = c.getPrintStatus()
    assert st["done"] == 3 and not st["error"] and not st["running"]
    assert moves == [("Z", 100), ("Z", 99), ("Z", 98)]  # layer i at z0 - i * dz
    assert [p["ms"] for path, p in dmd_stub.posts if path == "/api/expose"] == [100, 50, 50]
    assert dmd_stub.posts[-1] == ("/api/light", {"on": False})  # ends dark
    assert [np.count_nonzero(f) for f in dmd_stub.frames[-4:]] == [400, 400, 400, 0]
    # paused after the first layer, X moved meanwhile: resume puts it back first
    moves.clear()
    first = stage.move
    stage.move = lambda value, axis, **kw: (first(value, axis, **kw),
                                           len(moves) == 1 and c.pausePrint())
    c.startPrint(req)
    while not c.getPrintStatus().get("paused"):
        time.sleep(0.01)
    assert c.isPrintRunning() and not c.isPrintDrivingStage()  # manual moves allowed now
    assert c.getPrintStatus()["plan"]["layers"] == 3  # a page opened now shows the print
    with pytest.raises(HTTPException) as refused:  # its layers stay on show
        c.planPrint(req)
    assert refused.value.status_code == 409
    stage.pos["X"] = 50.0
    c.resumePrint()
    c._thread.join(5)
    assert moves[1] == ("X", 0.0) and c.getPrintStatus()["done"] == 3
    # stop during an exposure: the light goes off at once
    stage.move = first
    c.startPrint(req.model_copy(update={"baseExposureMs": 5000}))
    while not any(path == "/api/expose" and sent["ms"] == 5000 for path, sent in dmd_stub.posts):
        time.sleep(0.01)
    dmd_stub.posts.clear()
    c.stopPrint()
    assert dmd_stub.posts[0] == ("/api/light", {"on": False})
    c._thread.join(5)
    assert c.getPrintStatus()["stopped"] and c.getPrintStatus()["done"] == 0
    # when it has ended, Z goes back to the zero layer if wanted
    moves.clear()
    c.startPrint(req.model_copy(update={"returnZ": True, "zStartUm": 100}))
    c._thread.join(5)
    assert moves == [("Z", 100), ("Z", 99), ("Z", 98), ("Z", 100)]
    # a display without a light of its own (HDMI) is the light: black whenever Z moves
    c._slm = SLMManager(SimpleNamespace(display="virtual", displayIndex=0, width=64, height=32,
                                        settleTimeMs=0, calibrationDetector=None))
    c._slm.show_pattern("blank", value=255)  # left on by the user before the print
    lit = []
    stage.move = lambda value, axis, **kw: (lit.append(np.count_nonzero(c._slm.current)),
                                           first(value, axis, **kw))
    c.startPrint(req)
    c._thread.join(5)
    assert c.getPrintStatus()["done"] == 3 and lit == [0, 0, 0]
    assert np.count_nonzero(c._slm.current) == 0


def test_dmd_print_in_tiles_moves_the_stage_and_prints_only_the_active_area(printer, dmd_stub):
    from imswitch.imcontrol._test.unit.test_dmd_print import binary_stl, box
    from imswitch.imcontrol.controller.controllers.DMDPrintController import DMDPrintRequest
    c, moves = printer, printer.moves
    stage = c._master.positionersManager["Stage"]
    stage.pos.update(X=1000.0, Y=500.0)
    # 300 x 60 x 3 µm with a tower of another 3 µm on its right end
    c._slm.save_model("bar", binary_stl(np.concatenate(
        [box(0, 0.3, 0, 0.06, 0, 0.003), box(0.24, 0.3, 0, 0.06, 0.003, 0.006)])))
    req = DMDPrintRequest(model="bar", layerUm=1.0, exposureMs=20, waitMs=0, tiles=True,
                          overlapUm=30, returnZ=True)
    # a camera of 2 µm px sees the DMD turned by 180°, 1.5 camera px per DMD px: 3 µm each
    c._master.detectorsManager = Devices(cam=SimpleNamespace(name="cam", shape=(160, 100),
                                                             pixelSizeUm=[1, 2.0, 2.0]))
    dmd_pts = np.array([(0, 0), (60, 0), (0, 30)], float)
    c._slm.compute_affine((100, 60) - 1.5 * dmd_pts, dmd_pts, (160, 100))
    # 100 px on 64: without a calibrated stage it is cut, and that is said
    plan = c.planPrint(req)
    assert not plan["fits"] and plan["tiles"] == [(0, 0)]
    assert "Pixel Calibration" in plan["warnings"][0] and "cut" in plan["warnings"][1]
    # the stage's calibration: X flipped (the camera image then is, too) and slightly turned
    stage_um = {"success": True, "affineMatrix": [[-2.0, 0.1, 0], [0.1, 2.0, 0]]}
    c._master.getController = lambda name: SimpleNamespace(
        getCalibrationData=lambda detectorName: stage_um) if name == "PixelCalibration" else None
    plan = c.planPrint(req)
    assert plan["fits"] and not plan["warnings"] and plan["layers"] == 6
    assert plan["tiles"] == [(-27, 0), (27, 0)]           # 64 px each, 10 px in common
    assert plan["canvas"] == [-27, 0, 118, 32]            # a layer's picture shows both
    assert np.allclose(np.array(plan["tiles_um"]).reshape(-1, 2).min(axis=0), (-177, -48))
    # 27 px to the left on the DMD is 40.5 px to the right on the camera: 81 µm. To bring that
    # to the DMD the stage goes where it goes on a double-click there in the live view
    left, right = (1081, 495.95), (919, 504.05)
    c.startPrint(req)
    c._thread.join(5)
    st = c.getPrintStatus()
    assert not st["error"] and (st["done"], st["total"], st["tile"]) == (12, 12, 1)
    z = [("Z", v) for v in range(100, 106)]
    xy = [[("X", pytest.approx(x)), ("Y", pytest.approx(y))] for x, y in (left, right)]
    back = [("Z", 100), ("X", 1000), ("Y", 500)]
    # +x (the tower) is to the left on this DMD; the other tile has nothing in its top layers
    assert moves == [z[0], *xy[0], *z, z[0], *xy[1], *z[:3], *back]
    assert [np.count_nonzero(f) for f in dmd_stub.frames[-10:]] == \
        [55 * 20] * 3 + [20 * 20] * 3 + [55 * 20] * 3 + [0]
    # only the active area prints: smaller tiles, and black around them
    area = [8, 4, 48, 28]
    plan = c.planPrint(req.model_copy(update={"area": area}))
    assert plan["area"] == area and len(plan["tiles"]) == 3
    frame = c._layer_frame(c._plan, 0, plan["tiles"][1])
    assert np.count_nonzero(frame) == np.count_nonzero(frame[4:28, 8:48]) == 40 * 20
    # all of it beyond the travel range: refused before anything moves
    def limit(targets):
        if targets.get("X", 0) > 1050:
            raise ValueError("X leaves the travel range")
    stage.checkTravelLimits = limit
    moves.clear()
    with pytest.raises(HTTPException, match="travel range"):
        c.startPrint(req)
    assert not moves and not c.isPrintRunning()


@pytest.fixture
def vat(printer):
    """The printer over a vat: a film just above Z 0 (the zero layer), the way up is Z −. Z has
    steps of 0.25 µm, moves 100 times as fast as it is told and reads where it is on its way.
    ``events``: Z moves, waits and exposures in their order."""
    import time
    from imswitch.imcontrol._test.unit.test_dmd_print import binary_stl, box
    from imswitch.imcontrol.controller.controllers.DMDPrintController import DMDPrintRequest
    c = printer
    stage = c._master.positionersManager["Stage"]
    stage.stepSizes, stage.maxSpeed = {"Z": 0.25}, {"Z": 10000}
    stage.zTowardSampleKnown, stage.zTowardSign = True, 1
    stage.limits = {"Z": {"enabled": True, "min": -3000.0, "max": 200.0}}
    stage.getTravelLimitsUser = lambda: stage.limits
    c.events, c.heights, c.speeds = [], [], []
    way = {"from": -20.0, "to": -20.0, "t0": 0.0, "um_s": 1.0}

    def z_now():
        gone = (time.time() - way["t0"]) * way["um_s"]
        d = way["to"] - way["from"]
        return way["to"] if gone >= abs(d) else way["from"] + np.sign(d) * gone

    def get_position():
        z = z_now()
        c.heights.append(z)
        return {**stage.pos, "Z": z}

    def move(value, axis, is_absolute, is_blocking, speed=None):
        c.events.append((axis, value))
        if axis != "Z":
            stage.pos[axis] = value
            return
        c.speeds.append(speed)
        way.update({"from": z_now(), "to": value, "t0": time.time(), "um_s": 100 * speed * 0.25})
    stage.move, stage.getPosition = move, get_position
    stage.forceStop = lambda axis: way.update({"from": z_now(), "to": z_now()})
    wait, expose, z_to = c._wait, c._expose, c._z_to
    c._z_to = lambda stage, axis, z, um_s, way: z_to(stage, axis, z, um_s, way / 100)
    c._wait = lambda ms: (c.events.append(("wait", ms)), wait(min(ms, 10)))
    c._expose = lambda frame, ms, i: (c.events.append(("expose", ms)), expose(frame, ms, i))
    c._slm.save_model("cube", binary_stl(box(0, 0.02, 0, 0.02, 0, 0.15)))  # 150 µm high
    c.req = DMDPrintRequest(model="cube", pixelSizeUm=1.0, layerUm=50, zStartUm=0, zDirection=-1,
                            exposureMs=20, baseLayers=1, baseExposureMs=40, waitMs=2000, lift=True)
    return c


def test_vat_print_lifts_between_layers_and_never_returns_to_the_film(vat, dmd_stub):
    c = vat
    plan = c.planPrint(c.req)
    # the zero layer stays what was asked for: the app starts the print with it
    assert (plan["z_start"], plan["z_first"], plan["z_end"], plan["z_top"]) == (0, -50, -150, -3000)
    assert not plan["warnings"]
    # slowly (20 µm/s) only while the coverslip is less than 200 µm over the film
    assert plan["time_s"] == pytest.approx({
        "approaching": (150 + 100 + 50) / 20, "lowering": (800 + 850 + 900) / 1000,
        "waiting": 15 + 2 + 2, "exposing": 0.08, "resting": 1.5,
        "lifting": (980 + 3 * 1000 + 1850) / 500, "other": 3})
    assert plan["estimated_s"] == pytest.approx(sum(plan["time_s"].values()))
    c.startPrint(c.req)
    c._thread.join(20)
    st = c.getPrintStatus()
    assert not st["error"] and not st["running"] and (st["done"], st["z"]) == (3, -3000)

    def layer(z, wait, ms):
        return [("Z", -200), ("Z", z), ("wait", wait), ("expose", ms), ("wait", 500),
                ("Z", z - 1000)]
    assert c.events == [("Z", -1000), *layer(-50, 15000, 40), *layer(-100, 2000, 20),
                        *layer(-150, 2000, 20), ("Z", -3000)]
    assert c.speeds[:4] == [2000, 4000, 80, 2000]  # 500, 1000, 20, 500 µm/s in steps of 0.25 µm
    z = c.heights[c.heights.index(-1000.0):]  # all readings after the first lift
    assert max(z) == -50  # never lower than the first layer
    assert not c._master.positionersManager.homing  # locked: the vat is in
    assert dmd_stub.posts[-1] == ("/api/light", {"on": False})
    with pytest.raises(HTTPException, match="stopped or failed"):
        c.liftPart()  # it hangs high already
    # no room up: as far as the limit, but the last lift is never shortened
    c._master.positionersManager["Stage"].limits["Z"]["min"] = -1100.0
    plan = c.planPrint(c.req)
    assert plan["z_top"] == -1150 and "start is refused" in plan["warnings"][0]


def test_vat_print_pauses_lifted_and_comes_back_from_above(vat):
    import time
    c = vat
    stage = c._master.positionersManager["Stage"]
    first = stage.move
    stage.move = lambda value, axis, **kw: (first(value, axis, **kw),
                                           value == -50 and c.pausePrint())
    c.startPrint(c.req)
    while not c.getPrintStatus().get("paused"):
        time.sleep(0.01)
    assert stage.getPosition()["Z"] == -1050 and not c.isPrintDrivingStage()
    first(-60, "Z", is_absolute=True, is_blocking=False, speed=80000)  # by hand, near the film
    stage.pos["X"] = 50.0
    time.sleep(0.05)
    c.events.clear()
    c.resumePrint()
    c._thread.join(20)
    assert c.events[:4] == [("Z", -1050), ("X", 0.0), ("Z", -200), ("Z", -100)]
    assert c.getPrintStatus()["done"] == 3


def test_vat_print_stops_on_the_way_down_and_lifts_the_part(vat, monkeypatch):
    import time
    from imswitch.imcontrol.controller.controllers import DMDPrintController as module
    c = vat
    stage = c._master.positionersManager["Stage"]
    c.startPrint(c.req.model_copy(update={"approachSpeedUmS": 1.0}))  # 1.5 s for the last stretch
    while ("Z", -50) not in c.events:
        time.sleep(0.01)
    with pytest.raises(HTTPException, match="stopped or failed"):
        c.liftPart()
    time.sleep(0.2)
    c.stopPrint()
    c._thread.join(5)
    z = stage.getPosition()["Z"]
    time.sleep(0.1)
    assert -200 < z < -60 and stage.getPosition()["Z"] == z  # halted, not at the layer
    assert c.getPrintStatus()["stopped"] and c.getPrintStatus()["done"] == 0
    c.liftPart()
    assert stage.getPosition()["Z"] == pytest.approx(z - 1000) and c.speeds[-1] == 2000
    assert not c.isPrintDrivingStage()
    # Z that does not arrive (a tripped sensor, lost steps): the print ends with an error
    monkeypatch.setattr(module, "STANDSTILL_S", 0.1)
    stuck, c.events[:] = stage.move, []
    stage.move = lambda value, axis, **kw: None if value == -50 else stuck(value, axis, **kw)
    c.startPrint(c.req.model_copy(update={"approachSpeedUmS": 500.0}))
    c._thread.join(20)
    assert "did not arrive: it reads -200.0" in c.getPrintStatus()["error"]
    assert not any(e[0] == "expose" for e in c.events)


def test_vat_print_refuses_what_would_press_the_part_through_the_film(vat):
    c = vat
    stage = c._master.positionersManager["Stage"]
    for patch in ({"returnZ": True}, {"tiles": True}):
        with pytest.raises(HTTPException, match="through the film"):
            c.planPrint(c.req.model_copy(update=patch))
    down = c.req.model_copy(update={"zDirection": 1, "zStartUm": -1500})  # towards the objective
    assert "zTowardSample" in c.planPrint(down)["warnings"][0]
    with pytest.raises(HTTPException, match="towards the objective"):
        c.startPrint(down)
    assert not c.events and not c.isPrintRunning()


def test_vat_print_needs_no_z_limits_it_runs_between_the_zero_layer_and_home(vat):
    c = vat
    stage = c._master.positionersManager["Stage"]
    stage.limits = {"Z": {"enabled": False, "min": None, "max": None}}  # as on a new FRAME
    stage.homeParams = {"Z": {"enabled": True, "direction": -1}}
    stage.stageOffsetPositions = {"Z": 30.0}  # home (motor 0) is at -30
    req = c.req.model_copy(update={"zStartUm": 4000})
    plan = c.planPrint(req)
    assert (plan["z_first"], plan["z_top"], plan["warnings"]) == (3950, -30, [])
    c.startPrint(req)
    c._thread.join(20)
    assert c.getPrintStatus()["done"] == 3 and not c.getPrintStatus()["error"]
    z = [v for axis, v in c.events if axis == "Z"]
    assert max(z) == 3950 and min(z) == z[-1] == -30
    # no room for the last lift: said, not refused (Z may not have been homed)
    for z_start, z_top in ((1000, -150), (-500, -5650)):
        plan = c.planPrint(c.req.model_copy(update={"zStartUm": z_start}))
        assert plan["z_top"] == z_top
        assert "past home (-30 µm)" in plan["warnings"][0] and "refused" not in plan["warnings"][0]
    # homing that goes towards the film is no end for the lift
    stage.homeParams["Z"]["direction"] = 1
    plan = c.planPrint(req)
    assert (plan["z_top"], plan["warnings"]) == (-1150, [])


def test_vat_test_squares_stay_at_one_height_with_one_lift_at_the_end(vat):
    c = vat
    req = c.req.model_copy(update={"testGapUm": 50.0, "baseLayers": 0, "layerUm": 37.5})
    plan = c.planPrint(req)
    assert plan["layers"] == 4 and (plan["z_first"], plan["z_end"], plan["z_top"]) == (-50, -50, -3000)
    c.startPrint(req)
    while not any(e[0] == "expose" for e in c.events):
        pass
    with pytest.raises(HTTPException, match="stick to the film"):
        c.pausePrint()
    c._thread.join(20)
    assert c.getPrintStatus()["done"] == 4 and not c.getPrintStatus()["error"]
    assert [e for e in c.events if e[0] == "Z"] == [("Z", v) for v in (-1000, -200, -50, -3000)]
    assert [e[1] for e in c.events if e[0] == "wait"] == [15000, 500]
    assert [e for e in c.events if e[0] == "expose"] == [("expose", 20)] * 4


def test_vat_print_says_what_happens_right_now(vat):
    """The live picture in the app: the steps of the layer, which one runs and since when."""
    import time
    c = vat
    c.startPrint(c.req.model_copy(update={"baseExposureMs": 400}))
    while c.getPrintStatus().get("phase") != "exposing":
        time.sleep(0.005)
    time.sleep(0.1)
    st = c.getPrintStatus()
    assert [s["phase"] for s in st["steps"]] == ["lowering", "approaching", "waiting", "exposing",
                                                 "resting", "lifting"]
    assert st["step"] == 3 and 0.1 <= st["step_s"] < 0.4 and st["steps"][3]["s"] == 0.4
    # heights of the coverslip over the zero layer: 200 µm down to 50, slowly
    assert [st["steps"][1][k] for k in ("from_um", "to_um", "s")] == [200, 50, 7.5]
    c.stopPrint()
    c._thread.join(5)
    # no answer mixes two layers: the app would draw one too many, or look for a step too far
    c.startPrint(c.req)
    while (now := c.getPrintStatus())["running"]:
        lit = [s["to_um"] for s in now["steps"] if s["phase"] == "exposing"]
        assert not lit or (lit == [50 * (now["layer"] + 1)] and now["step"] < len(now["steps"]))
    assert now["done"] == 3 and not now["error"]
    # the app plays a planned layer, too: from where the lift before it ended
    c.planPrint(c.req)
    steps = c.getPrintSteps(2)
    assert [s["phase"] for s in steps] == [s["phase"] for s in st["steps"]]
    assert (steps[0]["from_um"], steps[1]["to_um"], steps[-1]["to_um"]) == (1100, 150, 1150)
    with pytest.raises(HTTPException, match="layer 3 of 3"):
        c.getPrintSteps(3)
    # a tall part: once the coverslip is 200 µm high, down in one go
    steps = c._layer_steps({**c._plan, "over_um": [50, 100, 250]}, 2)
    assert [(s["phase"], s["from_um"], s["to_um"]) for s in steps[:2]] == [
        ("lowering", 1100, 250), ("waiting", 250, 250)]


def test_vat_plan_warns_when_the_first_layer_cannot_reach_the_glass(vat):
    c = vat
    plan = c.planPrint(c.req.model_copy(update={"layerUm": 10, "baseWaitMs": 1500, "waitMs": 2000,
                                                "exposureMs": 500, "baseExposureMs": 100}))
    flow, light = plan["warnings"]
    assert "for layer 1 the glass is 10 µm over the film" in flow and "33 min" in flow
    assert "the wait is 1.5 s" in flow and "raft" in flow
    assert "base layers get less light (100 ms) than the others (500 ms)" in light
    raft = c.planPrint(c.req.model_copy(update={"layerUm": 10, "raftLayers": 2}))
    assert not raft["warnings"]


def test_a_raft_holds_the_part_on_the_glass(vat):
    c = vat
    # the 20 µm wide, 150 µm high part on two raft layers of 100 µm, 5 µm wider all around
    req = c.req.model_copy(update={"raftLayers": 2, "raftUm": 100, "raftMarginUm": 5,
                                   "baseLayers": 0})
    plan = c.planPrint(req)
    assert (plan["layers"], plan["raft_layers"], plan["height_um"]) == (5, 2, 350)
    assert c._plan["heights"] == [-100, -200, -250, -300, -350]
    assert c._plan["exposures_ms"] == [40, 40, 20, 20, 20]      # the raft gets the base exposure
    assert c._plan["waits_ms"] == [15000, 15000, 2000, 2000, 2000]
    raft, part = c._layer_frame(c._plan, 0), c._layer_frame(c._plan, 2)
    # 30 x 30 px with round corners: 10 px of the 5 x 5 at each lie further than 5 px away
    assert np.count_nonzero(part) == 400 and np.count_nonzero(raft) == 900 - 4 * 10
    assert (raft[part > 0] == 255).all()
    # on a glass slide without a vat: below the part, which begins 200 µm higher
    glass = c.planPrint(req.model_copy(update={"lift": False}))
    assert glass["layers"] == 5 and c._plan["heights"] == [0, -100, -200, -250, -300]
    # the test squares need every layer as it is
    assert c.planPrint(req.model_copy(update={"testGapUm": 50}))["layers"] == 3


def test_what_was_measured_on_prints_corrects_size_and_height(vat):
    c = vat
    assert c.getPrintCalibration()["z"] == 1
    # parts came out 10 % too wide in x; the stage counts 100 µm where it moves 50
    from imswitch.imcontrol.controller.controllers.DMDPrintController import DMDPrintCalibration
    stored = c.setPrintCalibration(DMDPrintCalibration(x=1.1, z=0.5, depthUm=120, startMs=30))
    assert stored == c.getPrintCalibration() and stored["depthUm"] == 120
    plan = c.planPrint(c.req)
    assert plan["size_um"] == pytest.approx([20, 20, 150])          # what it will measure
    assert plan["size_px"] == pytest.approx([20 / 1.1, 20])         # what is shown for it
    assert (plan["z_scale"], plan["z_first"], plan["z_end"]) == (0.5, -100, -300)
    assert plan["z_top"] == -3000                                   # the limit, in stage µm
    c.startPrint(c.req)
    c._thread.join(20)
    assert not c.getPrintStatus()["error"] and c.getPrintStatus()["done"] == 3
    assert c.events[:3] == [("Z", -2000), ("Z", -400), ("Z", -100)]
    assert c.speeds[:4] == [4000, 8000, 160, 4000]                  # twice as fast for the stage
    # a part stretched in one direction only; it still fits as a whole
    plan = c.planPrint(c.req.model_copy(update={"stretch": [1.0, 0.5, 2.0], "zScale": 1.0}))
    assert plan["size_um"] == pytest.approx([20, 10, 300]) and plan["layers"] == 6
    assert plan["z_scale"] == 1 and plan["fit_scale"] == pytest.approx(3.2 * 0.9)
    # a damaged file is no reason not to print
    with open(c._slm._print_calibration_path(), "w") as f:
        f.write('{"z": 90}')
    assert c.getPrintCalibration()["z"] == 1


def test_the_light_goes_off_when_the_print_app_opens(printer, dmd_stub):
    c = printer
    dmd_stub.posts.clear()
    assert c.darkenPrinter()["dark"] and dmd_stub.posts == [("/api/light", {"on": False})]
    # not while something uses the display
    dmd_stub.posts.clear()
    c._state["running"] = True
    assert not c.darkenPrinter()["dark"] and not dmd_stub.posts
    c._state["running"] = False
    c._master.getController = lambda name: SimpleNamespace(isSLMInUse=lambda: name == "SLM")
    assert not c.darkenPrinter()["dark"] and not dmd_stub.posts
    # the user must know when the light may still be on
    c._master.getController = lambda name: None
    c._slm.light = lambda on: (_ for _ in ()).throw(RuntimeError("no answer from the DMD"))
    with pytest.raises(HTTPException, match="could not be switched off: no answer"):
        c.darkenPrinter()
