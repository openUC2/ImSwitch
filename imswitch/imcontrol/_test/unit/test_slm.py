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
    result = slm.compute_affine(cam, disp)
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
    slm.compute_affine(cam, disp)
    mask = np.zeros((50, 100), np.uint8)              # mask at 1/4 camera resolution
    # camera (120..128, 40..48) -> display (60..64, 20..24)
    mask[10:12, 30:32] = 255
    frame = slm.camera_mask_to_display(mask, (400, 200), value=200)
    ys, xs = np.nonzero(frame)
    assert frame.max() == 200
    assert 60 <= xs.min() and xs.max() < 64 and 20 <= ys.min() and ys.max() < 24
    inverted = slm.camera_mask_to_display(mask, (400, 200), invert=True)
    assert inverted[22, 62] == 0 and inverted[0, 0] == 255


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
    slm.compute_affine([(0, 0), (10, 0), (0, 10)], [(5, 5), (25, 5), (5, 25)])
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
    dmd.compute_affine([(0, 0), (10, 0), (0, 10)], [(5, 5), (25, 5), (5, 25)])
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


def test_dmd_print_steps_z_exposes_every_layer_pauses_and_stops(tmp_path, monkeypatch,
                                                                dmd_stub):
    import logging
    import threading
    import time
    from imswitch.imcommon.model import dirtools
    from imswitch.imcontrol._test.unit.test_dmd_print import binary_stl, box
    from imswitch.imcontrol.controller.controllers.DMDPrintController import (
        DMDPrintController, DMDPrintRequest)
    monkeypatch.setattr(dirtools.UserFileDirs, "Root", str(tmp_path))
    info = SimpleNamespace(display="network", host="127.0.0.1", port=dmd_stub.port,
                           displayIndex=0, width=1920, height=1080, settleTimeMs=0,
                           calibrationDetector=None)
    moves = []
    stage = SimpleNamespace(axes=["X", "Y", "Z"], pos={"X": 0.0, "Y": 0.0, "Z": 100.0},
                            getTravelLimitsUser=lambda: {}, checkTravelLimits=lambda t: None)
    stage.getPosition = lambda: dict(stage.pos)

    def move(value, axis, is_absolute, is_blocking):
        moves.append((axis, value))
        stage.pos[axis] = value
    stage.move = move

    class Positioners(dict):
        def getAllDeviceNames(self):
            return list(self)
    c = object.__new__(DMDPrintController)  # no ImSwitch master needed
    c._slm, c._logger = SLMManager(info), logging.getLogger("test")
    c._master = SimpleNamespace(positionersManager=Positioners(Stage=stage))
    c._stop, c._pause, c._thread = threading.Event(), threading.Event(), None
    c._state, c._plan = {"running": False}, None
    c._slm.save_model("cube", binary_stl(box(0, 0.02, 0, 0.02, 0, 0.003)))  # 20x20x3 µm in mm
    req = DMDPrintRequest(model="cube", pixelSizeUm=1.0, layerUm=1.0, zDirection=-1,
                          exposureMs=50, baseLayers=1, baseExposureMs=100, waitMs=0)
    plan = c.planPrint(req)
    assert plan["layers"] == 3 and (plan["z_start"], plan["z_end"]) == (100, 98)
    assert plan["size_px"] == pytest.approx([20, 20]) and plan["um_per_px"] == pytest.approx(1)
    # 64 x 32 px at 1 µm/px, centred on the DMD: 16 px of room up and down for a 20 px part
    assert plan["size_um"] == pytest.approx([20, 20, 3])
    assert plan["field_fill"] == pytest.approx(10 / 16)
    assert plan["fit_scale"] == pytest.approx(1.6 * 0.9)
    field = c.getPrintField(pixelSizeUm=1.0)
    assert np.allclose(field["dmd_um"], [[-32, 16], [32, 16], [32, -16], [-32, -16]])
    assert field["camera_um"] is None and field["display_to_camera"] is None  # uncalibrated
    assert "Calibrate" in c.getPrintField()["error"]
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
    while c.getPrintStatus().get("phase") != "exposing":
        time.sleep(0.01)
    dmd_stub.posts.clear()
    c.stopPrint()
    assert dmd_stub.posts[0] == ("/api/light", {"on": False})
    c._thread.join(5)
    assert c.getPrintStatus()["stopped"] and c.getPrintStatus()["done"] == 0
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
