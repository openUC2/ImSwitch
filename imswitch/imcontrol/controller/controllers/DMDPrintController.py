"""Micro 3D printing with the DMD (projection micro-stereolithography): an STL model is
sliced into layers (``model/dmd_print.py``) and each layer is exposed through the objective
while Z steps by the layer thickness, an inverse z-stack. The "DMD 3D Print" app drives it.

It uses the display of the SLM app (``SLMManager``: frames, the DMD light, the
camera->display affine, the model store) and is created with it whenever "SLM" is in
``availableWidgets``. Frames: sample µm around the point where the model's centre goes
(x right, y up as the camera shows it), display px (pixel centres at integers), stage Z in
the user frame (µm). A print moves Z and switches the (UV) light: on hardware ask first.
"""
import base64
import threading
import time
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
from fastapi import HTTPException, Response
from pydantic import BaseModel, Field

from imswitch.imcommon.model import APIExport, initLogger
from imswitch.imcontrol.model.dmd_print import layer_heights, model_to_px, slice_layer
from imswitch.imcontrol.model.managers.SLMManager import encode_png, fit_frame
from ..basecontrollers import ImConWidgetController
from ..busy import busy_reasons

FIT_MARGIN = 0.9  # the suggested scale leaves a tenth of the field free


class DMDPrintModelUpload(BaseModel):
    name: str = Field(description="Model name; kept as <name>.stl")
    data_b64: str = Field(description="STL file (binary or ASCII) as base64")


class DMDPrintRequest(BaseModel):
    """A DMD print: layer i (0 = the base) is exposed with Z at
    zStartUm + zDirection * i * layerUm (stage user frame, µm)."""
    model: str = Field("", description="Uploaded STL (uploadPrintModel)")
    sequence: str = Field("", description="Or layers sliced elsewhere: an SLM sequence, one "
                                          "frame per layer, shown as it is")
    unitUm: float = Field(1000.0, gt=0, description="µm per STL unit: 1000 = mm, 1 = µm")
    scale: float = Field(1.0, gt=0)
    rotationDeg: float = Field(0.0, description="Counter-clockwise seen from above")
    mirror: bool = Field(False, description="Mirror the model in x")
    centerX: Optional[float] = Field(None, description="Camera px for the model's centre "
                                                       "(None = image centre)")
    centerY: Optional[float] = None
    pixelSizeUm: float = Field(0.0, ge=0, description="µm per DMD pixel in the sample plane, "
                               "model centred on the DMD; 0 = from the camera calibration")
    detectorName: str = Field("", description="Camera of the calibration; empty = default")
    value: int = Field(255, ge=1, le=255, description="Grey value of exposed pixels")
    layerUm: float = Field(1.0, gt=0, description="Layer thickness = Z step per layer")
    positionerName: str = Field("", description="Empty = the first positioner")
    axis: str = "Z"
    zStartUm: Optional[float] = Field(None, description="Zero layer: Z of the first layer "
                                                        "(user frame); None = Z now")
    zDirection: int = Field(1, description="+1 / -1: the way Z steps for the next layer")
    exposureMs: float = Field(1000.0, gt=0, description="Per layer")
    baseLayers: int = Field(0, ge=0, description="First layers exposed with baseExposureMs")
    baseExposureMs: float = Field(3000.0, gt=0)
    waitMs: float = Field(500.0, ge=0, description="After each Z step, before the exposure")
    pwm: Optional[int] = Field(None, ge=0, le=1023, description="DMD LED PWM; None = keep")


def _corners(w: float, h: float) -> np.ndarray:
    """Outer corners of a w x h px image (pixel centres at integers)."""
    return np.array([[-0.5, -0.5], [w - 0.5, -0.5], [w - 0.5, h - 0.5], [-0.5, h - 0.5]])


def _apply(m: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return pts @ m[:, :2].T + m[:, 2]


def _room(d: np.ndarray, c: np.ndarray, size) -> float:
    """Largest f with every point c + f * d inside a ``size`` = (w, h) px image."""
    size = np.asarray(size, float)
    with np.errstate(divide="ignore", invalid="ignore"):  # d == 0: never selected
        hi = np.where(d > 0, (size - 0.5 - c) / d, np.inf)
        lo = np.where(d < 0, (-0.5 - c) / d, np.inf)
    return float(min(hi.min(), lo.min()))


class DMDPrintController(ImConWidgetController):
    """See the module docstring. ``isPrintRunning`` / ``isPrintDrivingStage`` feed busy.py."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._logger = initLogger(self, tryInheritParent=False)
        self._slm = self._master.slmManager
        self._state: Dict = {"running": False}
        self._stop, self._pause = threading.Event(), threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._plan: Optional[Dict] = None  # the last planned (or running) print

    # ───────────────────────── models ─────────────────────────
    @APIExport(requestType="POST")
    def uploadPrintModel(self, request: DMDPrintModelUpload) -> dict:
        """Store an STL model (replaces one of that name). Returns name, triangles, min and
        size in the file's own unit."""
        try:
            return self._slm.save_model(request.name,
                                        base64.b64decode(request.data_b64.split(",")[-1]))
        except ValueError as e:
            raise HTTPException(400, str(e))

    @APIExport()
    def listPrintModels(self) -> list:
        return self._slm.list_models()

    @APIExport()
    def deletePrintModel(self, name: str) -> list:
        self._slm.delete_model(name)
        return self._slm.list_models()

    @APIExport()
    def getPrintModelFile(self, name: str) -> Response:
        """The STL file itself (for the 3D view)."""
        try:
            with open(self._slm.model_path(name), "rb") as f:
                return Response(f.read(), media_type="model/stl",
                                headers={"Cache-Control": "no-store"})
        except FileNotFoundError:
            raise HTTPException(404, f"no print model {name!r}")

    # ───────────────────────── geometry ─────────────────────────
    @APIExport()
    def getPrintField(self, pixelSizeUm: float = 0.0, detectorName: str = "") -> dict:
        """Where the DMD prints, in sample µm around the point where a model's centre goes
        (x right, y up as the camera shows it): corners of the DMD field (``dmd_um``) and of
        the camera image (``camera_um``, calibrated only), µm per DMD and camera pixel, and
        display px -> camera px (2x3, to draw a layer over the live image). ``error`` says
        why there is no field yet. Moves and lights nothing."""
        req = DMDPrintRequest(pixelSizeUm=pixelSizeUm, detectorName=detectorName)
        w, h = self._slm.size
        cam = self._display_to_camera(req)
        out = {"dmd_px": [w, h], "calibrated": self._slm.calibrated,
               "calibrationMismatch": self._slm.calibration_mismatch(),
               "display_to_camera": cam[0].tolist() if cam else None,
               "camera_px": list(cam[1]) if cam else None,
               "camera_um_per_px": cam[2] if cam else None,
               "dmd_um": None, "camera_um": None, "um_per_px": None, "error": ""}
        try:
            um_to_px, _ = self._um_to_px(req)
        except HTTPException as e:
            out["error"] = str(e.detail)
            return out
        to_um = cv2.invertAffineTransform(um_to_px)
        out["dmd_um"] = _apply(to_um, _corners(w, h)).tolist()
        out["um_per_px"] = float(1 / np.sqrt(abs(np.linalg.det(um_to_px[:, :2]))))
        if cam:
            corners = _apply(self._slm.affine.to_matrix(), _corners(*cam[1]))
            out["camera_um"] = _apply(to_um, corners).tolist()
        return out

    @APIExport(requestType="POST")
    def planPrint(self, request: DMDPrintRequest) -> dict:
        """Slice and check a print; moves and lights nothing. Returns the layers, the size as
        placed (µm, x y z) and on the DMD (px), µm per DMD pixel, the Z range (user frame),
        the times, the suggested scale to fill the field (``fit_scale``: DMD field and, when
        calibrated, camera image, 10 % margin), how much of that room the part takes
        (``field_fill``, > 1 = cut off) and warnings. Keeps the plan for getPrintLayer, so
        it is refused while a print runs (its layers stay on show)."""
        if self._state.get("running"):
            raise HTTPException(409, "a print is running; plan the next one when it has ended")
        self._plan = self._make_plan(request)
        return self._plan_summary(self._plan)

    @APIExport()
    def getPrintLayer(self, layer: int = 0, maxSize: int = 512) -> Response:
        """One layer of the last plan or of the running print as the DMD frame (PNG, full
        size with maxSize 0)."""
        plan = self._plan
        if plan is None:
            raise HTTPException(404, "plan a print first (planPrint)")
        if not 0 <= layer < plan["layers"]:
            raise HTTPException(404, f"layer {layer} of {plan['layers']}")
        return Response(encode_png(self._layer_frame(plan, layer), maxSize),
                        media_type="image/png", headers={"Cache-Control": "no-store"})

    # ───────────────────────── the print ─────────────────────────
    @APIExport(requestType="POST")
    def startPrint(self, request: DMDPrintRequest) -> dict:
        """Print layer by layer: move Z to zStartUm + zDirection * i * layerUm (absolute,
        blocking), wait waitMs, expose the layer (a DMD light pulse timed by its controller;
        a display without its own light shows the layer for the exposure). Ends with the
        light off, the display blank and Z at the last layer. Moves Z and switches the (UV)
        light: on hardware ask first. Refused while anything else drives the microscope or
        the display; manual stage moves are refused while it prints (not while paused)."""
        if self._state.get("running"):
            raise HTTPException(409, "a print is running; stop it first")
        reasons = busy_reasons(self._master, self._logger, ignore=("DMDPrint",))
        slm = getattr(self._master, "getController", lambda name: None)("SLM")
        if slm is not None and slm.isSLMPlaying():
            reasons.append("the SLM app plays a sequence")
        if reasons:
            raise HTTPException(409, f"Refused: {'; '.join(reasons)}.")
        plan = self._make_plan(request)
        stage = plan["stage"]
        offset = float((getattr(stage, "stageOffsetPositions", None) or {}).get(request.axis, 0))
        try:  # the whole Z range before the first layer, not halfway through
            for z in (plan["z_start"], plan["z_end"]):
                stage.checkTravelLimits({request.axis: z + offset})
        except ValueError as e:
            raise HTTPException(409, str(e))
        self._plan = plan
        self._stop.clear()
        self._pause.clear()
        self._state = {"running": True, "paused": False, "phase": "starting",
                       "name": request.model or request.sequence, "layer": 0, "done": 0,
                       "total": plan["layers"], "z": None, "t_start": time.time(),
                       "remaining_s": plan["estimated_s"], "stopped": False, "error": "",
                       "finished": False, "plan": self._plan_summary(plan),
                       "request": request.model_dump()}
        self._thread = threading.Thread(target=self._print, args=(plan,), daemon=True,
                                        name="DMDPrint")
        self._thread.start()
        return self._state

    @APIExport()
    def pausePrint(self) -> dict:
        """Hold after the layer being exposed (an exposure is never cut short). The stage
        may be moved while paused; resume puts X and Y back."""
        if self._state.get("running"):
            self._pause.set()
        return self._state

    @APIExport()
    def resumePrint(self) -> dict:
        self._pause.clear()
        return self._state

    @APIExport()
    def stopPrint(self) -> dict:
        """Stop now: the light goes off at once, Z stays where it is."""
        if self._state.get("running"):
            self._stop.set()
            self._pause.clear()
            if self._slm.has_light:
                try:
                    self._slm.light(on=False)
                except Exception as e:
                    self._logger.warning(f"DMD print stop: light off failed: {e}")
        return self._state

    @APIExport()
    def getPrintStatus(self) -> dict:
        """phase, layer, done/total, z, remaining_s, paused, stopped, error, finished, and
        the print's plan (as planPrint returns it) and request."""
        return self._state

    def isPrintRunning(self) -> bool:
        return bool(self._state.get("running"))

    def isPrintDrivingStage(self) -> bool:
        """A print drives Z now (not while paused): manual stage moves are refused."""
        return bool(self._state.get("running") and not self._state.get("paused"))

    # ───────────────────────── helpers ─────────────────────────
    def _calibration_camera(self, req: DMDPrintRequest):
        name = req.detectorName or self._slm.calibrationDetector or ""
        try:
            dm = self._master.detectorsManager
            return dm[name] if name else dm[dm.getCurrentDetectorName()]
        except Exception:
            return None

    def _display_to_camera(self, req: DMDPrintRequest):
        """(display px -> camera px 2x3, camera (w, h) px, camera µm/px), None uncalibrated."""
        det = self._calibration_camera(req) if self._slm.calibrated else None
        if det is None:
            return None
        return (cv2.invertAffineTransform(self._slm.affine.to_matrix()),
                tuple(int(v) for v in det.fullShape[:2]), float(det.pixelSizeUm[-1]))

    def _print_stage(self, req: DMDPrintRequest):
        pm = self._master.positionersManager
        name = req.positionerName or pm.getAllDeviceNames()[0]
        try:
            stage = pm[name]
        except Exception:
            raise HTTPException(404, f"positioner {name!r} not found")
        if req.axis not in stage.axes:
            raise HTTPException(400, f"{name} has no axis {req.axis!r}")
        return name, stage

    def _um_to_px(self, req: DMDPrintRequest) -> Tuple[np.ndarray, Optional[float]]:
        """2x3 sample µm (x right, y up, 0 = where the model's centre goes) -> display px,
        and the camera's µm per pixel when it comes from the calibration."""
        w, h = self._slm.size
        if req.pixelSizeUm > 0:
            s = 1.0 / req.pixelSizeUm
            return np.array([[s, 0, (w - 1) / 2], [0, -s, (h - 1) / 2]]), None
        if not self._slm.calibrated:
            raise HTTPException(400, self._slm.calibration_mismatch() or (
                "Calibrate the camera to the DMD first (SLM app, Calibrate), or set the DMD "
                "pixel size in the sample plane"))
        det = self._calibration_camera(req)
        if det is None:
            raise HTTPException(404, f"detector {req.detectorName!r} not found")
        cam_um = float(det.pixelSizeUm[-1])
        cw, ch = det.fullShape[:2]
        cx = (cw - 1) / 2 if req.centerX is None else req.centerX
        cy = (ch - 1) / 2 if req.centerY is None else req.centerY
        to_cam = np.array([[1 / cam_um, 0, cx], [0, -1 / cam_um, cy]])  # y up = image up
        a = self._slm.affine.to_matrix()
        return np.hstack([a[:, :2] @ to_cam[:, :2],
                          (a[:, :2] @ to_cam[:, 2] + a[:, 2])[:, None]]), cam_um

    def _make_plan(self, req: DMDPrintRequest) -> Dict:
        if bool(req.model) == bool(req.sequence):
            raise HTTPException(400, "give a model (STL) or a sequence (sliced layers)")
        w, h = self._slm.size
        plan = {"req": req, "frames": None, "warnings": [], "size_um": None, "size_px": None,
                "um_per_px": None, "camera_um_per_px": None, "fit_scale": None,
                "field_fill": None}
        if req.sequence:
            try:
                plan["frames"] = self._slm.load_sequence(req.sequence)
            except FileNotFoundError as e:
                raise HTTPException(404, str(e))
            if not plan["frames"]:
                raise HTTPException(404, f"no frames in {req.sequence!r}")
            n = len(plan["frames"])
        else:
            try:
                tris = self._slm.load_model(req.model) * (req.unitUm * req.scale)
            except FileNotFoundError as e:
                raise HTTPException(404, str(e))
            um_to_px, cam_um = self._um_to_px(req)
            to_px = model_to_px(tris, req.rotationDeg, req.mirror, um_to_px)
            v = tris.reshape(-1, 3)
            z_model = layer_heights(v[:, 2].min(), v[:, 2].max(), req.layerUm)
            n = len(z_model)
            px = _apply(to_px, v[:, :2])
            placed = _apply(cv2.invertAffineTransform(um_to_px), px)
            centre = um_to_px[:, 2]  # where the model's centre goes
            room = _room(px - centre, centre, (w, h))
            cam = self._display_to_camera(req)
            if cam:  # keep it in view as well
                c = _apply(cam[0], centre[None])[0]
                room = min(room, _room(_apply(cam[0], px) - c, c, cam[1]))
            lo, hi = px.min(axis=0), px.max(axis=0)
            plan.update(tris=tris, to_px=to_px, z_model=z_model,
                        size_um=[*(placed.max(axis=0) - placed.min(axis=0)).tolist(),
                                 float(np.ptp(v[:, 2]))],
                        size_px=(hi - lo).tolist(), camera_um_per_px=cam_um,
                        um_per_px=float(1 / np.sqrt(abs(np.linalg.det(to_px[:, :2])))),
                        fit_scale=req.scale * room * FIT_MARGIN if 0 < room < np.inf else None,
                        field_fill=1 / room if room > 0 else None)
            if lo.min() < -0.5 or hi[0] > w - 0.5 or hi[1] > h - 0.5:
                plan["warnings"].append(f"the model reaches past the {w} x {h} px DMD field "
                                        "and is cut there")
            if max(hi - lo) < 3:
                plan["warnings"].append(f"the model is only {max(hi - lo):.1f} DMD pixels "
                                        "wide: check the unit")
        name, stage = self._print_stage(req)
        z0 = float(stage.getPosition()[req.axis] if req.zStartUm is None else req.zStartUm)
        sign = 1 if req.zDirection >= 0 else -1
        z_end = z0 + sign * (n - 1) * req.layerUm
        limit = stage.getTravelLimitsUser().get(req.axis, {})
        if limit.get("enabled") and any(
                limit["min"] is not None and z < limit["min"]
                or limit["max"] is not None and z > limit["max"] for z in (z0, z_end)):
            plan["warnings"].append(f"Z {z0:.1f} .. {z_end:.1f} µm leaves the travel range "
                                    f"[{limit['min']}, {limit['max']}] µm: start is refused")
        exposures = [req.baseExposureMs if i < req.baseLayers else req.exposureMs
                     for i in range(n)]
        plan.update(layers=n, positioner=name, stage=stage, z_start=z0, z_end=z_end, sign=sign,
                    exposures_ms=exposures,
                    estimated_s=sum(exposures) / 1000 + n * (req.waitMs / 1000 + 0.5))
        return plan

    @staticmethod
    def _plan_summary(plan: Dict) -> dict:
        req = plan["req"]
        return {"source": "sequence" if plan["frames"] else "model",
                "name": req.sequence or req.model, "layers": plan["layers"],
                "layer_um": req.layerUm, "height_um": plan["layers"] * req.layerUm,
                "size_um": plan["size_um"], "size_px": plan["size_px"],
                "um_per_px": plan["um_per_px"], "camera_um_per_px": plan["camera_um_per_px"],
                "fit_scale": plan["fit_scale"], "field_fill": plan["field_fill"],
                "positioner": plan["positioner"], "axis": req.axis,
                "z_start": plan["z_start"], "z_end": plan["z_end"],
                "exposure_s": sum(plan["exposures_ms"]) / 1000,
                "estimated_s": plan["estimated_s"], "warnings": plan["warnings"]}

    def _layer_frame(self, plan: Dict, i: int) -> np.ndarray:
        if plan["frames"]:
            return fit_frame(plan["frames"][i][1], self._slm.size)
        return slice_layer(plan["tris"], plan["z_model"][i], plan["to_px"], self._slm.size,
                           plan["req"].value)

    def _print(self, plan: Dict):
        req, st, stage = plan["req"], self._state, plan["stage"]
        has_light = self._slm.has_light
        xy = {a: v for a, v in stage.getPosition().items() if a in ("X", "Y") and a != req.axis}
        t0 = time.time()
        try:
            if has_light:
                self._slm.light(on=False, pwm=req.pwm)
            else:  # the display is the light here: black until the first exposure
                self._slm.show_pattern("blank", value=0)
            for i in range(plan["layers"]):
                self._hold(stage, xy)
                z = plan["z_start"] + plan["sign"] * i * req.layerUm
                st.update(layer=i, z=z, phase="moving")
                stage.move(value=z, axis=req.axis, is_absolute=True, is_blocking=True)
                frame = self._layer_frame(plan, i)
                if has_light:  # dark until exposed; the DMD settles during the wait
                    self._slm.show(frame, source=f"print:{i}")
                st["phase"] = "waiting"
                if self._stop.wait(req.waitMs / 1000.0):
                    raise InterruptedError
                st["phase"] = "exposing"
                self._expose(frame, plan["exposures_ms"][i], i)
                done_ms = sum(plan["exposures_ms"][:i + 1])
                overhead = (time.time() - t0 - done_ms / 1000) / (i + 1)
                st.update(done=i + 1, remaining_s=(sum(plan["exposures_ms"]) - done_ms) / 1000
                          + (plan["layers"] - i - 1) * overhead)
        except InterruptedError:
            st["stopped"] = True
        except Exception as e:
            st["error"] = str(e)
            self._logger.error(f"DMD print: {e}")
        finally:
            if has_light:
                try:
                    self._slm.light(on=False)
                except Exception as e:
                    self._logger.warning(f"DMD print: light off failed: {e}")
            try:
                self._slm.show_pattern("blank", value=0)
            except Exception as e:
                self._logger.warning(f"DMD print: blanking failed: {e}")
            st.update(running=False, paused=False, phase="", finished=True)

    def _expose(self, frame: np.ndarray, ms: float, i: int) -> None:
        if self._slm.has_light:
            wait = self._slm.expose(ms).get("ends_in_ms", ms) / 1000.0 + 0.05
        else:  # a display without its own light: the source shines through the frame
            self._slm.show(frame, source=f"print:{i}", settle=0)
            wait = ms / 1000.0
        stopped = self._stop.wait(wait)
        if not self._slm.has_light:
            self._slm.show_pattern("blank", value=0)
        if stopped:
            raise InterruptedError

    def _hold(self, stage, xy: Dict) -> None:
        """Between layers: stop, or hold while paused and put X/Y back afterwards."""
        if self._stop.is_set():
            raise InterruptedError
        if not self._pause.is_set():
            return
        self._state.update(paused=True, phase="paused")
        while self._pause.is_set():
            if self._stop.wait(0.2):
                raise InterruptedError
        self._state["paused"] = False
        now = stage.getPosition()
        for axis, v in xy.items():
            if abs(now.get(axis, v) - v) > 0.5:
                stage.move(value=v, axis=axis, is_absolute=True, is_blocking=True)

    def __del__(self):
        try:
            self._stop.set()
        except Exception:
            pass


# Copyright (C) 2020-2026 ImSwitch developers
# This file is part of ImSwitch.
#
# ImSwitch is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# ImSwitch is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
