"""Micro 3D printing with the DMD (projection micro-stereolithography): an STL model is
sliced into layers (``model/dmd_print.py``) and each layer is exposed through the objective
while Z steps by the layer thickness, an inverse z-stack. The "DMD 3D Print" app drives it.

It uses the display of the SLM app (``SLMManager``: frames, the DMD light, the
camera->display affine, the model store) and is created with it whenever "SLM" is in
``availableWidgets``. Frames: sample µm around the DMD's centre (x right, y up as the camera
shows it), display px (pixel centres at integers), stage Z in the user frame (µm). A part
larger than the DMD field can be printed in tiles: the stage moves X and Y between them, and
each is printed over its whole height. With ``lift`` the resin is in a vat with a film as its
floor and the part hangs from above: after every layer Z lifts it off the film, lets fresh
resin flow in and comes back one layer higher. A print moves Z (and X, Y) and switches the
(UV) light: on hardware ask first.
"""
import base64
import itertools
import threading
import time
from functools import partial
from typing import Dict, List, Optional

import cv2
import numpy as np
from fastapi import HTTPException, Response
from pydantic import BaseModel, Field

from imswitch.imcommon.model import APIExport, initLogger
from imswitch.imcontrol.model.dmd_print import (layer_heights, orient_model, slice_layer,
                                                tile_shifts)
from imswitch.imcontrol.model.managers.SLMManager import encode_png, fit_frame
from ..basecontrollers import ImConWidgetController
from ..busy import busy_reasons

FIT_MARGIN = 0.9  # the suggested scale leaves a tenth of the field free
PREVIEW_PX = 2560  # a layer of many tiles is drawn no larger than this
ARRIVED_UM = 2.0  # vat: Z this close to its target has arrived
STANDSTILL_S = 1.5  # vat: Z overdue and not moving for this long did not arrive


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
    mirror: bool = Field(False, description="Mirror the model in x, before it is turned")
    tiltXDeg: float = Field(0.0, description="Turn about x first (the model always stands on "
                                             "its lowest point)")
    tiltYDeg: float = Field(0.0, description="Then about y")
    rotationDeg: float = Field(0.0, description="Then about z: counter-clockwise from above")
    offsetXUm: float = Field(0.0, description="The model's centre from the DMD's centre: µm to "
                                              "the right as the camera shows it")
    offsetYUm: float = Field(0.0, description="... and µm up")
    pixelSizeUm: float = Field(0.0, ge=0, description="µm per DMD pixel in the sample plane; "
                                                      "0 = from the camera calibration")
    detectorName: str = Field("", description="Camera of the calibration; empty = default")
    area: Optional[List[int]] = Field(
        None, min_length=4, max_length=4,
        description="The part of the display that prints: [x0, y0, x1, y1] px, x1 and y1 "
                    "exclusive; None = all of it")
    tiles: bool = Field(False, description="Print a part that is larger than the area in "
                                           "tiles: the stage moves X and Y between them")
    overlapUm: float = Field(20.0, ge=0, description="What neighbouring tiles share")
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
    returnZ: bool = Field(False, description="Z back to the zero layer after the last layer "
                                             "(not after a stop or an error)")
    lift: bool = Field(False, description=(
        "The resin is in a vat with a film as its floor, and the part hangs from above: Z lifts "
        "it off the film after every layer. The zero layer is then the Z at which the surface "
        "it grows on touches the film, zDirection points away from the film, and layer i is "
        "exposed at zStartUm + zDirection * (i + 1) * layerUm. The fields below are for this"))
    liftUm: float = Field(1000.0, gt=0, description="How far Z lifts after each layer")
    liftSpeedUmS: float = Field(500.0, gt=0, description="Speed of the lift (peels the layer)")
    returnSpeedUmS: float = Field(1000.0, gt=0, description="Speed on the way down")
    approachUm: float = Field(200.0, ge=0, description="The last stretch down, done slowly")
    approachSpeedUmS: float = Field(20.0, gt=0, description="Speed of this last stretch")
    restMs: float = Field(500.0, ge=0, description="Light off, before the lift")
    baseWaitMs: float = Field(15000.0, ge=0, description=(
        "Wait before the exposure of a base layer (waitMs: of the others): close to the film "
        "the resin takes long to flow out from under the whole surface"))
    endLiftUm: float = Field(5000.0, ge=0, description=(
        "Lift after the last layer, no further than home (or the Z limit); at least liftUm"))
    testGapUm: float = Field(0.0, ge=0, description=(
        "For the test squares: all layers are exposed at this one height above the zero layer, "
        "so that their light adds up, with one lift at the end; 0 = off"))


def _corners(w: float, h: float) -> np.ndarray:
    """Outer corners of a w x h px image (pixel centres at integers)."""
    return np.array([[-0.5, -0.5], [w - 0.5, -0.5], [w - 0.5, h - 0.5], [-0.5, h - 0.5]])


def _move_xy(stage, xy: Dict) -> None:
    """X and Y to ``xy`` (user frame) unless they are there."""
    now = stage.getPosition()
    for axis, v in xy.items():
        if abs(now.get(axis, v) - v) > 0.5:
            stage.move(value=v, axis=axis, is_absolute=True, is_blocking=True)


def _motor_speed(stage, axis: str, um_s: float) -> int:
    """The ``speed`` of stage.move for µm/s: motor steps/s where the stage has a step size (no
    faster than its maxSpeed, which would lose steps), else µm/s."""
    step = abs((getattr(stage, "stepSizes", None) or {}).get(axis) or 1)
    fastest = (getattr(stage, "maxSpeed", None) or {}).get(axis) or np.inf
    return max(1, round(min(um_s / step, fastest)))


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
        """Where the DMD prints, in sample µm around the DMD's centre (x right, y up as the
        camera shows it): corners of the DMD field (``dmd_um``) and of
        the camera image (``camera_um``, calibrated only), µm per DMD and camera pixel,
        display px -> camera px (2x3, to draw a layer over the live image), and the largest
        ``area`` of the display that the camera sees (``camera_area``). ``error`` says why
        there is no field yet. Moves and lights nothing."""
        req = DMDPrintRequest(pixelSizeUm=pixelSizeUm, detectorName=detectorName)
        w, h = self._slm.size
        cam = self._display_to_camera(req)
        out = {"dmd_px": [w, h], "calibrated": self._slm.calibrated,
               "calibrationMismatch": self._slm.calibration_mismatch(),
               "display_to_camera": cam[0].tolist() if cam else None,
               "camera_px": list(cam[1]) if cam else None,
               "camera_um_per_px": cam[2] if cam else None,
               "camera_area": self._slm.area_on_camera() if cam else None,
               "dmd_um": None, "camera_um": None, "um_per_px": None, "error": ""}
        try:
            um_to_px = self._um_to_px(req)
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
        placed (µm, x y z) and on the DMD (px), µm per DMD pixel, the Z range and Z now
        (user frame), the times, whether all of the part ``fits`` where it is (in the print
        area or, with ``tiles``, in those), the scale that fills the area from its middle
        ``centre_um`` (``fit_scale``: area and, when calibrated, camera image, 10 % margin),
        the ``tiles`` (shifts in display px, their corners ``tiles_um``), the ``canvas``
        (x, y, w, h display px) of a layer's picture, and warnings. Keeps the plan for
        getPrintLayer, so it is refused while a print runs (its layers stay on show)."""
        if self._state.get("running"):
            raise HTTPException(409, "a print is running; plan the next one when it has ended")
        self._plan = self._make_plan(request)
        return self._plan_summary(self._plan)

    @APIExport()
    def getPrintLayer(self, layer: int = 0, maxSize: int = 512) -> Response:
        """One whole layer of the last plan or of the running print (PNG, full size with
        maxSize 0): the plan's ``canvas``, which is the print area or all tiles together."""
        plan = self._planned(layer)
        return Response(encode_png(self._slice(plan, layer, plan["canvas"], PREVIEW_PX), maxSize),
                        media_type="image/png", headers={"Cache-Control": "no-store"})

    @APIExport()
    def showPrintLayer(self, layer: int = 0) -> dict:
        """Put one layer of the last plan on the DMD, to focus on it or to see where it
        lands (of a part in tiles: what lies in the field now). The light stays as it is
        (setSLMLight, exposeSLM); a display without a light of its own shows the layer at
        once. Refused while the display is in use."""
        slm = getattr(self._master, "getController", lambda name: None)("SLM")
        if self._state.get("running") or slm is not None and slm.isSLMInUse():
            raise HTTPException(409, "the display is in use (a print, acquisition, calibration "
                                     "or playback)")
        self._slm.show(self._layer_frame(self._planned(layer), layer),
                       source=f"print layer {layer + 1}")
        return {"layer": layer}

    # ───────────────────────── the print ─────────────────────────
    @APIExport(requestType="POST")
    def startPrint(self, request: DMDPrintRequest) -> dict:
        """Print layer by layer: move Z to zStartUm + zDirection * i * layerUm (absolute,
        blocking), wait waitMs, expose the layer (a DMD light pulse timed by its controller;
        a display without its own light shows the layer for the exposure). Layers with
        nothing in them are skipped. In tiles: Z back to the zero layer, X and Y to the next
        tile, and all layers again. Ends with the light off, the display blank, Z at the last
        layer (``returnZ``: at the zero layer) and X and Y where they were. With ``lift`` (a
        vat with a film): down to the layer, wait, expose, wait restMs, lift by liftUm, and so
        on, between the first layer and home; ends at ``z_top``, never back down. Moves Z (and
        X, Y) and switches the (UV) light: on hardware ask first. Refused while anything else
        drives the microscope or the display; manual stage moves are refused while it prints
        (not while paused)."""
        if self._state.get("running") or self._state.get("lifting"):
            raise HTTPException(409, "a print is running; stop it first")
        reasons = busy_reasons(self._master, self._logger, ignore=("DMDPrint",))
        slm = getattr(self._master, "getController", lambda name: None)("SLM")
        if slm is not None and slm.isSLMPlaying():
            reasons.append("the SLM app plays a sequence")
        if reasons:
            raise HTTPException(409, f"Refused: {'; '.join(reasons)}.")
        plan = self._make_plan(request)
        if plan["refusals"]:
            raise HTTPException(409, f"Refused: {'; '.join(plan['refusals'])}.")
        stage = plan["stage"]
        offset = getattr(stage, "stageOffsetPositions", None) or {}
        targets = [{request.axis: plan["z_first"]}, {request.axis: plan["z_top"]}]
        xy = self._print_xy(plan)
        targets += [self._tile_xy(xy, m) for m in plan["moves"]]
        try:  # the whole range before the first layer, not halfway through
            for target in targets:
                stage.checkTravelLimits({a: v + float(offset.get(a, 0))
                                         for a, v in target.items()})
        except ValueError as e:
            raise HTTPException(409, str(e))
        self._plan = plan
        self._stop.clear()
        self._pause.clear()
        self._state = {"running": True, "paused": False, "phase": "starting",
                       "name": request.model or request.sequence, "layer": 0, "tile": 0,
                       "done": 0, "total": plan["layers"] * len(plan["tiles"]), "z": None,
                       "t_start": time.time(),
                       "remaining_s": plan["estimated_s"], "stopped": False, "error": "",
                       "finished": False, "plan": self._plan_summary(plan),
                       "request": request.model_dump()}
        self._thread = threading.Thread(target=self._print, args=(plan,), daemon=True,
                                        name="DMDPrint")
        self._thread.start()
        return self._state

    @APIExport()
    def pausePrint(self) -> dict:
        """Hold after the layer being exposed (an exposure is never cut short); with ``lift``
        after it was lifted off the film. The stage may be moved while paused; resume puts X
        and Y back on the tile (with ``lift`` Z up first). The test squares in a vat stay at
        the film until the end: refused."""
        if self._state.get("running"):
            if self._state["request"]["lift"] and self._state["request"]["testGapUm"]:
                raise HTTPException(409, "the test squares are printed without a lift in between "
                                         "and would stick to the film: let them end, or stop")
            self._pause.set()
        return self._state

    @APIExport()
    def resumePrint(self) -> dict:
        self._pause.clear()
        return self._state

    @APIExport()
    def stopPrint(self) -> dict:
        """Stop now: the light goes off at once, the stage stays where it is (with ``lift`` Z
        stops on its way; the part may stick to the film: liftPart)."""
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
    def liftPart(self) -> dict:
        """After a print with ``lift`` was stopped or failed: Z up by its liftUm at its
        liftSpeedUmS (less at home or the Z limit), because the part may still stick to the film.
        Moves Z. Returns the print status."""
        st = self._state
        if st.get("running") or st.get("lifting") or not (st.get("stopped") or st.get("error")) \
                or not st["request"]["lift"]:
            raise HTTPException(409, "only after a print in a vat was stopped or failed")
        reasons = busy_reasons(self._master, self._logger, ignore=("DMDPrint",))
        if reasons:
            raise HTTPException(409, f"Refused: {'; '.join(reasons)}.")
        req = DMDPrintRequest(**st["request"])
        st["lifting"] = True
        try:
            self._stop.clear()
            stage = self._print_stage(req)[1]
            z = float(stage.getPosition()[req.axis])
            top = self._highest(stage, req.axis, z, 1 if req.zDirection >= 0 else -1, req.liftUm)
            self._z_to(stage, req.axis, top, req.liftSpeedUmS)
            st["z"] = top
        except (RuntimeError, ValueError) as e:
            raise HTTPException(409, str(e))
        finally:
            st["lifting"] = False
        return st

    @APIExport()
    def getPrintStatus(self) -> dict:
        """phase, tile and layer in it, layers done/total, z, remaining_s, paused, stopped,
        error, finished, and the print's plan (as planPrint returns it) and request."""
        return self._state

    def isPrintRunning(self) -> bool:
        return bool(self._state.get("running"))

    def isPrintDrivingStage(self) -> bool:
        """A print drives the stage now (not while paused): manual moves are refused."""
        return bool(self._state.get("lifting")
                    or self._state.get("running") and not self._state.get("paused"))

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
                tuple(int(v) for v in det.shape[:2]), float(det.pixelSizeUm[-1]))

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

    def _um_to_px(self, req: DMDPrintRequest) -> np.ndarray:
        """2x3 sample µm (x right, y up as the camera shows it, 0 = the DMD's centre) ->
        display px."""
        w, h = self._slm.size
        if req.pixelSizeUm > 0:
            per_um = np.eye(2) / req.pixelSizeUm
        elif not self._slm.calibrated:
            raise HTTPException(400, self._slm.calibration_mismatch() or (
                "Calibrate the camera to the DMD first, or set the DMD pixel size in the "
                "sample plane"))
        else:
            det = self._calibration_camera(req)
            if det is None:
                raise HTTPException(404, f"detector {req.detectorName!r} not found")
            per_um = self._slm.affine.to_matrix()[:, :2] / float(det.pixelSizeUm[-1])
        return np.column_stack([per_um @ np.diag([1.0, -1.0]), [(w - 1) / 2, (h - 1) / 2]])

    def _area(self, req: DMDPrintRequest) -> List[int]:
        """The part of the display that prints: [x0, y0, x1, y1] px."""
        w, h = self._slm.size
        x0, y0, x1, y1 = np.clip(req.area or [0, 0, w, h], 0, [w, h, w, h]).tolist()
        if x1 <= x0 or y1 <= y0:
            raise HTTPException(400, f"the print area {req.area} is empty")
        return [x0, y0, x1, y1]

    def _stage_per_px(self, req: DMDPrintRequest, stage) -> np.ndarray:
        """2x2 stage µm per display px: the stage move that brings what lies one display px
        to the right (column 0) or below (column 1) to this px. ValueError: what is missing
        for it."""
        if not {"X", "Y"} <= set(stage.axes) - {req.axis}:
            raise ValueError("the stage has no X and Y to move")
        det = self._calibration_camera(req) if self._slm.calibrated else None
        if det is None:
            raise ValueError("calibrate the camera to the DMD")
        pixels = getattr(self._master, "getController", lambda name: None)("PixelCalibration")
        stored = pixels.getCalibrationData(detectorName=det.name) if pixels else {}
        if not stored.get("success"):
            raise ValueError("calibrate the stage to the camera (Pixel Calibration)")
        # Measured on the sensor's own image: minus the way the image moves in px -> stage
        # µm. A negative diagonal is an image flip, which the camera's frames already have.
        per_px = np.array(stored["affineMatrix"], float)[:, :2]
        per_px = per_px * np.where(np.diag(per_px) < 0, -1.0, 1.0)
        return per_px @ np.linalg.inv(self._slm.affine.to_matrix()[:, :2])

    def _place_model(self, req: DMDPrintRequest, stage) -> Dict:
        """The model turned, scaled and moved to its place on the DMD, how it fits, and the
        tiles it is printed in."""
        tris = orient_model(self._slm.load_model(req.model) * (req.unitUm * req.scale),
                            req.tiltXDeg, req.tiltYDeg, req.rotationDeg, req.mirror)
        um_to_px = self._um_to_px(req)
        um_per_px = float(1 / np.sqrt(abs(np.linalg.det(um_to_px[:, :2]))))
        centre = _apply(um_to_px, np.array([req.offsetXUm, req.offsetYUm]))
        v = tris.reshape(-1, 3)
        reach = v[:, :2] @ um_to_px[:, :2].T  # px from the model's centre
        area = np.array(self._area(req))
        start, size = area[:2], area[2:] - area[:2]
        middle = start + (size - 1) / 2
        room = _room(reach, middle - start, size)  # standing in the middle of the area
        cam = self._display_to_camera(req)
        if cam:  # keep it in view as well
            room = min(room, _room(reach @ cam[0][:, :2].T, _apply(cam[0], middle), cam[1]))
        lo, hi = reach.min(axis=0) + centre, reach.max(axis=0) + centre
        fits = bool((lo >= start - 0.5).all() and (hi <= area[2:] - 0.5).all())
        tiles, moves, warnings = [(0, 0)], [], []
        if req.tiles and not fits:
            try:
                per_px = self._stage_per_px(req, stage)
                tiles = tile_shifts(lo, hi, area, req.overlapUm / um_per_px)
                moves, fits = (tiles @ per_px.T).tolist(), True
            except ValueError as e:
                warnings.append(f"no tiles: {e}")
        if not fits and ((hi < start - 0.5).any() or (lo > area[2:] - 0.5).any()):
            warnings.append("the model lies outside the print area: nothing is printed")
        elif not fits:
            warnings.append(f"the model reaches past the {size[0]} x {size[1]} px print area "
                            "and is cut there")
        if max(hi - lo) < 3:
            warnings.append(f"the model is only {max(hi - lo):.1f} DMD pixels wide: check the "
                            "unit")
        to_um = cv2.invertAffineTransform(um_to_px)
        first, last = np.min(tiles, axis=0), np.max(tiles, axis=0)
        return {"tris": tris, "to_px": np.column_stack([um_to_px[:, :2], centre]),
                "z_model": layer_heights(0, v[:, 2].max(), req.layerUm),
                "size_um": np.ptp(v, axis=0).tolist(), "size_px": (hi - lo).tolist(),
                "um_per_px": um_per_px, "camera_um_per_px": cam[2] if cam else None,
                "fits": fits, "warnings": warnings,
                "fit_scale": req.scale * room * FIT_MARGIN if 0 < room < np.inf else None,
                "centre_um": _apply(to_um, middle).tolist(), "area": area.tolist(),
                "tiles": tiles, "moves": moves,
                "tiles_um": [_apply(to_um, _corners(*size) + start + t).tolist()
                             for t in tiles],
                "canvas": [*(start + first).tolist(), *(size + last - first).tolist()]}

    def _make_plan(self, req: DMDPrintRequest) -> Dict:
        if bool(req.model) == bool(req.sequence):
            raise HTTPException(400, "give a model (STL) or a sequence (sliced layers)")
        w, h = self._slm.size
        plan = {"req": req, "frames": None, "warnings": [], "size_um": None, "size_px": None,
                "um_per_px": None, "camera_um_per_px": None, "fit_scale": None, "fits": None,
                "centre_um": None, "area": [0, 0, w, h], "canvas": [0, 0, w, h],
                "tiles": [(0, 0)], "moves": [], "tiles_um": []}
        name, stage = self._print_stage(req)
        try:
            if req.sequence:
                plan["frames"] = self._slm.load_sequence(req.sequence)
                if not plan["frames"]:
                    raise HTTPException(404, f"no frames in {req.sequence!r}")
            else:
                plan.update(self._place_model(req, stage))
        except FileNotFoundError as e:
            raise HTTPException(404, str(e))
        n = len(plan["frames"] or plan["z_model"])
        z_now = float(stage.getPosition()[req.axis])
        z0 = z_now if req.zStartUm is None else float(req.zStartUm)
        sign = 1 if req.zDirection >= 0 else -1
        exposures = [req.baseExposureMs if i < req.baseLayers else req.exposureMs
                     for i in range(n)]
        # z_start is the zero layer; the first layer (z_first) lies there or, in a vat, above it
        heights = [z0 + sign * i * req.layerUm for i in range(n)]
        plan.update(layers=n, positioner=name, stage=stage, z_now=z_now, z_start=z0, sign=sign,
                    exposures_ms=exposures, refusals=[],
                    estimated_s=len(plan["tiles"]) * (
                        sum(exposures) / 1000 + n * (req.waitMs / 1000 + 0.5) + 3) - 3)
        if req.lift:
            heights = [z0 + sign * (req.testGapUm or (i + 1) * req.layerUm) for i in range(n)]
            plan.update(self._vat_plan(req, stage, heights, exposures))
        plan.update(heights=heights, z_first=heights[0], z_end=heights[-1])
        z_top = plan.setdefault("z_top", plan["z_end"])
        limit = stage.getTravelLimitsUser().get(req.axis, {})
        if limit.get("enabled") and any(
                limit["min"] is not None and z < limit["min"]
                or limit["max"] is not None and z > limit["max"] for z in (heights[0], z_top)):
            plan["warnings"].append(f"Z {heights[0]:.1f} .. {z_top:.1f} µm leaves the travel "
                                    f"range [{limit['min']}, {limit['max']}] µm: start is refused")
        plan["warnings"] += [*(f"{r}: start is refused" for r in plan["refusals"]),
                             *plan.get("vat_warnings", [])]
        return plan

    @staticmethod
    def _home(stage, axis: str, sign: int) -> Optional[float]:
        """Where homing leaves the axis (motor position 0, in the user frame) if that is the
        way up (``sign``), else None."""
        homing = (getattr(stage, "homeParams", None) or {}).get(axis) or {}
        if not homing.get("enabled") or homing.get("direction", 0) * sign <= 0:
            return None
        return -float((getattr(stage, "stageOffsetPositions", None) or {}).get(axis, 0))

    def _highest(self, stage, axis: str, z: float, sign: int, want: float,
                 least: float = 0.0) -> float:
        """Z ``want`` µm above ``z`` (``sign``: the way up), shortened to the travel limit or,
        without one, to home, but never less than ``least`` above it."""
        limit = stage.getTravelLimitsUser().get(axis, {})
        bound = limit.get("max" if sign > 0 else "min") if limit.get("enabled") else None
        if bound is None:
            bound = self._home(stage, axis, sign)
            if bound is not None and sign * (bound - z) < -ARRIVED_UM:
                bound = None  # already past home: it was not homed, so that says nothing
        room = np.inf if bound is None else sign * (bound - z)
        return z + sign * max(least, min(want, room))

    def _vat_plan(self, req: DMDPrintRequest, stage, heights: List[float],
                  exposures: List[float]) -> Dict:
        """What a print in a vat adds to the plan: where Z ends, the waits, the time of each
        layer, and what speaks against it. It needs no Z limits: the first layer, just above the
        zero layer, is the lowest Z of the print, and home is the highest."""
        if req.returnZ:
            raise HTTPException(400, "with a vat Z never goes back to the zero layer: it would "
                                     "press the part through the film")
        if req.tiles:
            raise HTTPException(400, "no tiles with a vat: Z would go back to the zero layer for "
                                     "each and press the part through the film")
        sign, n = (1 if req.zDirection >= 0 else -1), len(heights)
        refusals, warnings = [], []
        if getattr(stage, "zTowardSampleKnown", False) and req.axis == "Z" \
                and stage.zTowardSign == sign:
            refusals.append(f"Z {'+' if sign > 0 else '−'} goes towards the objective in this "
                            "setup (zTowardSample) and would press the part through the film: "
                            "the next layer is the other way")
        z_top = self._highest(stage, req.axis, heights[-1], sign, max(req.liftUm, req.endLiftUm),
                              least=req.liftUm)
        home = self._home(stage, req.axis, sign)
        if home is not None and sign * (z_top - home) > 0:
            warnings.append(f"the last lift ends at {req.axis} {z_top:.0f} µm, past home "
                            f"({home:.0f} µm): home {req.axis} and take the zero layer again, or "
                            "print a lower part")
        if req.approachUm > req.liftUm:
            warnings.append("the slow stretch is longer than the lift: all of the way down is slow")
        test = req.testGapUm > 0  # one height: down for the first layer, up after the last
        waits = [req.baseWaitMs if i < max(req.baseLayers, test) else 0.0 if test else req.waitMs
                 for i in range(n)]
        slow = min(req.approachUm, req.liftUm)
        down = (req.liftUm - slow) / req.returnSpeedUmS + slow / req.approachSpeedUmS
        up = req.restMs / 1000 + req.liftUm / req.liftSpeedUmS
        layer_s = [(e + w) / 1000 + 0.5 + down * (not test or i == 0) + up * (not test or i == n - 1)
                   for i, (e, w) in enumerate(zip(exposures, waits))]
        return {"z_top": z_top, "waits_ms": waits, "layer_s": layer_s,
                "estimated_s": sum(layer_s) + 3, "refusals": refusals, "vat_warnings": warnings}

    @staticmethod
    def _plan_summary(plan: Dict) -> dict:
        req = plan["req"]
        return {"source": "sequence" if plan["frames"] else "model",
                "name": req.sequence or req.model, "layers": plan["layers"],
                "layer_um": req.layerUm, "height_um": plan["layers"] * req.layerUm,
                "size_um": plan["size_um"], "size_px": plan["size_px"],
                "um_per_px": plan["um_per_px"], "camera_um_per_px": plan["camera_um_per_px"],
                "fit_scale": plan["fit_scale"], "fits": plan["fits"],
                "positioner": plan["positioner"], "axis": req.axis, "z_now": plan["z_now"],
                "z_start": plan["z_start"], "z_first": plan["z_first"], "z_end": plan["z_end"],
                "z_top": plan["z_top"], "lift": req.lift,
                "exposure_s": sum(plan["exposures_ms"]) * len(plan["tiles"]) / 1000,
                "estimated_s": plan["estimated_s"], "warnings": plan["warnings"],
                **{k: plan[k] for k in ("centre_um", "area", "tiles", "tiles_um", "canvas")}}

    def _planned(self, layer: int) -> Dict:
        """The plan, once it is clear that it has this layer."""
        plan = self._plan
        if plan is None:
            raise HTTPException(404, "plan a print first (planPrint)")
        if not 0 <= layer < plan["layers"]:
            raise HTTPException(404, f"layer {layer} of {plan['layers']}")
        return plan

    def _slice(self, plan: Dict, i: int, window, limit: int = 0) -> np.ndarray:
        """Layer i in a window (x, y, w, h) of display px, which may lie beyond the display;
        shrunk to ``limit`` px on its longer side."""
        if plan["frames"]:
            return fit_frame(plan["frames"][i][1], self._slm.size)
        x, y, w, h = window
        k = min(1.0, limit / max(w, h)) if limit else 1.0
        to_px = k * (plan["to_px"] - [[0, 0, x - 0.5], [0, 0, y - 0.5]]) - [[0, 0, 0.5]] * 2
        return slice_layer(plan["tris"], plan["z_model"][i], to_px, (round(k * w), round(k * h)),
                           plan["req"].value)

    def _layer_frame(self, plan: Dict, i: int, tile=(0, 0)) -> np.ndarray:
        """The display frame that prints layer i of a tile (its shift in px); black outside
        the print area."""
        x0, y0, x1, y1 = plan["area"]
        frame = np.zeros(self._slm.size[::-1], np.uint8)
        frame[y0:y1, x0:x1] = self._slice(plan, i, (x0 + tile[0], y0 + tile[1], x1 - x0, y1 - y0))
        return frame

    @staticmethod
    def _print_xy(plan: Dict) -> Dict:
        """X and Y of the stage now (user frame), as far as it has them."""
        return {a: v for a, v in plan["stage"].getPosition().items()
                if a in ("X", "Y") and a != plan["req"].axis}

    @staticmethod
    def _tile_xy(start: Dict, move) -> Dict:
        """X and Y for a tile: ``move`` (x, y) µm from where the print started."""
        return {a: v + move["XY".index(a)] for a, v in start.items()}

    def _print(self, plan: Dict):
        req, st = plan["req"], self._state
        has_light = self._slm.has_light
        try:
            if has_light:
                self._slm.light(on=False, pwm=req.pwm)
            else:  # the display is the light here: black until the first exposure
                self._slm.show_pattern("blank", value=0)
            (self._print_vat if req.lift else self._print_layers)(plan)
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

    def _print_layers(self, plan: Dict):
        """All layers of every tile, then X and Y back (and Z, if wanted)."""
        req, st, stage = plan["req"], self._state, plan["stage"]
        tiles, exposures = plan["tiles"], plan["exposures_ms"]
        to_z = partial(stage.move, axis=req.axis, is_absolute=True, is_blocking=True)
        xy = start = self._print_xy(plan)
        lit_ms, left_ms, t0 = 0.0, len(tiles) * sum(exposures), time.time()
        for done, (k, i) in enumerate(itertools.product(range(len(tiles)),
                                                        range(plan["layers"])), 1):
            self._hold(stage, xy)
            z = plan["heights"][i]
            st.update(tile=k, layer=i, z=z, phase="moving")
            if i == 0 and plan["moves"]:  # back to the zero layer, then on to the tile
                to_z(value=z)
                xy = self._tile_xy(start, plan["moves"][k])
                _move_xy(stage, xy)
            frame = self._layer_frame(plan, i, tiles[k])
            if frame.any():  # else there is nothing to expose
                to_z(value=z)
                if self._slm.has_light:  # dark until exposed; the DMD settles during the wait
                    self._slm.show(frame, source=f"print:{i}")
                st["phase"] = "waiting"
                self._wait(req.waitMs)
                st["phase"] = "exposing"
                self._expose(frame, exposures[i], i)
                lit_ms += exposures[i]
            left_ms -= exposures[i]
            overhead = (time.time() - t0 - lit_ms / 1000) / done
            st.update(done=done, remaining_s=left_ms / 1000 + (st["total"] - done) * overhead)
        st["phase"] = "moving"
        if req.returnZ:
            to_z(value=plan["z_start"])
            st["z"] = plan["z_start"]
        if plan["moves"]:
            _move_xy(stage, start)

    def _print_vat(self, plan: Dict):
        """All layers in a vat with a film as its floor: the layer hardens between the film and
        the part, and the lift peels it off the film and lets resin flow in. Z never goes below
        the first layer, waits lifted while paused, and ends at z_top. The test squares
        (testGapUm) stay down until the last of their layers."""
        req, st, stage, up = plan["req"], self._state, plan["stage"], plan["sign"]
        xy = self._print_xy(plan)

        def z_to(z, um_s, phase):
            st.update(z=z, phase=phase)
            self._z_to(stage, req.axis, z, um_s)

        lifted, at_film = plan["z_start"] + up * req.liftUm, False
        z_to(lifted, req.liftSpeedUmS, "lifting")
        for i, z in enumerate(plan["heights"]):
            if not at_film:  # after a pause up first: X and Y do not move near the film
                self._hold(stage, xy, partial(z_to, lifted, req.liftSpeedUmS, "lifting"))
            st["layer"] = i
            frame = self._layer_frame(plan, i)
            if frame.any():  # else there is nothing to expose
                if not at_film:
                    z_to(z + up * min(req.approachUm, req.liftUm), req.returnSpeedUmS, "lowering")
                    z_to(z, req.approachSpeedUmS, "lowering")
                    at_film = True
                if self._slm.has_light:  # dark until exposed
                    self._slm.show(frame, source=f"print:{i}")
                st["phase"] = "waiting"  # for the resin to flow out and the film to lie flat
                self._wait(plan["waits_ms"][i])
                st["phase"] = "exposing"
                self._expose(frame, plan["exposures_ms"][i], i)
                if not req.testGapUm:
                    st["phase"] = "waiting"
                    self._wait(req.restMs)
                    lifted, at_film = z + up * req.liftUm, False
                    z_to(lifted, req.liftSpeedUmS, "lifting")
            st.update(done=i + 1, remaining_s=sum(plan["layer_s"][i + 1:]))
        if at_film:
            self._wait(req.restMs)
        z_to(plan["z_top"], req.liftSpeedUmS, "lifting")

    def _z_to(self, stage, axis: str, z: float, um_s: float) -> None:
        """Z to ``z`` (user frame) at µm/s, back when the stage reads that it stands there: the
        next move, the other way, must not meet a running motor. The move itself does not
        block: a stop halts it on its way to the film, and a driver that gives up waiting for a
        slow move is noticed. RuntimeError if it does not arrive."""
        if self._stop.is_set():
            raise InterruptedError
        here = float(stage.getPosition()[axis])
        speed = _motor_speed(stage, axis, um_s)
        stage.move(value=z, axis=axis, is_absolute=True, is_blocking=False, speed=speed)
        um_s = speed * abs((getattr(stage, "stepSizes", None) or {}).get(axis) or 1)
        still = due = time.time() + abs(z - here) / um_s
        while True:
            if self._stop.wait(0.05):
                stage.forceStop(axis)
                raise InterruptedError
            last, here = here, float(stage.getPosition()[axis])
            if abs(here - last) > 0.3:
                still = max(due, time.time())
            elif abs(here - z) <= ARRIVED_UM:
                return
            elif time.time() - still > STANDSTILL_S:
                raise RuntimeError(f"{axis} did not arrive: it reads {here:.1f} µm instead of "
                                   f"{z:.1f} µm")

    def _wait(self, ms: float) -> None:
        if self._stop.wait(ms / 1000.0):
            raise InterruptedError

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

    def _hold(self, stage, xy: Dict, lift=lambda: None) -> None:
        """Between layers: stop, or hold while paused and put X/Y back afterwards (after
        ``lift``, which puts Z back)."""
        if self._stop.is_set():
            raise InterruptedError
        if not self._pause.is_set():
            return
        self._state.update(paused=True, phase="paused")
        while self._pause.is_set():
            if self._stop.wait(0.2):
                raise InterruptedError
        self._state["paused"] = False
        lift()
        _move_xy(stage, xy)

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
