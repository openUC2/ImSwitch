"""Slide scanner: tray overview, tissue sections, one run of the experiment engine.

A thin layer over what exists: the StageMap's prescan and tissue finder
(``startPrescan``, ``detectTissue``), the run engine and its saving
(``ExperimentController.startWellplateExperiment``), the objective turret. Its
own parts: the overview camera, whose snapshots are placed and stitched into a
tray picture in stage µm (``model/overview_camera.py``), and the plan that turns
the sections found into one run (``model/slide_scan.py``).
Frontend: ``components/slidescanner``; docs: ``docs/SLIDE_SCANNER.md``.
"""
import base64
import json
import os
import threading
import time
from contextlib import contextmanager
from datetime import datetime
from typing import Dict, List, Optional

import cv2
import numpy as np
from fastapi import HTTPException
from pydantic import BaseModel, Field

from imswitch.imcommon.model import APIExport, dirtools, initLogger
from imswitch.imcontrol.model import configfiletools
from imswitch.imcontrol.model import overview_camera as oc
from imswitch.imcontrol.model import overview_stitch as ovs
from imswitch.imcontrol.model import slide_scan
from imswitch.imcontrol.model.managers.positioners.PositionerManager import StageLimitError
from imswitch.imcontrol.model.SetupInfo import ExperimentInfo
from ..basecontrollers import ImConWidgetController
from ..busy import busy_reasons, stop_live_map
from ..lights import LightError, light_back, light_names, light_on, light_range, only_light
from .experiment_controller.models import Experiment


class OverviewCalibration(BaseModel):
    pixels: List[List[float]] = Field(..., description="[[u, v], ...] clicked in the snapshot (px)")
    stage: List[List[float]] = Field(..., description="[[x, y], ...] stage µm of the same points, "
                                                      "e.g. the corners of the slide slots")
    stageX: float = Field(..., description="Stage X when the snapshot was taken")
    stageY: float = Field(..., description="Stage Y when the snapshot was taken")
    width: int = 0
    height: int = 0


class StageCalibration(BaseModel):
    # 5 x 4 gave the same model as 17 x 12 on the FRAME (2026-12-17), 4 x 4 too few matches
    columns: int = Field(6, ge=3, le=30, description="Stage positions along X")
    rows: int = Field(5, ge=3, le=30, description="Stage positions along Y")
    exposureMs: Optional[float] = Field(None, gt=0, description="Overview camera exposure, also for "
                                                                "the captures; None: the longest that "
                                                                "keeps the white background below "
                                                                "saturation")
    speed: Optional[float] = Field(None, gt=0, description="XY speed (the stage's unit), also for "
                                                           "the captures; None: the setup's "
                                                           "experiment.scanSpeedXY, else the stage's own")


class OverviewAnchor(BaseModel):
    pictureX: float = Field(..., description="Where the tray picture shows a detail (stage µm)")
    pictureY: float
    stageX: float = Field(..., description="Stage position that puts this detail under the objective")
    stageY: float


class OverviewLight(BaseModel):
    name: str = Field("", description="One of getSlideScannerInfo's overviewLights; empty: the "
                                      "lights stay as they are")
    value: float = Field(255.0, description="Its intensity, up to its max")


class TrayCapture(BaseModel):
    slots: List[int] = Field(default_factory=lambda: [1, 2, 3, 4])


class FocusRequest(BaseModel):
    x: float = Field(..., description="Stage X of tissue on the slide (µm)")
    y: float
    profile: slide_scan.ScanProfile = Field(..., description="The scan it is for: its light, "
                                                             "exposure and focus range are used")


def _jpeg(img: np.ndarray, quality: int = 85) -> str:
    """base64 JPEG of an RGB or grey frame; 12/16 bit stretched to its 99.8th percentile."""
    if img.dtype != np.uint8:
        top = float(np.percentile(img, 99.8)) or 1.0
        img = np.clip(img.astype(np.float32) * (255.0 / top), 0, 255).astype(np.uint8)
    if img.ndim == 3 and img.shape[2] >= 3:
        img = cv2.cvtColor(np.ascontiguousarray(img[..., :3]), cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise HTTPException(status_code=500, detail="Could not encode the image.")
    return base64.b64encode(buf.tobytes()).decode("ascii")


class SlideScannerController(ImConWidgetController):
    """Overview camera (snapshot, calibration, tray picture), scan plan and start."""

    UPP = 50.0         # µm per pixel of the tray picture; the tissue finder works at 50
    MARGIN_UM = 1000.0  # around the slots; every millimetre more can cost positions
    ARRIVED_UM = 50.0   # a position reading this close to the target is believed
    SATURATED_SHARE = 0.005  # of the picture may saturate: reflections on glass edges and metal
    STANDSTILL_S = 1.5  # no change of the reading for this long: the stage has stopped
    EXPOSURE_S = 0.5    # until a webcam's frames have a new exposure
    Z_TOLERANCE_UM = 50.0  # an overview this far off its calibrated Z is still the same picture
    Z_WARN_UM = 200.0   # Z this far from the calibration's: a double-click in the live overview lands off
    AUTO_EXPOSURE_S = 2.0  # a webcam that sets its own exposure has followed the new light by then
    # Lining the overview up with the microscope's own pictures (alignOverviewWithMicroscope).
    # FRAME, 2026-12-21: a 4x scan of 9 x 16 mm with pen marks scored 0.98 on the overview,
    # nowhere else 1 mm or more away above 0.60; the overview was 2.3 mm off.
    ALIGN_SEARCH_UM = 10000.0  # how far off the overview may be
    MATCH_SCORE = 0.6          # correlation the microscope's picture must reach on the overview
    MATCH_MARGIN = 0.1         # ... and by this much more than anywhere 1 mm or more away

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._logger = initLogger(self)
        self._capturing = False
        self._calibration = {"running": False}     # the last run of calibrateOverviewWithStage

    def isSlideScannerBusy(self) -> bool:
        """The tray overview or the focus of a slide moves the stage and takes pictures now."""
        return self._capturing

    # -- instrument --------------------------------------------------------------------------
    def _ctrl(self, name):
        try:
            return self._master.getController(name)
        except Exception:
            return None

    def _stage(self):
        names = self._master.positionersManager.getAllDeviceNames()
        if not names:
            raise HTTPException(status_code=409, detail="No stage in this setup.")
        return self._master.positionersManager[names[0]]

    def _overviewCameraName(self) -> Optional[str]:
        """experiment.overviewCameraName of the setup, else a detector named ObservationCamera."""
        names = self._master.detectorsManager.getAllDeviceNames()
        preferred = getattr(getattr(self._master, "experimentManager", None),
                            "overviewCameraName", None)
        return next((n for n in (preferred, "ObservationCamera") if n and n in names), None)

    def _overviewCamera(self):
        name = self._overviewCameraName()
        if name is None:
            raise HTTPException(status_code=409, detail="No overview camera in this setup "
                                "(experiment.overviewCameraName).")
        return self._master.detectorsManager[name]

    @staticmethod
    def _newFrame(det, timeout: float) -> Optional[np.ndarray]:
        """A frame exposed after now: the frame counter advanced twice (a camera
        without one: the frame half a second later). None after ``timeout`` s."""
        n0, t0 = None, time.time()
        while time.time() - t0 < timeout:
            try:
                frame, n = det.getLatestFrame(returnFrameNumber=True)
            except TypeError:
                frame, n = det.getLatestFrame(), None
            if frame is not None and getattr(frame, "size", 0):
                if n is None or n < 0:
                    if time.time() - t0 > 0.5:
                        return np.array(frame)
                elif n0 is None:
                    n0 = n
                elif n >= n0 + 2:
                    return np.array(frame)
            time.sleep(0.02)
        return None

    def _grab(self, det, timeout: float = 5.0) -> np.ndarray:
        """A frame exposed after the last move; a stalled camera is started once."""
        frame = self._newFrame(det, timeout)
        if frame is None:
            self._logger.warning("The overview camera sends no new frames: starting it")
            try:
                det.startAcquisition()
            except Exception as e:
                self._logger.warning(f"Could not start the overview camera: {e}")
            frame = self._newFrame(det, timeout)
        if frame is None:
            raise HTTPException(status_code=503, detail="The overview camera sends no new frames.")
        return frame

    def lookAtLenses(self):
        """(a new frame of the overview camera as it is, lights untouched; the pixels of the optical axis at the
        sample and of the place 1 mm further in X, None without a calibration of that camera)."""
        frame, mapping = self._grab(self._overviewCamera()), self._mapping()
        if mapping is None:
            return frame, None
        x, y, w = np.linalg.inv(mapping["M"]) @ ((0.0, 1000.0), (0.0, 0.0), (1.0, 1.0))
        return frame, tuple(zip(x / w, y / w))

    def _calibrationFile(self) -> str:
        return os.path.join(dirtools.UserFileDirs.Root, "slidescanner", "overview_camera.json")

    def _mapping(self) -> Optional[Dict]:
        """The overview camera's mapping pixel -> stage µm (stage at 0, 0), the newer of the
        FRAME calibration's overview step and the points clicked in this app; None: none."""
        camera, found = self._overviewCameraName(), []
        result = (getattr(self._setupInfo, "frameCalibration", None) or {}).get("result") or {}
        overview = result.get("overview") or {}
        if camera and overview.get("H") and overview.get("camera") in (None, camera):
            try:   # FRAME calibration: H maps (plate point - stage position) -> pixel
                M = np.linalg.inv(np.asarray(overview["H"], np.float64))
                found.append({"M": M / M[2, 2], "source": "FRAME calibration",
                              "rmsPx": overview.get("rmsPx"),
                              "timestamp": result.get("timestamp") or ""})
            except (np.linalg.LinAlgError, ValueError):
                pass
        try:
            with open(self._calibrationFile()) as f:
                own = json.load(f)
            if camera and own.get("camera") == camera:
                own["M"] = np.asarray(own["M"], np.float64)
                own.setdefault("source", "points clicked in the slide scanner")
                if own.get("model"):
                    own["model"] = self._inTodaysFrame(oc.CameraModel.from_dict(own["model"]),
                                                       own.get("stageOffset"))
                found.append(own)
        except (OSError, ValueError, KeyError):
            pass
        return max(found, key=lambda m: m.get("timestamp") or "", default=None)

    def _inTodaysFrame(self, model: oc.CameraModel, then) -> oc.CameraModel:
        """A model stored with the stage offset ``then``, in the stage's frame of today: a
        new FRAME calibration or another setup moves the stage's origin, and with it the
        coordinates of every slide, but not the camera."""
        try:
            now = self._stageOffset(self._stage())
        except HTTPException:
            now = None
        if not then or not now:
            return model
        dx, dy = then[0] - now[0], then[1] - now[1]
        return model.shifted(dx, dy) if max(abs(dx), abs(dy)) > 0.01 else model

    def _objectives(self) -> Dict:
        """getstatus of the turret plus each configured slot's field of view (µm)."""
        objective = self._ctrl("Objective")
        try:
            status = objective.getstatus() if objective is not None else {}
        except Exception as e:
            self._logger.warning(f"Objective status unavailable: {e}")
            status = {}
        fov = status.get("FOV") or self._cameraField()
        current = status.get("currentObjective")
        px = status.get("availableObjectivePixelSizes") or []
        mags = status.get("availableObjectiveMagnifications") or []
        names = status.get("availableObjectivesNames") or []
        foci = status.get("availableObjectiveZPositions") or []
        configured = status.get("slotConfigured") or []

        def at(values, i):
            return values[i] if i is not None and 0 <= i < len(values) and values[i] else 0

        slots = []
        for k in range(max(len(mags), len(names))):
            if k < len(configured) and not configured[k]:
                continue
            ratio = 1.0                 # field of slot k from the current one's
            if at(px, k) and at(px, current):
                ratio = px[k] / px[current]
            elif at(mags, k) and at(mags, current):
                ratio = mags[current] / mags[k]
            slots.append({"slot": k, "name": at(names, k) or f"Slot {k + 1}",
                          "magnification": at(mags, k), "focusZ": float(at(foci, k)),
                          "fov": {"x": fov[0] * ratio, "y": fov[1] * ratio}})
        if not slots:   # no turret: the camera's field as one "objective"
            slots = [{"slot": 0, "name": "Objective", "magnification": 0, "focusZ": 0.0,
                      "fov": {"x": fov[0], "y": fov[1]}}]
            current = 0
        return {"current": current, "slots": slots}

    def _cameraField(self):
        det = getattr(self._ctrl("Experiment"), "mDetector", None)
        try:   # shape is (width, height)
            px = float(det.pixelSizeUm[-1]) or 1.0
            return float(det.shape[0]) * px, float(det.shape[1]) * px
        except Exception:
            return 1000.0, 1000.0

    def _instrument(self, slot: int) -> slide_scan.Instrument:
        objectives = self._objectives()
        entry = next((o for o in objectives["slots"] if o["slot"] == slot), None)
        if entry is None:
            raise HTTPException(status_code=400, detail=f"No objective in slot {slot + 1}.")
        experiment = self._ctrl("Experiment")
        det = getattr(experiment, "mDetector", None)
        try:
            width_px = float(det.shape[0])
        except Exception:
            width_px = 1000.0
        seconds = slide_scan.SECONDS_PER_FIELD
        try:   # as fast as it scanned lately
            pace = experiment.getExperimentRuns(limit=1).get("pace")
            seconds = pace["moveS"] + pace["imageS"] if pace else seconds
        except Exception:
            pass
        fov = (entry["fov"]["x"], entry["fov"]["y"])
        focus_z = {o["slot"]: o["focusZ"] for o in objectives["slots"]}
        z = float(self._stage().getPosition().get("Z", 0.0))
        return slide_scan.Instrument(
            fov=fov, pixel_um=fov[0] / width_px, magnification=entry["magnification"] or 10.0,
            z=z + slide_scan.focus_shift(focus_z, objectives["current"], slot),
            sources=list(self._master.lasersManager.getAllDeviceNames()),
            rgb=bool(getattr(det, "isRGB", False)), seconds_per_field=float(seconds),
            slot=slot, focus_z=focus_z)

    # -- API ---------------------------------------------------------------------------------
    @APIExport()
    def getSlideScannerInfo(self) -> Dict:
        """Tray slots (stage µm), objectives with their field, the lights a scan can use, and
        the overview camera: its name, whether and how it is calibrated, anchored: the pixel
        under the objective is known too (see anchorOverviewCamera), its light (see
        setOverviewLight; overviewLights: the ones to choose from) and lightChanged: its white
        reference was taken in another light."""
        def lights(names):
            return [{"name": name, "min": low, "max": high} for name in names
                    for low, high in [light_range(self._master, name)]]

        mapping, light = self._mapping(), self._overviewLight()
        det = getattr(self._ctrl("Experiment"), "mDetector", None)
        problems = self._overviewProblems(mapping) if mapping is not None else []
        return {
            "tray": {"name": slide_scan.TRAY_NAME, "slots": slide_scan.SLOTS},
            "camera": getattr(det, "name", None),   # the camera that scans
            "objectives": self._objectives(),
            "lights": lights(self._master.lasersManager.getAllDeviceNames()),
            "overviewLights": lights(light_names(self._master)),
            "rgb": bool(getattr(det, "isRGB", False)),
            "overviewCamera": {
                "name": self._overviewCameraName(),
                "light": light,
                "lightChanged": bool(mapping and mapping.get("white") and mapping.get("light") != light),
                "calibrated": mapping is not None,
                "anchored": bool(mapping and mapping.get("anchored", True)),
                **({k: mapping.get(k) for k in ("source", "timestamp", "rmsUm", "rmsPx", "nPoints", "z")}
                   if mapping else {}),
                "size": self._calibratedSize(mapping) if mapping else None,
                "problems": problems,
            },
        }

    @staticmethod
    def _calibratedSize(mapping) -> Optional[List[int]]:
        """[w, h] of the frames a calibration was taken with; None when it does not say."""
        model = mapping.get("model")
        if model is not None:
            return [int(model.size[0]), int(model.size[1])]
        if mapping.get("width") and mapping.get("height"):
            return [int(mapping["width"]), int(mapping["height"])]
        return None

    def _overviewProblems(self, mapping) -> List[str]:
        """What keeps an overview from being taken now, as the capture would say it; reads the
        camera's last frame and the stage, moves nothing."""
        problems, model = [], mapping.get("model")
        try:
            frame = self._overviewCamera().getLatestFrame()
            if model is not None and frame is not None and getattr(frame, "size", 0):
                problems.append(self._sizeProblem(model.size, (frame.shape[1], frame.shape[0])))
            problems.append(self._zProblem(self._stage(), mapping.get("z")))
        except Exception as e:      # a camera or stage that cannot answer: the capture says why
            self._logger.debug(f"Overview readiness not checked: {e}")
        return [p for p in problems if p]

    @staticmethod
    def _sizeProblem(calibrated, size) -> Optional[str]:
        """Why frames of ``size`` (w, h) do not fit a calibration taken at ``calibrated``."""
        if not calibrated or tuple(size) == tuple(calibrated):
            return None
        return (f"The overview camera sends {size[0]} x {size[1]} px, its calibration was taken at "
                f"{calibrated[0]} x {calibrated[1]} px. A webcam that the setup does not give a size "
                f"opens at 640 x 480: set captureWidth {calibrated[0]} and captureHeight "
                f"{calibrated[1]} in the overview camera's managerProperties and restart ImSwitch, "
                "or calibrate again at this size.")

    def _zProblem(self, stage, z_cal) -> Optional[str]:
        """Why an overview cannot move Z to the Z of its calibration by itself (None: it can,
        or Z is there). It only moves Z away from the objective, so it must know which way
        that is."""
        if z_cal is None:
            return None
        z = float(stage.getPosition().get("Z", 0.0))
        if abs(z - z_cal) <= self.Z_TOLERANCE_UM:
            return None
        here = f"The overview camera was calibrated with Z at {z_cal:.0f} µm, the stage stands at {z:.0f} µm"
        if not getattr(stage, "zTowardSampleKnown", False):
            return (f"{here}. The overview moves Z there by itself only away from the objective, and "
                    "this setup does not say which way that is (the stage's zTowardSample, which the "
                    f"FRAME calibration measures): move Z to {z_cal:.0f} µm first.")
        if (z_cal - z) * stage.zTowardSign > 0:
            return (f"{here}: getting there moves the objective towards the sample, which the overview "
                    f"does not do by itself. Move Z to {z_cal:.0f} µm first.")
        return None

    @APIExport(requestType="POST")
    def setOverviewLight(self, light: OverviewLight) -> Dict:
        """Choose the light for overview pictures (snapOverviewCamera, captureTrayOverview,
        calibrateOverviewWithStage): it goes on and every other light off while they are
        taken, then all as before. Saved in the setup (experiment.overviewLight); switches
        nothing now. The exposure and the white reference belong to the old light: calibrate
        the overview camera again."""
        if light.name:
            if light.name not in light_names(self._master):
                raise HTTPException(status_code=404, detail=f"No light {light.name!r} in this setup.")
            high = light_range(self._master, light.name)[1]
            if not 0 < light.value <= high:
                raise HTTPException(status_code=422, detail=f"{light.name} needs an intensity above 0 and "
                                    f"up to {high:g}.")
        if getattr(self._setupInfo, "experiment", None) is None:
            self._setupInfo.experiment = ExperimentInfo()
        self._setupInfo.experiment.overviewLight = light.model_dump() if light.name else None
        try:
            configfiletools.saveSetupInfo(configfiletools.loadOptions()[0], self._setupInfo)
        except Exception as e:
            self._logger.warning(f"Could not save the overview light in the setup file: {e}")
        return {"light": self._overviewLight()}

    def _overviewLight(self) -> Optional[Dict]:
        """{"name", "value"} of the setup's experiment.overviewLight, None without one."""
        light = getattr(getattr(self._setupInfo, "experiment", None), "overviewLight", None) or {}
        return {"name": light["name"], "value": float(light.get("value", 255))} if light.get("name") else None

    @contextmanager
    def _overviewLit(self, cam):
        """The overview light on and every other light off while pictures are taken, then all as
        before. Without one in the setup the lights stay as they are."""
        light, capturing = self._overviewLight(), self._capturing
        if light is None:
            yield
            return
        self._capturing = True      # nothing may start now and have its light switched
        try:
            with only_light(self._master, light["name"], light["value"], self._logger):
                if self._exposesItself(cam):
                    time.sleep(self.AUTO_EXPOSURE_S)
                yield
        except LightError as e:
            raise HTTPException(status_code=503, detail=str(e))
        finally:
            self._capturing = capturing

    @staticmethod
    def _exposesItself(cam) -> bool:
        try:
            return cam.getParameter("exposure_mode") == "auto"
        except Exception:           # a camera without this parameter
            return False

    def _getReady(self, what: str, camera=False):
        """Stop a live map left running; refuse (409) while anything else runs."""
        stop_live_map(self._master, self._logger, what)
        reasons = busy_reasons(self._master, self._logger, camera=camera)
        if reasons:
            raise HTTPException(status_code=409, detail=f"Busy: {', '.join(reasons)}.")

    @APIExport(runInThreadpool=True)
    def snapOverviewCamera(self) -> Dict:
        """One frame of the overview camera (base64 JPEG) in the overview light (see
        setOverviewLight) with the exposure of its calibration, the stage position it was taken at and, once calibrated, where its
        corners lie in stage µm (TL, TR, BR, BL)."""
        cam = self._overviewCamera()
        if self._overviewLight() is not None:    # it would fall into the pictures of a scan
            self._getReady("the overview snapshot")
        mapping = self._mapping()
        with self._overviewLit(cam), self._overviewSettings(cam, self._stage(), {
                "exposureMs": (mapping or {}).get("exposureMs")}):
            frame = self._grab(cam)
        x, y = self._xy(self._stage())
        out = {"image": _jpeg(frame), "width": int(frame.shape[1]), "height": int(frame.shape[0]),
               "stageX": x, "stageY": y}
        if mapping is not None:
            w, h = frame.shape[1], frame.shape[0]
            corners = self._model(mapping, frame).to_offset([[0, 0], [w, 0], [w, h], [0, h]])
            out["corners"] = (corners + [x, y]).tolist()
        return out

    @APIExport()
    def overviewPixelToStage(self, x: float, y: float, width: int = 0, height: int = 0) -> Dict:
        """The stage position that puts what the overview camera shows at pixel (x, y) under
        the objective, e.g. for a double-click in its live view. (x, y) count in a picture of
        width x height px (a scaled stream); 0: the camera's own size. Moves nothing. Returns
        {"x", "y"} (stage µm) and "warning" when the result may be off: Z stands away from the
        calibration's (the slides are seen at another height), or the camera is not anchored."""
        mapping = self._mapping()
        if mapping is None:
            raise HTTPException(status_code=409, detail="The overview camera is not calibrated: calibrate it "
                                "in the WellPlate app's Overview tab.")
        stage, frame = self._stage(), self._overviewCamera().getLatestFrame()
        if frame is not None and getattr(frame, "size", 0):
            model = self._model(mapping, frame)
        elif mapping.get("model") is not None:
            model = mapping["model"]
        else:
            raise HTTPException(status_code=503, detail="The overview camera sends no frames.")
        w, h = model.size
        if width > 0 and height > 0 and abs(width / height - w / h) > 0.02:
            raise HTTPException(status_code=409, detail=f"The picture is {width} x {height} px, the overview "
                                f"camera's calibration {w} x {h} px: other proportions.")
        sx, sy = (w / width if width > 0 else 1.0), (h / height if height > 0 else 1.0)
        offset = model.to_offset([[x * sx, y * sy]])[0]
        here = stage.getPosition()
        out = {"x": float(here.get("X", 0.0)) + float(offset[0]),
               "y": float(here.get("Y", 0.0)) + float(offset[1])}
        warnings = []
        z, z_cal = float(here.get("Z", 0.0)), mapping.get("z")
        if z_cal is not None and abs(z - z_cal) > self.Z_WARN_UM:
            warnings.append(f"Z stands {abs(z - z_cal) / 1000:.1f} mm from where the overview camera was "
                            f"calibrated (Z {z_cal:.0f} µm): it sees the slides at another height, so the "
                            "stage may stop some mm off.")
        if not mapping.get("anchored", True):
            warnings.append("The overview camera's place is not anchored: the stage may stop some mm off.")
        if warnings:
            out["warning"] = " ".join(warnings)
        return out

    @APIExport(requestType="POST")
    def calibrateOverviewCamera(self, calibration: OverviewCalibration) -> Dict:
        """Fit the overview camera from at least 4 points clicked in one snapshot and their
        stage µm (the corners of the slide slots), the snapshot taken with the stage at
        stageX, stageY. Stored for this camera; it replaces the FRAME calibration's
        overview mapping until that runs again."""
        offsets = np.asarray(calibration.stage, np.float64).reshape(-1, 2) - \
            [calibration.stageX, calibration.stageY]
        try:
            M, rms = ovs.fit_homography(calibration.pixels, offsets)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        record = {"camera": self._overviewCameraName(), "M": M.tolist(), "rmsUm": rms,
                  "nPoints": len(offsets), "width": calibration.width,
                  "height": calibration.height,
                  "timestamp": datetime.now().isoformat(timespec="seconds")}
        self._storeCalibration(record)
        self._logger.info(f"Overview camera calibrated: {len(offsets)} points, {rms:.0f} µm rms")
        return {"success": True, "rmsUm": rms, "nPoints": len(offsets)}

    @APIExport(requestType="POST")
    def captureTrayOverview(self, request: TrayCapture) -> Dict:
        """A picture of the chosen slots from the overview camera, stitched in stage µm and
        made the StageMap's prescan, so detectTissue finds the sections on it. Kept on disk
        for getTrayOverview and the plate map (getOverviewOverlayData).

        Takes as few snapshots as show all of it (overview_camera.capture_positions) and
        drives back after. Slides of the last overview that are not taken again stay in
        the picture as they were."""
        mapping = self._mapping()
        if mapping is None:
            raise HTTPException(status_code=409, detail="The overview camera is not calibrated.")
        self._getReady("the tray overview")
        cam, stage, stage_map = self._overviewCamera(), self._stage(), self._ctrl("StageMap")
        slots = [s for s in slide_scan.SLOTS if s["slot"] in request.slots] or slide_scan.SLOTS
        slides = [self._slideArea(s) for s in slots]
        area = {"minX": min(a["minX"] for a in slides), "maxX": max(a["maxX"] for a in slides),
                "minY": min(a["minY"] for a in slides), "maxY": max(a["maxY"] for a in slides)}
        began = time.time()
        self._capturing = True
        try:
            shots, share, model, usable, white = self._shoot(cam, stage, mapping, slides)
        finally:
            self._capturing = False
        try:
            picture, bounds = oc.stitch(shots, model, self.UPP, area, usable, white)
        except ValueError as e:
            raise HTTPException(status_code=409, detail=str(e))
        now = datetime.now().isoformat(timespec="seconds")
        taken = [s["slot"] for s in slots]
        times = {str(s): now for s in taken}
        # The slides not taken again stay in the picture as they were.
        stored = self._storedOverview()
        old = self._overviewPicture() if stored.get("umPerPx") == self.UPP else None
        kept = [s for s in stored.get("slots", []) if s not in taken] if old is not None else []
        if kept:
            picture, bounds = oc.merge(old, stored["bounds"], picture, bounds, slides, self.UPP)
            before = stored.get("slotTimes") or {}
            times.update({str(s): max(before.get(str(s), stored.get("timestamp")) or "",
                                      stored.get("shiftedAt") or "") for s in kept})
        if stage_map is not None:
            stage_map.setPrescanPicture(picture, bounds, self.UPP, source="overview")
        seconds = round(time.time() - began, 1)
        self._storeOverview(picture, {
            "bounds": bounds, "umPerPx": self.UPP, "slots": sorted(taken + kept),
            "slotTimes": times, "timestamp": now, "shots": len(shots),
            "seconds": seconds, "shown": round(share, 3), "source": mapping["source"],
            "stageOffset": self._stageOffset(stage),
            "anchored": mapping.get("anchored", True)})
        self._logger.info(f"Tray overview from {len(shots)} snapshot(s) in {seconds} s, "
                          f"{100 * share:.0f} % of the slides on usable background")
        return {"success": True, **self._storedOverview(), "image": _jpeg(picture)}

    @APIExport()
    def getTrayOverview(self) -> Dict:
        """The last tray overview, also after a restart: {"available", "image" (base64 JPEG),
        "bounds" (stage µm), "umPerPx", "slots", "timestamp", "shots", "seconds", "shown" (share
        of the slides seen), "anchored", "slotTimes" (when each slide was taken)}."""
        stored = self._storedOverview()
        picture = self._overviewPicture() if stored else None
        if picture is None:
            return {"available": False}
        return {"available": True, **stored, "image": _jpeg(picture)}

    def traySlidePictures(self) -> Dict:
        """The last tray overview cut into its slides, in the form of the plate map's overview
        layer (ExperimentController.getOverviewOverlayData): {slot: {...}}."""
        stored = self._storedOverview()
        picture = self._overviewPicture() if stored else None
        if picture is None:
            return {}
        out, b, upp = {}, stored["bounds"], stored["umPerPx"]
        for s in slide_scan.SLOTS:
            if s["slot"] not in stored["slots"]:
                continue
            a = self._slideArea(s)
            c0, r0 = (max(0, int(round((a[k] - b[k]) / upp))) for k in ("minX", "minY"))
            c1, r1 = (max(0, int(round((a[k] - b[m]) / upp))) for k, m in (("maxX", "minX"), ("maxY", "minY")))
            cut = picture[r0:r1, c0:c1]
            if not cut.size:
                continue
            x, y = b["minX"] + c0 * upp, b["minY"] + r0 * upp
            w, h = cut.shape[1] * upp, cut.shape[0] * upp
            out[str(s["slot"])] = {
                "slotId": str(s["slot"]), "slotName": f"Slide {s['slot']}", "imageBase64": _jpeg(cut),
                "imageMimeType": "image/jpeg", "source": "tray overview",
                "updatedAt": max((stored.get("slotTimes") or {}).get(str(s["slot"]), stored["timestamp"]),
                                 stored.get("shiftedAt") or ""),
                "stageBounds": {"minX": x, "maxX": x + w, "minY": y, "maxY": y + h, "width": w, "height": h}}
        return out

    def _overviewFile(self, ending: str) -> str:
        return os.path.join(os.path.dirname(self._calibrationFile()), "tray_overview." + ending)

    def _storeOverview(self, picture, info: Dict):
        os.makedirs(os.path.dirname(self._overviewFile("json")), exist_ok=True)
        cv2.imwrite(self._overviewFile("png"), picture[..., ::-1] if picture.ndim == 3 else picture)
        with open(self._overviewFile("json"), "w") as f:
            json.dump(info, f, indent=1)

    @staticmethod
    def _stageOffset(stage) -> Optional[List[float]]:
        """[X, Y] offset between the stage's device and user frame."""
        if not hasattr(stage, "getStageOffsetAxis"):
            return None
        return [float(stage.getStageOffsetAxis(axis)) for axis in ("X", "Y")]

    def _storedOverview(self) -> Dict:
        """The last overview's record, its bounds in today's user frame: with another stage
        offset (a new calibration, another setup) the same slides have other coordinates."""
        try:
            with open(self._overviewFile("json")) as f:
                stored = json.load(f)
        except (OSError, ValueError):
            return {}
        then, now = stored.get("stageOffset"), self._stageOffset(self._stage())
        if then and now:
            dx, dy = then[0] - now[0], then[1] - now[1]
            b = stored["bounds"]
            stored["bounds"] = {"minX": b["minX"] + dx, "maxX": b["maxX"] + dx,
                                "minY": b["minY"] + dy, "maxY": b["maxY"] + dy}
        return stored

    def _overviewPicture(self) -> Optional[np.ndarray]:
        picture = cv2.imread(self._overviewFile("png"), cv2.IMREAD_COLOR)
        return None if picture is None else picture[..., ::-1]

    def _slideArea(self, slot: Dict) -> Dict:
        """A slot with the margin the slides' ends and the holder's edge need. Neighbouring
        slots are 3 mm apart."""
        m = self.MARGIN_UM
        return {"minX": slot["x"] - slot["width"] / 2 - m, "maxX": slot["x"] + slot["width"] / 2 + m,
                "minY": slot["y"] - slot["height"] / 2 - m, "maxY": slot["y"] + slot["height"] / 2 + m}

    def _shoot(self, cam, stage, mapping, slides):
        """Snapshots [(frame, stage XY)] that show ``slides``, the share of them on usable
        background, and the model, usable pixels and white reference to stitch them with.
        Light, Z, exposure and stage go back to where they were."""
        start = here = self._xy(stage)
        shots = []
        usable, white = self._references(mapping)
        with self._overviewLit(cam), self._overviewSettings(cam, stage, mapping):
            frame = self._grab(cam)
            model = self._model(mapping, frame)
            try:
                positions, share = oc.capture_positions(model, slides, start, usable, self._travel(stage))
            except ValueError as e:
                raise HTTPException(status_code=409, detail=str(e))
            try:
                for target in positions:
                    if target != here:
                        here = self._moveXY(stage, target, mapping.get("speed"))
                        frame = self._grab(cam)
                    shots.append((frame, here))
            except StageLimitError as e:
                raise HTTPException(status_code=409, detail=str(e))
            finally:
                if here != start:
                    try:
                        self._moveXY(stage, start, mapping.get("speed"))
                    except Exception as e:
                        self._logger.warning(f"Could not return the stage after the overview: {e}")
        return shots, share, model, usable, white

    # -- stage, camera settings and references of the overview ---------------------------------
    @staticmethod
    def _xy(stage):
        pos = stage.getPosition()
        return float(pos.get("X", 0.0)), float(pos.get("Y", 0.0))

    def _moveXY(self, stage, target, speed=None):
        """Move, wait for the stage to read its target, and return the reading. A combined
        XY move comes back when its first axis is done, with the other still on its way
        (FRAME, 2026-12-15), and the board now and then reports one axis' position as
        another's (A read as Y: a frame 30 mm off). Gives up only when the reading stands
        still: the next move, the way back included, must not meet a running motor, which
        lost 54 mm of steps in such a reversal."""
        stage.move(tuple(target), "XY", is_absolute=True, is_blocking=True,
                   **({"speed": speed} if speed else {}))
        last, still = None, time.time()
        while time.time() - still < self.STANDSTILL_S:
            here = self._xy(stage)
            if max(abs(here[0] - target[0]), abs(here[1] - target[1])) <= self.ARRIVED_UM:
                return here
            if last is None or max(abs(here[0] - last[0]), abs(here[1] - last[1])) > 1.0:
                last, still = here, time.time()
            time.sleep(0.05)
        raise HTTPException(status_code=409, detail="The stage did not arrive: it reads X %.0f, Y %.0f µm "
                            "instead of X %.0f, Y %.0f µm." % (*here, *target))

    @contextmanager
    def _overviewSettings(self, cam, stage, mapping):
        """The calibration's Z and exposure for the time of a capture, then the old ones. Z
        only ever moves away from the objective here; the way back ends where it started."""
        z, z_cal = float(stage.getPosition().get("Z", 0.0)), mapping.get("z")
        exposure, moved, before = mapping.get("exposureMs"), False, None
        problem = self._zProblem(stage, z_cal)
        if problem:
            raise HTTPException(status_code=409, detail=problem)
        try:
            if z_cal is not None and abs(z - z_cal) > self.Z_TOLERANCE_UM:
                moved = True
                stage.move(z_cal, "Z", is_absolute=True, is_blocking=True)
            if exposure:
                before = cam.getParameter("exposure")
                self._setExposure(cam, exposure, before)
            yield
        finally:
            if before is not None:
                cam.setParameter("exposure", before)
            if moved:
                stage.move(z, "Z", is_absolute=True, is_blocking=True)

    def _setExposure(self, cam, exposure, now=None):
        if exposure != now:
            cam.setParameter("exposure", exposure)
            time.sleep(self.EXPOSURE_S)

    @staticmethod
    def _model(mapping, frame) -> oc.CameraModel:
        size = (frame.shape[1], frame.shape[0])
        model = mapping.get("model") or oc.CameraModel.from_pixel_to_offset(mapping["M"], size)
        problem = SlideScannerController._sizeProblem(model.size, size)
        if problem:
            raise HTTPException(status_code=409, detail=problem)
        return model

    def _references(self, mapping):
        """(usable pixels, white reference) of a calibration with the stage, else (None, None)."""
        if not mapping.get("white"):
            return None, None
        folder = os.path.dirname(self._calibrationFile())
        white = cv2.imread(os.path.join(folder, mapping["white"]), cv2.IMREAD_COLOR)
        usable = cv2.imread(os.path.join(folder, mapping["usable"]), cv2.IMREAD_GRAYSCALE)
        if white is None or usable is None:
            raise HTTPException(status_code=409, detail="The overview camera's white reference is missing: "
                                "calibrate it again.")
        return usable > 127, white[..., ::-1].astype(np.float32)

    def _storeCalibration(self, record: Dict):
        path = self._calibrationFile()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump(record, f, indent=1)

    # -- calibration with the stage --------------------------------------------------------------
    @APIExport(requestType="POST")
    def calibrateOverviewWithStage(self, request: StageCalibration) -> Dict:
        """Calibrate the overview camera from the slides in the tray: the stage carries them
        through the view on a grid over its XY travel (Z stays), and the details seen again
        after known steps give scale, tilt and distortion; the same frames give the white
        reference, in the overview light (setOverviewLight). Runs in the background, see
        getOverviewCalibrationState. The pixel under the objective is kept from the last
        calibration (else: from anchorOverviewCamera)."""
        cam, stage = self._overviewCamera(), self._stage()
        self._getReady("the overview camera calibration")
        self._capturing = True
        self._calibration = {"running": True, "step": "frames", "done": 0,
                             "total": request.columns * request.rows}
        threading.Thread(target=self._calibrateWithStage, args=(cam, stage, request), daemon=True).start()
        return dict(self._calibration)

    @APIExport()
    def getOverviewCalibrationState(self) -> Dict:
        """Progress of calibrateOverviewWithStage: running, step, done / total, then result or error."""
        return dict(self._calibration)

    @APIExport()
    def stopOverviewCalibration(self) -> Dict:
        """Stop calibrateOverviewWithStage after the current frame; nothing is stored."""
        self._calibration["stop"] = True
        return dict(self._calibration)

    def _calibrateWithStage(self, cam, stage, request):
        state = self._calibration
        try:
            state["result"] = self._runStageCalibration(cam, stage, request, state)
            state["step"] = "done"
        except Exception as e:
            state["error"] = str(getattr(e, "detail", None) or e)
            self._logger.warning(f"Overview camera calibration failed: {state['error']}")
        finally:
            self._capturing = False
            state["running"] = False

    def _runStageCalibration(self, cam, stage, request, state) -> Dict:
        old = self._mapping()
        start, z = self._xy(stage), float(stage.getPosition().get("Z", 0.0))
        exposure = request.exposureMs
        speed = request.speed or getattr(getattr(self._master, "experimentManager", None), "scanSpeedXY", None)
        motion, frames, stages = oc.StageMotion(), [], []
        x0, x1, y0, y1 = self._travel(stage)
        try:
            now = cam.getParameter("exposure") if hasattr(cam, "getParameter") else None
            with self._overviewLit(cam), self._overviewSettings(cam, stage, {"exposureMs": exposure or now}):
                if exposure is None and now is not None:
                    self._moveXY(stage, ((x0 + x1) / 2, (y0 + y1) / 2), speed)
                    exposure = self._fitExposure(cam)
                for j, y in enumerate(np.linspace(y0, y1, request.rows)):
                    xs = np.linspace(x0, x1, request.columns)
                    for x in (xs if j % 2 == 0 else xs[::-1]):
                        if state.get("stop"):
                            raise RuntimeError("Stopped.")
                        here = self._moveXY(stage, (float(x), float(y)), speed)
                        frame = self._grab(cam)
                        motion.add(frame, here)
                        frames.append(frame)
                        stages.append(here)
                        state["done"] += 1
        finally:
            try:
                self._moveXY(stage, start, speed)
            except Exception as e:
                self._logger.warning(f"Could not return the stage after the calibration: {e}")
        state["step"] = "fit"
        model, report = oc.fit_from_motion(*motion.pairs(), motion.size)
        if old is not None:      # same pixel under the objective as before
            under = self._model(old, frames[0]).to_pixel([[0.0, 0.0]])
            model = model.shifted(*(-model.to_offset(under)[0]))
        inner = 4000.0      # within the slots: clear of the holder's edges
        slots = slide_scan.SLOTS
        white, usable = oc.white_reference(frames, stages, model, {
            "minX": min(s["x"] - s["width"] / 2 for s in slots) + inner,
            "maxX": max(s["x"] + s["width"] / 2 for s in slots) - inner,
            "minY": min(s["y"] - s["height"] / 2 for s in slots) + inner,
            "maxY": max(s["y"] + s["height"] / 2 for s in slots) - inner})
        x0, x1, y0, y1 = oc.usable_box(model, usable)      # raises when there is no white at all
        folder = os.path.dirname(self._calibrationFile())
        os.makedirs(folder, exist_ok=True)
        cv2.imwrite(os.path.join(folder, "overview_white.png"),
                    np.clip(white, 0, 255).astype(np.uint8)[..., ::-1])
        cv2.imwrite(os.path.join(folder, "overview_usable.png"), usable.astype(np.uint8) * 255)
        record = {"camera": self._overviewCameraName(), "source": "stage motion",
                  "timestamp": datetime.now().isoformat(timespec="seconds"),
                  "width": model.size[0], "height": model.size[1], "z": z, "exposureMs": exposure,
                  "light": self._overviewLight(), "speed": speed,
                  "anchored": old is not None and old.get("anchored", True),
                  "white": "overview_white.png", "usable": "overview_usable.png", **report,
                  "nPoints": report["nInliers"]}
        self._storeModel(record, model)
        self._logger.info(f"Overview camera calibrated with the stage: {report['nInliers']} details, "
                          f"{report['rmsUm']:.0f} µm rms")
        return {**report, "frames": len(frames), "anchored": record["anchored"],
                "usableMm": [round((x1 - x0) / 1000, 1), round((y1 - y0) / 1000, 1)]}

    def _fitExposure(self, cam) -> Optional[float]:
        """The camera's exposure, shortened or lengthened until the brightest channel of the
        picture just does not saturate (glass edges and metal may). It is set and returned;
        the old one comes back with the calibration's end (_overviewSettings)."""
        exposure = cam.getParameter("exposure")
        if not isinstance(exposure, (int, float)) or exposure <= 0 or self._exposesItself(cam):
            return exposure
        longer = True
        for _ in range(14):
            brightest = np.atleast_3d(self._grab(cam)).max(axis=2)
            if (brightest >= 250).mean() > self.SATURATED_SHARE:
                exposure, longer = exposure * 0.8, False
            elif longer and np.percentile(brightest, 98) < 170:
                exposure *= 1.25
            else:
                break
            self._setExposure(cam, exposure)
        return round(float(exposure), 2)

    def _storeModel(self, record, model):
        """Store ``model`` (in today's stage frame) with the stage offset of that frame."""
        M = np.linalg.inv(model.H)
        self._storeCalibration({**record, "model": model.to_dict(), "M": (M / M[2, 2]).tolist(),
                                "stageOffset": self._stageOffset(self._stage())})

    def _travel(self, stage):
        """(x0, x1, y0, y1) the overview may drive to: the stage's travel limits, else the
        tray. User frame, µm."""
        slots, edge = slide_scan.SLOTS, 500.0
        span = [min(s["x"] - s["width"] / 2 for s in slots), max(s["x"] + s["width"] / 2 for s in slots),
                min(s["y"] - s["height"] / 2 for s in slots), max(s["y"] + s["height"] / 2 for s in slots)]
        limits = stage.getTravelLimitsUser() if hasattr(stage, "getTravelLimitsUser") else {}
        for i, ax in enumerate(("X", "Y")):
            lim = limits.get(ax) or {}
            if lim.get("enabled") and lim.get("min") is not None and lim.get("max") is not None:
                span[2 * i], span[2 * i + 1] = lim["min"] + edge, lim["max"] - edge
        return span

    @APIExport(requestType="POST")
    def anchorOverviewCamera(self, anchor: OverviewAnchor) -> Dict:
        """Put the tray picture where the stage says: a detail the picture shows at
        (pictureX, pictureY) is under the objective at (stageX, stageY). Shifts the whole
        mapping, and the last tray picture with it."""
        mapping = self._stageCalibrated()
        dx, dy = anchor.stageX - anchor.pictureX, anchor.stageY - anchor.pictureY
        self._shiftOverview(mapping, dx, dy)
        return {"success": True, "shiftX": dx, "shiftY": dy}

    @APIExport(requestType="POST")
    def alignOverviewWithMicroscope(self) -> Dict:
        """Line the overview camera up with the microscope: find the microscope's own picture
        of the slides (the last scan, else its prescan) on the last tray overview and shift
        the overview's mapping, and that overview, by the difference. Moves nothing; refuses
        when the match is not clear. {"success", "shiftX", "shiftY" (µm, what the overview
        moved by), "score" (1 = the same picture), "reference" ("last scan" or "prescan")}."""
        mapping = self._stageCalibrated()
        stored = self._storedOverview()
        picture = self._overviewPicture() if stored else None
        if picture is None:
            raise HTTPException(status_code=409, detail="Take an overview first.")
        stage_map = self._ctrl("StageMap")
        found = getattr(stage_map, "microscopePicture", lambda upp: None)(self.UPP)
        if found is None:
            raise HTTPException(status_code=409, detail=(
                "There is no picture from the microscope yet: prescan or scan a part of a slide "
                "with pen marks or tissue edges, then line up again."))
        image, bounds, covered, what = found
        try:
            match = oc.find_shift(picture, stored["bounds"], stored["umPerPx"], image, bounds,
                                  covered, self.ALIGN_SEARCH_UM)
        except ValueError as e:
            raise HTTPException(status_code=409, detail=str(e))
        score, other = match["score"], match["runnerUp"]
        if score < self.MATCH_SCORE or score - other < self.MATCH_MARGIN:
            raise HTTPException(status_code=409, detail=(
                f"The microscope's {what} is not clearly on the overview (match {score:.2f}, "
                f"elsewhere {other:.2f}; {self.MATCH_SCORE:.2f} and a clear lead needed). Prescan "
                f"or scan a part with pen marks or tissue edges, and take the overview of that "
                f"slide again if it is old."))
        dx, dy = -match["dx"], -match["dy"]
        self._shiftOverview(mapping, dx, dy)
        return {"success": True, "shiftX": dx, "shiftY": dy, "score": round(score, 3),
                "reference": what}

    def _stageCalibrated(self) -> Dict:
        mapping = self._mapping()
        if mapping is None or not mapping.get("model"):
            raise HTTPException(status_code=409, detail="Calibrate the overview camera with the stage first.")
        return mapping

    def _shiftOverview(self, mapping: Dict, dx: float, dy: float):
        """Move the overview camera's mapping by (dx, dy) µm, and the last tray picture with
        it: it was placed with the same error. The plate map follows on its next load."""
        model = mapping.pop("model").shifted(dx, dy)
        mapping.pop("M", None)
        self._storeModel({**mapping, "anchored": True,
                          "timestamp": datetime.now().isoformat(timespec="seconds")}, model)
        self._logger.info(f"Overview camera anchored: shifted by X {dx:.0f}, Y {dy:.0f} µm")
        try:
            with open(self._overviewFile("json")) as f:
                info = json.load(f)
        except (OSError, ValueError):
            return
        b = info["bounds"]
        info["bounds"] = {"minX": b["minX"] + dx, "maxX": b["maxX"] + dx,
                          "minY": b["minY"] + dy, "maxY": b["maxY"] + dy}
        info["anchored"] = True
        # the slides are cut from another part of the picture now: their pictures change,
        # and a browser that keys its cache on updatedAt must load them again
        info["shiftedAt"] = datetime.now().isoformat(timespec="seconds")
        with open(self._overviewFile("json"), "w") as f:
            json.dump(info, f, indent=1)
        stage_map = self._ctrl("StageMap")
        if stage_map is not None and getattr(stage_map, "hasOverviewPrescan", lambda: False)():
            stored = self._storedOverview()
            stage_map.setPrescanPicture(self._overviewPicture(), stored["bounds"], stored["umPerPx"],
                                        source="overview")

    @APIExport(requestType="POST")
    def planSlideScan(self, request: slide_scan.PlanRequest) -> Dict:
        """Sections, fields, focus points, time and size of a scan, and the experiment
        (startWellplateExperiment's body) that runs it. Moves nothing."""
        try:
            plan = slide_scan.build_plan(request, self._instrument(request.profile.objectiveSlot),
                                         "plan")
            Experiment(**plan["experiment"])
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        return plan

    @APIExport(requestType="POST")
    def startSlideScan(self, request: slide_scan.PlanRequest) -> Dict:
        """Switch to the profile's objective (with its stored focus) and start the run with
        startWellplateExperiment, which returns after the focus map was measured."""
        self._getReady("the slide scan", camera=True)
        self._useObjective(request.profile.objectiveSlot)
        try:
            plan = slide_scan.build_plan(request, self._instrument(request.profile.objectiveSlot),
                                         datetime.now().strftime("%Y%m%d%H%M%S"))
            experiment = Experiment(**plan["experiment"])
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        result = self._ctrl("Experiment").startWellplateExperiment(experiment)
        return {"slides": plan["slides"], "total": plan["total"], "run": result}

    @APIExport(requestType="POST")
    def focusSlide(self, request: FocusRequest) -> Dict:
        """Drive to a place with tissue and autofocus there with the objective in the beam, in
        the light and with the exposure of the scan; light and exposure are as before after it.
        {"z", "objectiveSlot"}: the ``focus`` of this slide in planSlideScan and startSlideScan.
        409 with the reason when nothing gets sharp; stopAutofocus ends it."""
        experiment, autofocus = self._ctrl("Experiment"), self._ctrl("Autofocus")
        if autofocus is None:
            raise HTTPException(status_code=409, detail="This setup has no autofocus.")
        self._getReady("focusing on a slide", camera=True)
        objectives = self._objectives()
        lens = next((o for o in objectives["slots"] if o["slot"] == objectives["current"]), None)
        if lens is None:
            raise HTTPException(status_code=409, detail="It is not known which objective is in "
                                "the beam: choose one first.")
        magnification = lens["magnification"] or 10.0
        span, step = slide_scan.focus_search(magnification, request.profile.focusRangeUm)
        self._capturing = True
        try:
            self._moveXY(self._stage(), (request.x, request.y))
            with self._scanLit(request.profile):
                z = experiment._autofocus_following_edge(
                    {"af_range": span, "af_resolution": step, "af_two_stage": magnification >= 10,
                     "illuminationChannel": None}, "slide focus")
        finally:
            self._capturing = False
        if z is None:
            raise HTTPException(status_code=409, detail=self._noFocus(autofocus, span))
        self._logger.info(f"Slide focus at X {request.x:.0f}, Y {request.y:.0f}: Z {z:.1f} µm")
        return {"z": float(z), "objectiveSlot": lens["slot"]}

    @staticmethod
    def _noFocus(autofocus, span: float) -> str:
        """Why the last autofocus gave no Z, for the user."""
        status = autofocus.getAutofocusStatus()
        quality = status.get("lastQuality") or {}
        if status.get("state") == "aborted":
            return "The autofocus was stopped."
        if status.get("state") == "error":      # lastQuality is an earlier search's
            return "The autofocus failed: the camera gave no pictures to judge."
        if quality.get("peak_at_edge") and not quality.get("flat"):
            return (f"No focus within ±{span:.0f} µm: it lies above or below. Focus by hand under "
                    "Microscope, then try again.")
        return ("Nothing sharp to see here: is the light on, and is there tissue at this place? "
                "Look under Microscope.")

    @contextmanager
    def _scanLit(self, profile: slide_scan.ScanProfile):
        """The scan's light and exposure for one piece of work, then both as before."""
        det = getattr(self._ctrl("Experiment"), "mDetector", None)
        exposure = profile.exposureMs if profile.exposureMs and det is not None else None
        light = light_on(self._master, {"name": profile.light, "intensity": profile.intensity},
                         self._logger, "Slide focus")
        before = det.getParameter("exposure") if exposure else None
        try:
            if exposure:
                self._setExposure(det, exposure, before)
            yield
        finally:
            if exposure:
                self._setExposure(det, before, exposure)
            light_back(self._master, light, self._logger, "Slide focus")

    def _useObjective(self, slot: int, timeout: float = 60.0):
        objective = self._ctrl("Objective")
        if objective is None or objective.getCurrentObjective()[0] == slot:
            return
        answer = objective.moveToObjective(slot=slot, skipZ=False)
        if isinstance(answer, dict) and answer.get("accepted") is False:
            raise HTTPException(status_code=409, detail=f"Objective slot {slot + 1}: "
                                f"{answer.get('reason')}")
        deadline = time.time() + timeout
        while getattr(objective, "_isMovingObjective", False) and time.time() < deadline:
            time.sleep(0.1)
        if objective.getCurrentObjective()[0] != slot:
            raise HTTPException(status_code=500, detail=f"The turret missed slot {slot + 1}.")
