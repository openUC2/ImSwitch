"""Slide scanner: tray overview, tissue sections, one run of the experiment engine.

A thin layer over what exists: the StageMap's prescan and tissue finder
(``startPrescan``, ``detectTissue``), the run engine and its saving
(``ExperimentController.startWellplateExperiment``), the objective turret. Its
own parts: the overview camera, whose snapshots are placed and stitched into a
tray picture in stage µm (``model/overview_stitch.py``), and the plan that turns
the sections found into one run (``model/slide_scan.py``).
Frontend: ``components/slidescanner``; docs: ``docs/SLIDE_SCANNER.md``.
"""
import base64
import json
import os
import time
from datetime import datetime
from typing import Dict, List, Optional

import cv2
import numpy as np
from fastapi import HTTPException
from pydantic import BaseModel, Field

from imswitch.imcommon.model import APIExport, dirtools, initLogger
from imswitch.imcontrol.model import overview_stitch as ovs
from imswitch.imcontrol.model import slide_scan
from imswitch.imcontrol.model.managers.positioners.PositionerManager import StageLimitError
from ..basecontrollers import ImConWidgetController
from ..busy import busy_reasons, stop_live_map
from .experiment_controller.models import Experiment

ORIGIN = (0.0, 0.0)   # the mapping is stored for the stage at 0, 0 (overview_stitch: stage_ref)


class OverviewCalibration(BaseModel):
    pixels: List[List[float]] = Field(..., description="[[u, v], ...] clicked in the snapshot (px)")
    stage: List[List[float]] = Field(..., description="[[x, y], ...] stage µm of the same points, "
                                                      "e.g. the corners of the slide slots")
    stageX: float = Field(..., description="Stage X when the snapshot was taken")
    stageY: float = Field(..., description="Stage Y when the snapshot was taken")
    width: int = 0
    height: int = 0


class TrayCapture(BaseModel):
    slots: List[int] = Field(default_factory=lambda: [1, 2, 3, 4])
    overlap: float = Field(0.15, ge=0.0, lt=0.9)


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
    MARGIN_UM = 2000.0  # around the slots: the holder's edges are in the picture too

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._logger = initLogger(self)
        self._capturing = False

    def isSlideScannerBusy(self) -> bool:
        """The tray overview moves the stage and takes pictures now."""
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
                found.append({**own, "M": np.asarray(own["M"], np.float64),
                              "source": "points clicked in the slide scanner"})
        except (OSError, ValueError, KeyError):
            pass
        return max(found, key=lambda m: m.get("timestamp") or "", default=None)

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
                          "magnification": at(mags, k),
                          "fov": {"x": fov[0] * ratio, "y": fov[1] * ratio}})
        if not slots:   # no turret: the camera's field as one "objective"
            slots = [{"slot": 0, "name": "Objective", "magnification": 0,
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
        try:   # the last finished run's own pace
            runs = experiment.getExperimentRuns(limit=5).get("runs", [])
            seconds = next((r["sPerFrame"] for r in runs if r.get("sPerFrame")), seconds)
        except Exception:
            pass
        fov = (entry["fov"]["x"], entry["fov"]["y"])
        return slide_scan.Instrument(
            fov=fov, pixel_um=fov[0] / width_px, magnification=entry["magnification"] or 10.0,
            z=float(self._stage().getPosition().get("Z", 0.0)),
            sources=list(self._master.lasersManager.getAllDeviceNames()),
            rgb=bool(getattr(det, "isRGB", False)), seconds_per_field=float(seconds))

    # -- API ---------------------------------------------------------------------------------
    @APIExport()
    def getSlideScannerInfo(self) -> Dict:
        """Tray slots (stage µm), objectives with their field, lights, and the overview
        camera: its name and whether and how it is calibrated."""
        lights = []
        for name in self._master.lasersManager.getAllDeviceNames():
            laser = self._master.lasersManager[name]
            lights.append({"name": name, "min": getattr(laser, "valueRangeMin", 0),
                           "max": getattr(laser, "valueRangeMax", 100)})
        mapping = self._mapping()
        det = getattr(self._ctrl("Experiment"), "mDetector", None)
        return {
            "tray": {"name": slide_scan.TRAY_NAME, "slots": slide_scan.SLOTS},
            "camera": getattr(det, "name", None),   # the camera that scans
            "objectives": self._objectives(),
            "lights": lights,
            "rgb": bool(getattr(det, "isRGB", False)),
            "overviewCamera": {
                "name": self._overviewCameraName(),
                "calibrated": mapping is not None,
                **({k: mapping.get(k) for k in ("source", "timestamp", "rmsUm", "rmsPx", "nPoints")}
                   if mapping else {}),
            },
        }

    @APIExport()
    def snapOverviewCamera(self) -> Dict:
        """One frame of the overview camera (base64 JPEG), the stage position it was taken
        at and, once calibrated, where its corners lie in stage µm (TL, TR, BR, BL)."""
        frame = self._grab(self._overviewCamera())
        pos = self._stage().getPosition()
        x, y = float(pos.get("X", 0.0)), float(pos.get("Y", 0.0))
        out = {"image": _jpeg(frame), "width": int(frame.shape[1]), "height": int(frame.shape[0]),
               "stageX": x, "stageY": y}
        mapping = self._mapping()
        if mapping is not None:
            H = ovs.at_stage(mapping["M"], ORIGIN, (x, y))
            out["corners"] = ovs.footprint(H, frame.shape[1], frame.shape[0]).tolist()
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
        path = self._calibrationFile()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump(record, f, indent=1)
        self._logger.info(f"Overview camera calibrated: {len(offsets)} points, {rms:.0f} µm rms")
        return {"success": True, "rmsUm": rms, "nPoints": len(offsets)}

    @APIExport(requestType="POST")
    def captureTrayOverview(self, request: TrayCapture) -> Dict:
        """A picture of the chosen slots from the overview camera, stitched in stage µm and
        made the StageMap's prescan, so detectTissue finds the sections on it.

        Moves the stage only when one snapshot does not show all of it, and back after."""
        mapping = self._mapping()
        if mapping is None:
            raise HTTPException(status_code=409, detail="The overview camera is not calibrated.")
        stop_live_map(self._master, self._logger, "the tray overview")
        reasons = busy_reasons(self._master, self._logger)
        if reasons:
            raise HTTPException(status_code=409, detail=f"Busy: {', '.join(reasons)}.")
        cam, stage, stage_map = self._overviewCamera(), self._stage(), self._ctrl("StageMap")
        slots = [s for s in slide_scan.SLOTS if s["slot"] in request.slots] or slide_scan.SLOTS
        m = self.MARGIN_UM
        area = {"minX": min(s["x"] - s["width"] / 2 for s in slots) - m,
                "maxX": max(s["x"] + s["width"] / 2 for s in slots) + m,
                "minY": min(s["y"] - s["height"] / 2 for s in slots) - m,
                "maxY": max(s["y"] + s["height"] / 2 for s in slots) + m}
        self._capturing = True
        try:
            shots, skipped = self._shoot(cam, stage, mapping["M"], area, request.overlap)
        finally:
            self._capturing = False
        if not shots:
            raise HTTPException(status_code=409, detail="Every overview position lies outside "
                                "the stage travel.")
        try:
            picture, bounds = ovs.stitch(shots, mapping["M"], ORIGIN, self.UPP, area)
        except ValueError as e:
            raise HTTPException(status_code=409, detail=str(e))
        if stage_map is not None:
            stage_map.setPrescanPicture(picture, bounds, self.UPP)
        self._logger.info(f"Tray overview from {len(shots)} snapshot(s), {skipped} skipped")
        return {"success": True, "shots": len(shots), "skipped": skipped, "bounds": bounds,
                "umPerPx": self.UPP, "image": _jpeg(picture), "source": mapping["source"]}

    def _shoot(self, cam, stage, M, area, overlap):
        """Snapshots [(frame, stage XY)] covering ``area`` and the number of positions
        outside the travel; the stage goes back to where it stood."""
        def xy():
            pos = stage.getPosition()
            return float(pos.get("X", 0.0)), float(pos.get("Y", 0.0))

        start = here = xy()
        shots, skipped = [], 0
        frame = self._grab(cam)
        try:
            positions = ovs.capture_positions(M, ORIGIN, frame.shape[1], frame.shape[0],
                                              area, start, overlap)
        except ValueError as e:
            raise HTTPException(status_code=409, detail=str(e))
        try:
            for target in positions:
                if target != here:
                    try:
                        stage.move(target, "XY", is_absolute=True, is_blocking=True)
                    except StageLimitError:
                        skipped += 1     # outside the travel: that part stays black
                        continue
                    frame = self._grab(cam)
                    here = xy()
                shots.append((frame, here))
        finally:
            if here != start:
                try:
                    stage.move(start, "XY", is_absolute=True, is_blocking=True)
                except Exception as e:
                    self._logger.warning(f"Could not return the stage after the overview: {e}")
        return shots, skipped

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
        stop_live_map(self._master, self._logger, "the slide scan")
        reasons = busy_reasons(self._master, self._logger, camera=True)
        if reasons:
            raise HTTPException(status_code=409, detail=f"Busy: {', '.join(reasons)}.")
        self._useObjective(request.profile.objectiveSlot)
        try:
            plan = slide_scan.build_plan(request, self._instrument(request.profile.objectiveSlot),
                                         datetime.now().strftime("%Y%m%d%H%M%S"))
            experiment = Experiment(**plan["experiment"])
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        result = self._ctrl("Experiment").startWellplateExperiment(experiment)
        return {"slides": plan["slides"], "total": plan["total"], "run": result}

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
