"""
PixelCalibrationController
==========================

Single source of truth for per-detector pixel size and image flip in ImSwitch.

Design
------
* Calibrations are keyed by **(detector name, objective id)** in the form
  ``"<detectorName>::<objectiveId>"``. Legacy entries that only store the
  detector name are still recognised and treated as objective ``"default"``.
* On startup, and whenever the active objective changes, the controller reads
  ``setupInfo.PixelCalibration.affineCalibrations`` and pushes the derived
  ``flipX``/``flipY`` and average pixel size into every matching
  ``DetectorManager`` via ``setFlipImage()`` / ``setPixelSizeUm()``.
* New calibrations run via ``calibrateStageAffine`` are stored in a *pending*
  state. The frontend reviews the result and may edit pixel size / flip / matrix
  before calling ``applyPendingCalibration`` to persist and apply it. A
  ``discardPendingCalibration`` endpoint discards without saving.
* The controller is **always loaded** — no ``PixelCalibration`` config block is
  required for ImSwitch to start.
* AprilTag / overview-camera helpers have been removed; this controller is now
  a focused addon for the DetectorManager.
"""
import math
import threading
import time
from typing import Annotated, Optional

import numpy as np
from fastapi import Body
import NanoImagingPack as nip

from imswitch.imcommon.framework import Signal
from imswitch.imcommon.model import APIExport, initLogger
from imswitch.imcontrol.model.managers.detectors.DetectorManager import getDetectorExposureSeconds
from imswitch.imcontrol.controller.controllers.camera_stage_mapping.affine_stage_calibration import (
    compute_affine_matrix,
    measure_pixel_shift,
    validate_calibration,
    high_pass_fft_template,
    displacement_from_template,
    fit_backlash_1d,
    signed_scales,
)

from ..basecontrollers import LiveUpdatedController


_FLIP_NAMES = {(False, False): "no flip", (True, False): "flips Y", (False, True): "flips X",
               (True, True): "flips X and Y"}


def flip_disagreements(calibrations: dict) -> list:
    """Warnings for cameras whose objectives' calibrations disagree on the image flip.

    The flip is a property of the camera and the light path, the same for
    every objective, so a disagreement means one calibration is wrong; its
    frames are mirrored and its stitched scans have every tile upside down
    (the FRAME's hand-clicked 20x said "flips Y", the 4x grid none; 2026-11-28).
    """
    by_detector = {}
    for key, calib in (calibrations or {}).items():
        detector, objective = key.split("::", 1) if "::" in key else (key, "default")
        metrics = (calib or {}).get("metrics", {}) or {}
        flip = (float(metrics.get("scale_y_um_per_pixel", 1.0)) < 0,
                float(metrics.get("scale_x_um_per_pixel", 1.0)) < 0)
        by_detector.setdefault(detector, []).append((objective, flip))
    warnings = []
    for detector, entries in sorted(by_detector.items()):
        if len({flip for _, flip in entries}) > 1:
            listed = ", ".join(f"objective {obj} {_FLIP_NAMES[flip]}"
                               for obj, flip in sorted(entries))
            warnings.append(
                f"{detector}: the calibrations disagree on the image flip ({listed}). The camera "
                f"is the same for every objective, so one of them is wrong and its stitched scans "
                f"have every tile mirrored. Calibrate that objective again.")
    return warnings


def _convert_to_native(obj):
    """Recursively convert numpy types to plain Python so values are JSON-safe.

    Also replaces NaN / +-Inf with ``None`` so that FastAPI / json.dumps does not
    raise ``ValueError: Out of range float values are not JSON compliant``.
    """
    if isinstance(obj, np.ndarray):
        return _convert_to_native(obj.tolist())
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {k: _convert_to_native(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_convert_to_native(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_convert_to_native(v) for v in obj)
    return obj


class _CalibrationAborted(Exception):
    """Raised inside the calibration loop when the user requests a stop."""


class PixelCalibrationController(LiveUpdatedController):
    """Controller exposing per-detector affine calibration as a DetectorManager addon."""

    sigImageReceived = Signal()

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._logger = initLogger(self)

        # Default acquisition detector (used by PixelCalibrationClass for image grabs).
        all_detector_names = self._master.detectorsManager.getAllDeviceNames()
        if not all_detector_names:
            raise RuntimeError("PixelCalibrationController requires at least one detector")
        self.detector = self._master.detectorsManager[all_detector_names[0]]

        # In-memory calibration store, keyed by ``"<detectorName>::<objectiveId>"``.
        self.affineCalibrations: dict = {}
        # Pending (not yet applied) calibrations awaiting frontend approval.
        # Also keyed by the composite key so multiple objectives can be in flight.
        self._pendingCalibration: dict = {}

        # Cooperative abort for the automatic calibration loop + pollable progress
        # so the frontend can show a progress bar and a working Stop button.
        self._calibrationAbort = threading.Event()
        self._calibrationProgress: dict = {
            "running": False,
            "step": 0,
            "total": 0,
            "message": "",
            "detectorName": None,
            "objectiveId": None,
        }

        # Currently selected objective (string key).
        self.currentObjective = self._getCurrentObjectiveId()

        # Reachable before the main controller registers it: applying the stored
        # calibrations below refreshes the objective's shared attributes, and
        # ObjectiveController asks this controller for the calibrated pixel size.
        try:
            self._master.registerController("PixelCalibration", self)
        except Exception as exc:  # pragma: no cover - defensive
            self._logger.debug(f"Early registration failed: {exc}")

        self._loadAffineCalibrations()

        # React to objective changes -> re-apply matching calibration per detector.
        try:
            obj_ctrl = self._master._controllersRegistry.get("Objective", None)
            if obj_ctrl is not None and hasattr(obj_ctrl, "sigObjectiveChanged"):
                obj_ctrl.sigObjectiveChanged.connect(self._onObjectiveChanged)
        except Exception as exc:  # pragma: no cover - defensive
            self._logger.debug(f"Could not subscribe to objective changes: {exc}")

    # ------------------------------------------------------------------ #
    # Startup helpers                                                     #
    # ------------------------------------------------------------------ #

    def _getCurrentObjectiveId(self) -> str:
        """Best-effort lookup of the currently selected objective slot as a string."""
        try:
            obj_ctrl = self._master._controllersRegistry.get("Objective", None)
            if obj_ctrl is not None:
                slot = getattr(obj_ctrl, "_currentObjective", None)
                if slot is not None:
                    return str(int(slot))
        except Exception as exc:  # pragma: no cover - defensive
            self._logger.debug(f"Could not resolve current objective: {exc}")
        return "default"

    def _resolveObjectiveId(self, objectiveId) -> str:
        """Normalise an objective id; ``None``/``"current"`` -> currently active slot."""
        if objectiveId is None or objectiveId == "" or objectiveId == "current":
            return self._getCurrentObjectiveId()
        return str(objectiveId)

    def _makeKey(self, detectorName: str, objectiveId: str) -> str:
        return f"{detectorName}::{objectiveId}"

    def _splitKey(self, key: str):
        """Split a composite key into ``(detectorName, objectiveId)``; legacy keys -> ``"default"``."""
        if "::" in key:
            det, obj = key.split("::", 1)
            return det, obj
        return key, "default"

    def _onObjectiveChanged(self, _status: dict = None):
        """Re-apply per-detector calibration matching the newly selected objective."""
        new_obj = self._getCurrentObjectiveId()
        if new_obj == self.currentObjective:
            return
        self.currentObjective = new_obj
        self._logger.info(f"Objective changed to '{new_obj}' - re-applying calibrations")
        for detector_name in self._master.detectorsManager.getAllDeviceNames():
            key = self._makeKey(detector_name, new_obj)
            calib = self.affineCalibrations.get(key)
            if calib is None:
                # Try legacy detector-only key as a fallback.
                calib = self.affineCalibrations.get(detector_name)
            if calib is not None:
                self._applyCalibrationToDetector(detector_name, calib)

    def _loadAffineCalibrations(self):
        """Load persisted calibrations and push them into matching detectors."""
        pixel_calibration = getattr(self._setupInfo, "PixelCalibration", None)
        if pixel_calibration is None or not getattr(pixel_calibration, "affineCalibrations", None):
            self._logger.info("No PixelCalibration data on disk - all detectors start uncalibrated")
            self.affineCalibrations = {}
            return

        self.affineCalibrations = dict(pixel_calibration.affineCalibrations)
        self._logger.info(
            f"Loaded {len(self.affineCalibrations)} affine calibration(s) from setup config"
        )
        for warning in flip_disagreements(self.affineCalibrations):
            self._logger.warning(warning)

        known_detectors = set(self._master.detectorsManager.getAllDeviceNames())
        current_obj = self.currentObjective
        # Apply only the calibration that matches the *current* objective for each detector.
        for detector_name in known_detectors:
            key = self._makeKey(detector_name, current_obj)
            calib = self.affineCalibrations.get(key)
            if calib is None:
                # Legacy detector-only entry (no objective suffix).
                calib = self.affineCalibrations.get(detector_name)
            if calib is not None:
                self._applyCalibrationToDetector(detector_name, calib)
            else:
                self._logger.info(
                    f"No calibration for detector '{detector_name}' @ objective '{current_obj}' - defaults kept"
                )

    def _applyCalibrationToDetector(self, detector_name: str, calib_data: dict):
        """Push pixel size + flip from a calibration entry to the named detector."""
        try:
            detector = self._master.detectorsManager[detector_name]
        except Exception:
            self._logger.warning(
                f"Detector '{detector_name}' not found - skipping calibration apply"
            )
            return

        metrics = calib_data.get("metrics", {}) or {}
        scale_x = float(metrics.get("scale_x_um_per_pixel", 1.0))
        scale_y = float(metrics.get("scale_y_um_per_pixel", 1.0))
        avg_pixel_size = (abs(scale_x) + abs(scale_y)) / 2.0
        flip_x = scale_x < 0
        flip_y = scale_y < 0

        if hasattr(detector, "setFlipImage") and detector_name not in self._rawDetectors:
            try:
                detector.setFlipImage(flip_y, flip_x)
                self._logger.info(
                    f"[{detector_name}] flip set: Y={flip_y}, X={flip_x}"
                )
            except Exception as exc:
                self._logger.warning(f"[{detector_name}] setFlipImage failed: {exc}")

        if hasattr(detector, "setPixelSizeUm"):
            try:
                detector.setPixelSizeUm(avg_pixel_size)
                self._logger.info(
                    f"[{detector_name}] pixel size set: {avg_pixel_size:.4f} µm/px"
                )
            except Exception as exc:
                self._logger.warning(f"[{detector_name}] setPixelSizeUm failed: {exc}")
        self._publishPixelSize()

    def _publishPixelSize(self):
        """Push the detectors' pixel sizes into the shared attributes.

        Snaps, the metadata hub and the objective's field of view read the
        shared attributes, not the detector. This controller is created last,
        after Settings and Objective have published the uncalibrated value, so
        without this every snap recorded the setup file's legacy pixel size.
        """
        registry = getattr(self._master, "_controllersRegistry", {}) or {}
        for name, method in (("Settings", "updateSharedAttrs"), ("Objective", "_updateSharedAttrs")):
            controller = registry.get(name)
            if controller is None or not hasattr(controller, method):
                continue
            try:
                getattr(controller, method)()
            except Exception as exc:  # metadata only; never block applying a calibration
                self._logger.debug(f"Could not refresh {name} shared attributes: {exc}")

    def _resetDetectorFlip(self, detector_name: str):
        """Force a detector's image flip to (False, False).

        Calibration must be *measured* on the raw, unflipped sensor. If a flip
        from a previous calibration (or a manual toggle) is still active, the
        measured pixel-shift direction is already mirrored, and the freshly
        computed calibration would compensate a second time — inverting the
        axes. Resetting first makes the computed flip an absolute property of
        the camera/stage geometry rather than a delta on top of the old one.
        """
        try:
            detector = self._master.detectorsManager[detector_name]
        except Exception:
            self._logger.warning(f"Detector '{detector_name}' not found - cannot reset flip")
            return
        if hasattr(detector, "setFlipImage"):
            try:
                detector.setFlipImage(False, False)
                self._logger.info(f"[{detector_name}] flip reset to (False, False) for calibration")
            except Exception as exc:
                self._logger.warning(f"[{detector_name}] flip reset failed: {exc}")

    # Detectors whose flip stays off while a calibration measures on the raw sensor
    _rawDetectors = frozenset()

    def keepRaw(self, detector_name: str, on: bool):
        """``on``: switch the detector's flip off and keep it off until called with False. An
        objective change applies the new objective's stored flip: in the middle of the FRAME
        calibration its second objective was measured on mirrored frames, and the flip found
        there was the old one's opposite (FRAME, 2026-12-08)."""
        if on:
            self._rawDetectors = self._rawDetectors | {detector_name}
            self._resetDetectorFlip(detector_name)
        else:
            self._rawDetectors = self._rawDetectors - {detector_name}

    def _restoreAppliedFlip(self, detector_name: str):
        """Re-apply the flip/pixel-size of the detector's *currently active* calibration.

        Used after an automatic run measured on the reset (unflipped) sensor, so
        the live view returns to its prior state until the user applies the new
        pending calibration. Falls back to leaving the sensor unflipped when no
        calibration is stored for the active objective.
        """
        calib = self.affineCalibrations.get(
            self._makeKey(detector_name, self.currentObjective)
        ) or self.affineCalibrations.get(detector_name)
        if calib is not None:
            self._applyCalibrationToDetector(detector_name, calib)
        else:
            self._resetDetectorFlip(detector_name)

    @APIExport(requestType="POST")
    def resetDetectorFlip(self, detectorName: str = None):
        """Reset a detector's image flip to off.

        Called by the manual calibration workflow before the user marks feature
        points, so the points are captured on the raw (unflipped) sensor and the
        computed flip is absolute — see ``_resetDetectorFlip``.
        """
        if detectorName is None or detectorName == "":
            detectorName = self._defaultDetectorName()
        if detectorName not in self._master.detectorsManager.getAllDeviceNames():
            return {"success": False, "error": f"Unknown detector '{detectorName}'"}
        self._resetDetectorFlip(detectorName)
        return {
            "success": True,
            "detectorName": detectorName,
            "message": "Image flip reset to off for calibration.",
        }

    # ------------------------------------------------------------------ #
    # Lookup helpers (used by other controllers)                          #
    # ------------------------------------------------------------------ #

    def _resolveCalibration(self, detectorName: str, objectiveId: str):
        """Return the stored calibration for a (detector, objective) pair, or ``None``."""
        key = self._makeKey(detectorName, objectiveId)
        calib = self.affineCalibrations.get(key)
        if calib is None:
            # Legacy detector-only key.
            calib = self.affineCalibrations.get(detectorName)
        return calib

    def getAffineMatrix(self, detectorName: str = None, objectiveId: str = None) -> np.ndarray:
        """Return the persisted affine matrix for a (detector, objective) pair."""
        if detectorName is None:
            detectorName = self._defaultDetectorName()
        objectiveId = self._resolveObjectiveId(objectiveId)
        calib = self._resolveCalibration(detectorName, objectiveId)
        if calib and "affine_matrix" in calib:
            return np.array(calib["affine_matrix"], dtype=float)
        return self._setupInfo.getAffineMatrix(self._makeKey(detectorName, objectiveId))

    def getPixelSize(self, detectorName: str = None, objectiveId: str = None) -> tuple:
        """Return ``(scale_x, scale_y)`` in µm/px (signed)."""
        if detectorName is None:
            detectorName = self._defaultDetectorName()
        objectiveId = self._resolveObjectiveId(objectiveId)
        calib = self._resolveCalibration(detectorName, objectiveId) or {}
        metrics = calib.get("metrics", {}) if calib else {}
        return (
            float(metrics.get("scale_x_um_per_pixel", 1.0)),
            float(metrics.get("scale_y_um_per_pixel", 1.0)),
        )

    @APIExport()
    def getPixelSizeUm(self, detectorName: str = None, objectiveId: str = None):
        """Public lookup used by other controllers (e.g. ObjectiveController).

        Returns the *unsigned* average pixel size for the (detector, objective)
        pair, or ``None`` if no calibration is stored.
        """
        if detectorName is None:
            detectorName = self._defaultDetectorName()
        objectiveId = self._resolveObjectiveId(objectiveId)
        calib = self._resolveCalibration(detectorName, objectiveId)
        if calib is None:
            return {"success": False, "pixelSizeUm": None}
        sx, sy = self.getPixelSize(detectorName, objectiveId)
        return {
            "success": True,
            "detectorName": detectorName,
            "objectiveId": objectiveId,
            "pixelSizeUm": (abs(sx) + abs(sy)) / 2.0,
            "scaleXUmPerPixel": sx,
            "scaleYUmPerPixel": sy,
        }

    def _defaultDetectorName(self) -> str:
        names = self._master.detectorsManager.getAllDeviceNames()
        return names[0] if names else "default"

    # ------------------------------------------------------------------ #
    # API: calibration lifecycle                                          #
    # ------------------------------------------------------------------ #

    @APIExport(runOnUIThread=True, requestType="POST")
    def calibrateStageAffine(
        self,
        detectorName: str = None,
        objectiveId: str = None,
        stepSizeUm: float = 100.0,
        pattern: str = "cross",
        nSteps: int = 1,
        crop_size: int = 1024,
        isDEBUG: bool = False,
        backlashUm: float = 0.0,
    ):
        """Run an affine stage-to-camera calibration in a background thread.

        The result is stored as **pending** for the (detector, objective) pair
        and must be reviewed via ``getPendingCalibration`` and confirmed via
        ``applyPendingCalibration`` (or dropped via
        ``discardPendingCalibration``) before it takes effect.
        """
        if detectorName is None or detectorName == "":
            detectorName = self._defaultDetectorName()
        objectiveId = self._resolveObjectiveId(objectiveId)

        if detectorName not in self._master.detectorsManager.getAllDeviceNames():
            return {
                "success": False,
                "error": f"Unknown detector '{detectorName}'",
            }

        if self._calibrationProgress.get("running"):
            return {
                "success": False,
                "error": "A calibration is already running. Stop it first.",
            }

        intensity_ok, intensity_reason = self._validateCameraIntensity(detectorName)
        if not intensity_ok:
            return {
                "success": False,
                "error": (
                    f"Camera intensity problem: {intensity_reason}. "
                    "Adjust exposure or lighting before calibration."
                ),
            }

        # Arm the abort flag and progress state before the worker starts.
        self._calibrationAbort.clear()
        self._pendingCalibration.pop(self._makeKey(detectorName, objectiveId), None)
        self._calibrationProgress = {
            "running": True,
            "step": 0,
            "total": 0,
            "message": "Starting…",
            "detectorName": detectorName,
            "objectiveId": objectiveId,
        }

        thread = threading.Thread(
            target=self._calibrateStageAffineInThread,
            args=(detectorName, objectiveId, stepSizeUm, pattern, nSteps, crop_size, isDEBUG, backlashUm),
            daemon=True,
        )
        thread.start()
        return {
            "success": True,
            "pending": False,
            "detectorName": detectorName,
            "objectiveId": objectiveId,
            "message": "Calibration started in background thread. Poll getCalibrationProgress / getPendingCalibration for results.",
        }

    @APIExport(requestType="POST")
    def stopPixelCalibration(self):
        """Request the running automatic calibration to abort at the next step."""
        if not self._calibrationProgress.get("running"):
            return {"success": False, "message": "No calibration is running."}
        # stop all motors:
        self._calibrationAbort.set()
        stage = self._master.positionersManager[
            self._master.positionersManager.getAllDeviceNames()[0]
        ]
        stage.stopAll()
        self._calibrationProgress["message"] = "Stopping…"
        self._logger.info("Stop requested for automatic calibration")
        return {"success": True, "message": "Stop requested; calibration will abort shortly."}

    @APIExport()
    def getCalibrationProgress(self):
        """Return the live progress of the automatic calibration for polling."""
        return _convert_to_native({"success": True, **self._calibrationProgress})

    @APIExport(requestType="POST")
    def measureBacklash(
        self,
        axis: str = "X",
        stepSizeUm: float = 20.0,
        nSteps: int = 8,
        detectorName: str = None,
        crop_size: int = 1024,
        applyToStage: bool = False,
    ):
        """Measure one axis' backlash (µm) from a reversing, camera-tracked scan.

        Synchronous: returns the estimate directly. When ``applyToStage`` is true
        the value is pushed to the active positioner (which converts µm -> steps);
        UC2-REST ``motor.py`` then applies it as a reversal overshoot from then on.
        """
        if detectorName is None or detectorName == "":
            detectorName = self._defaultDetectorName()
        axis = (axis or "X").upper()
        if axis not in ("X", "Y"):
            return {"success": False, "error": "axis must be 'X' or 'Y'"}
        if detectorName not in self._master.detectorsManager.getAllDeviceNames():
            return {"success": False, "error": f"Unknown detector '{detectorName}'"}
        if self._calibrationProgress.get("running"):
            return {"success": False, "error": "A calibration is already running. Stop it first."}

        intensity_ok, reason = self._validateCameraIntensity(detectorName)
        if not intensity_ok:
            return {
                "success": False,
                "error": f"Camera intensity problem: {reason}. Adjust exposure/lighting first.",
            }

        self._calibrationAbort.clear()
        helper = None
        try:
            helper = PixelCalibrationClass(self, detectorName=detectorName)
            # Software-trigger acquisition: each grab is exposed after its move.
            helper._begin_triggered_acquisition()
            result = helper.measure_backlash(
                axis=axis, step_size_um=stepSizeUm, n_steps=nSteps, crop_size=crop_size,
            )
        except _CalibrationAborted:
            return {"success": False, "message": "Backlash measurement aborted by user."}
        except Exception as exc:
            self._logger.error(f"Backlash measurement failed: {exc}", exc_info=True)
            return {"success": False, "error": str(exc)}
        finally:
            if helper is not None:
                helper._end_triggered_acquisition()
            self._calibrationProgress["running"] = False

        applied = False
        if applyToStage:
            applied = self._applyBacklashToStage(axis, result["backlash_um"])
        return _convert_to_native({"success": True, "applied": applied, **result})

    def _applyBacklashToStage(self, axis: str, backlash_um: float) -> bool:
        """Push a measured backlash (µm) to the active positioner, if supported."""
        try:
            stage = self._master.positionersManager[
                self._master.positionersManager.getAllDeviceNames()[0]
            ]
        except Exception:
            return False
        if hasattr(stage, "setBacklash"):
            try:
                stage.setBacklash(axis, float(backlash_um))
                self._logger.info(
                    f"Applied backlash {backlash_um:.1f} µm to stage axis {axis}"
                )
                return True
            except Exception as exc:
                self._logger.warning(f"setBacklash failed: {exc}")
        else:
            self._logger.warning(
                "Active positioner has no setBacklash(); measured backlash not applied."
            )
        return False

    @APIExport(requestType="POST")
    def applyBacklash(self, axis: str = "X", backlashUm: float = 0.0):
        """Apply a known backlash (µm) to the active positioner for one axis.

        Unlike ``measureBacklash`` this performs no stage motion — it just pushes
        the value to the positioner (converted µm -> steps), where UC2-REST
        motor.py applies it as a reversal overshoot. Use it to apply a measured
        value on demand, or to set a known value by hand.
        """
        axis = (axis or "X").upper()
        if axis not in ("X", "Y", "Z", "A"):
            return {"success": False, "error": "axis must be one of X/Y/Z/A"}
        applied = self._applyBacklashToStage(axis, float(backlashUm))
        return {
            "success": bool(applied),
            "applied": bool(applied),
            "axis": axis,
            "backlashUm": float(backlashUm),
            "message": (
                f"Backlash {backlashUm:.1f} µm applied to axis {axis}."
                if applied else
                "Active positioner has no setBacklash(); not applied."
            ),
        }

    def _calibrateStageAffineInThread(
        self,
        detectorName: str,
        objectiveId: str,
        stepSizeUm: float,
        pattern: str,
        nSteps: int,
        crop_size: int,
        isDEBUG: bool,
        backlashUm: float = 0.0,
    ):
        key = self._makeKey(detectorName, objectiveId)
        helper = None
        try:
            # Measure on the raw, unflipped sensor so the computed flip is absolute.
            self._resetDetectorFlip(detectorName)
            helper = PixelCalibrationClass(self, detectorName=detectorName)
            # Software-trigger acquisition: each grab is exposed after its move.
            helper._begin_triggered_acquisition()
            result = helper.calibrate_affine(
                backlash_um=backlashUm,
                detector_name=detectorName,
                step_size_um=stepSizeUm,
                pattern=pattern,
                n_steps=nSteps,
                crop_size=crop_size,
                isDEBUG=isDEBUG,
            )
            result_serializable = _convert_to_native(result)

            self._pendingCalibration[key] = {
                "affine_matrix": result_serializable.get("affine_matrix", []),
                "metrics": result_serializable.get("metrics", {}),
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "detector_name": detectorName,
                "objective_id": objectiveId,
            }
            self._calibrationProgress["message"] = "Complete – review and apply."
            self._logger.info(
                f"Calibration pending approval for '{detectorName}' @ objective '{objectiveId}'"
            )
            return self._pendingCalibration[key]
        except _CalibrationAborted:
            self._logger.info(f"Calibration aborted by user for '{key}'")
            self._pendingCalibration.pop(key, None)
            self._calibrationProgress["message"] = "Aborted by user."
            return None
        except Exception as exc:
            self._logger.error(
                f"Calibration thread failed for '{key}': {exc}", exc_info=True
            )
            self._pendingCalibration[key] = {
                "error": str(exc),
                "detector_name": detectorName,
                "objective_id": objectiveId,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
            self._calibrationProgress["message"] = f"Failed: {exc}"
            return None
        finally:
            if helper is not None:
                helper._end_triggered_acquisition()
            self._calibrationProgress["running"] = False
            # The new flip is only applied once the user accepts the pending
            # result; until then, restore the previously-active calibration so
            # the live view does not stay stuck on the raw (unflipped) sensor.
            self._restoreAppliedFlip(detectorName)

    @APIExport()
    def getPendingCalibration(self, detectorName: str = None, objectiveId: str = None):
        """Return pending (un-applied) calibration data for one or all entries."""
        if detectorName:
            objectiveId = self._resolveObjectiveId(objectiveId)
            key = self._makeKey(detectorName, objectiveId)
            data = self._pendingCalibration.get(key)
            if data is None:
                return {
                    "success": False,
                    "message": f"No pending calibration for '{detectorName}' @ '{objectiveId}'",
                }
            # Always sanitise: stored payloads may carry NaN/Inf from numpy math.
            return _convert_to_native({"success": True, **data})
        return _convert_to_native({"success": True, "pending": self._pendingCalibration})

    @APIExport(requestType="POST")
    def applyPendingCalibration(
        self,
        detectorName: str,
        objectiveId: str = None,
        affineMatrix: list = None,
        metrics: dict = None,
    ):
        """Persist (and apply) a pending calibration, optionally with edited values."""
        objectiveId = self._resolveObjectiveId(objectiveId)
        key = self._makeKey(detectorName, objectiveId)
        pending = self._pendingCalibration.get(key)
        if pending is None:
            return {
                "success": False,
                "message": f"No pending calibration for '{detectorName}' @ '{objectiveId}'",
            }
        if "error" in pending:
            return {
                "success": False,
                "message": f"Pending calibration has error: {pending['error']}",
            }

        final_matrix = affineMatrix if affineMatrix is not None else pending["affine_matrix"]
        final_metrics = metrics if metrics is not None else pending["metrics"]

        calib_data = {
            "affine_matrix": final_matrix,
            "metrics": final_metrics,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "detector_name": detectorName,
            "objective_id": objectiveId,
        }

        self._setupInfo.setAffineCalibration(key, calib_data)
        try:
            import imswitch.imcontrol.model.configfiletools as configfiletools
            options, _ = configfiletools.loadOptions()
            configfiletools.saveSetupInfo(options, self._setupInfo)
        except Exception as exc:
            self._logger.warning(f"Could not save calibration to disk: {exc}")

        self.affineCalibrations[key] = calib_data
        # Apply only if this matches the currently selected objective.
        if objectiveId == self.currentObjective:
            self._applyCalibrationToDetector(detectorName, calib_data)

        del self._pendingCalibration[key]

        return _convert_to_native({
            "success": True,
            "detectorName": detectorName,
            "objectiveId": objectiveId,
            "message": f"Calibration applied and saved for '{detectorName}' @ '{objectiveId}'",
            "affineMatrix": final_matrix,
            "metrics": final_metrics,
        })

    @APIExport(requestType="POST")
    def discardPendingCalibration(self, detectorName: str, objectiveId: str = None):
        """Drop a pending calibration without persisting or applying it."""
        objectiveId = self._resolveObjectiveId(objectiveId)
        key = self._makeKey(detectorName, objectiveId)
        if key in self._pendingCalibration:
            del self._pendingCalibration[key]
            return {
                "success": True,
                "message": f"Pending calibration discarded for '{detectorName}' @ '{objectiveId}'",
            }
        return {
            "success": False,
            "message": f"No pending calibration for '{detectorName}' @ '{objectiveId}'",
        }

    # ------------------------------------------------------------------ #
    # API: read / write persisted calibrations                            #
    # ------------------------------------------------------------------ #

    @APIExport()
    def getCalibratedDetectors(self):
        """Return a list of (detector, objective) entries that have a persisted calibration."""
        entries = []
        for key in self.affineCalibrations.keys():
            det, obj = self._splitKey(key)
            entries.append({"detectorName": det, "objectiveId": obj, "key": key})
        return {
            "success": True,
            "entries": entries,
            "detectors": sorted({e["detectorName"] for e in entries}),
        }

    @APIExport()
    def getAvailableDetectors(self):
        """List every detector known to the system plus its per-objective calibration status.

        Used by the frontend to populate detector dropdowns in both the automatic
        and manual calibration tabs.
        """
        names = list(self._master.detectorsManager.getAllDeviceNames())
        out = []
        for name in names:
            calibrated_objectives = []
            for key in self.affineCalibrations.keys():
                det, obj = self._splitKey(key)
                if det == name:
                    calibrated_objectives.append(obj)
            out.append({
                "detectorName": name,
                "calibratedObjectives": sorted(set(calibrated_objectives)),
            })
        return {
            "success": True,
            "detectors": out,
            "detectorNames": names,
            "currentObjective": self.currentObjective,
            "flipWarnings": flip_disagreements(self.affineCalibrations),
        }

    @APIExport()
    def getCalibrationData(self, detectorName: str = "default", objectiveId: str = None):
        """Return persisted calibration data for the given (detector, objective) pair."""
        objectiveId = self._resolveObjectiveId(objectiveId)
        calib = self._resolveCalibration(detectorName, objectiveId)
        if calib is None:
            return {
                "success": False,
                "error": f"No calibration found for '{detectorName}' @ '{objectiveId}'",
            }
        return _convert_to_native({
            "success": True,
            "detectorName": detectorName,
            "objectiveId": objectiveId,
            "affineMatrix": calib.get("affine_matrix", [[1, 0, 0], [0, 1, 0]]),
            "metrics": calib.get("metrics", {}),
            "timestamp": calib.get("timestamp", "unknown"),
        })

    @APIExport(requestType="POST")
    def setCalibrationData(
        self,
        detectorName: str,
        affineMatrix: Annotated[list, Body()],
        objectiveId: str = None,
        metrics: Annotated[Optional[dict], Body()] = None,
    ):
        """Directly set and apply a calibration (e.g. from a manual workflow)."""
        objectiveId = self._resolveObjectiveId(objectiveId)
        if not isinstance(affineMatrix, list) or len(affineMatrix) != 2:
            return {"success": False, "error": "affineMatrix must be a 2-row nested list"}
        for row in affineMatrix:
            if not isinstance(row, list) or len(row) != 3:
                return {
                    "success": False,
                    "error": "affineMatrix rows must each have 3 numeric entries",
                }
        try:
            affineMatrix = [[float(v) for v in row] for row in affineMatrix]
        except (ValueError, TypeError) as exc:
            return {"success": False, "error": f"affineMatrix contains non-numeric values: {exc}"}

        key = self._makeKey(detectorName, objectiveId)
        calib_data = {
            "affine_matrix": affineMatrix,
            "metrics": metrics if metrics is not None else {},
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "detector_name": detectorName,
            "objective_id": objectiveId,
        }
        self._setupInfo.setAffineCalibration(key, calib_data)
        try:
            import imswitch.imcontrol.model.configfiletools as configfiletools
            options, _ = configfiletools.loadOptions()
            configfiletools.saveSetupInfo(options, self._setupInfo)
        except Exception as exc:
            self._logger.warning(f"Could not save calibration to disk: {exc}")

        self.affineCalibrations[key] = calib_data
        if objectiveId == self.currentObjective:
            self._applyCalibrationToDetector(detectorName, calib_data)
        # Surface common derived values so the frontend can render them directly.
        m = calib_data["metrics"] or {}
        sx = float(m.get("scale_x_um_per_pixel", 1.0))
        sy = float(m.get("scale_y_um_per_pixel", 1.0))
        return _convert_to_native({
            "success": True,
            "detectorName": detectorName,
            "objectiveId": objectiveId,
            "message": f"Calibration data saved for '{detectorName}' @ '{objectiveId}'",
            "pixelSizeUm": (abs(sx) + abs(sy)) / 2.0,
            "scaleXUmPerPixel": sx,
            "scaleYUmPerPixel": sy,
            "affineMatrix": calib_data["affine_matrix"],
            "metrics": calib_data["metrics"],
            "displacementPx": m.get("displacement_px"),
            "movementDistanceUm": m.get("movement_distance_um"),
            "movementAxis": m.get("movement_axis"),
        })

    @APIExport()
    def deleteCalibration(self, detectorName: str, objectiveId: str = None):
        """Delete a calibration and reset the detector to defaults."""
        objectiveId = self._resolveObjectiveId(objectiveId)
        key = self._makeKey(detectorName, objectiveId)
        # Look up the right key (composite or legacy detector-only).
        store_key = key if key in self.affineCalibrations else (
            detectorName if detectorName in self.affineCalibrations else None
        )
        if store_key is None:
            return {
                "success": False,
                "message": f"No calibration found for '{detectorName}' @ '{objectiveId}'",
            }

        del self.affineCalibrations[store_key]
        if (
            self._setupInfo.PixelCalibration is not None
            and store_key in self._setupInfo.PixelCalibration.affineCalibrations
        ):
            del self._setupInfo.PixelCalibration.affineCalibrations[store_key]
        try:
            import imswitch.imcontrol.model.configfiletools as configfiletools
            options, _ = configfiletools.loadOptions()
            configfiletools.saveSetupInfo(options, self._setupInfo)
        except Exception as exc:
            self._logger.warning(f"Could not persist deletion: {exc}")

        identity = {
            "affine_matrix": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            "metrics": {
                "scale_x_um_per_pixel": 1.0,
                "scale_y_um_per_pixel": 1.0,
                "rotation_deg": 0.0,
            },
        }
        if objectiveId == self.currentObjective:
            self._applyCalibrationToDetector(detectorName, identity)
        return {
            "success": True,
            "detectorName": detectorName,
            "objectiveId": objectiveId,
            "message": f"Calibration deleted for '{detectorName}' @ '{objectiveId}' (reset to identity)",
        }

    # ------------------------------------------------------------------ #
    # API: manual two-point pixel-size calibration                        #
    # ------------------------------------------------------------------ #

    @APIExport(requestType="POST")
    def manualPixelSizeCalibration(
        self,
        point1X: float = 0.0,
        point1Y: float = 0.0,
        point2X: float = 0.0,
        point2Y: float = 0.0,
        movementDistanceUm: float = 100.0,
        movementAxis: str = "X",
        detectorName: str = None,
        objectiveId: str = None,
        previewSubsamplingFactor: float = 1.0,
    ):
        """Compute and store a pixel size from two image points and a known stage move.

        ``previewSubsamplingFactor`` is the ratio ``sensor_pixels / preview_pixels``
        of the live stream that the user clicked on. If the frontend already scaled
        the click coordinates up to full sensor resolution, leave it at ``1.0``.
        Otherwise pass the live-stream subsampling factor and the controller will
        scale the displacement accordingly so the pixel size refers to *sensor*
        pixels (which is what every other controller expects).
        """
        if detectorName is None or detectorName == "":
            detectorName = self._defaultDetectorName()
        objectiveId = self._resolveObjectiveId(objectiveId)

        if movementDistanceUm <= 0:
            return {"success": False, "error": "movementDistanceUm must be > 0"}
        if movementAxis not in ("X", "Y"):
            return {"success": False, "error": "movementAxis must be 'X' or 'Y'"}

        try:
            sub = float(previewSubsamplingFactor) if previewSubsamplingFactor else 1.0
        except (TypeError, ValueError):
            sub = 1.0
        if sub <= 0:
            sub = 1.0

        dx = (point2X - point1X) * sub
        dy = (point2Y - point1Y) * sub
        displacement_px = float(np.sqrt(dx * dx + dy * dy))
        if displacement_px < 1.0:
            return {
                "success": False,
                "error": "Pixel displacement < 1 px - mark two distinct points or move further.",
            }

        pixel_size_um = abs(movementDistanceUm) / displacement_px
        # Preserve previous rotation/flip if a calibration already exists for this (detector, objective).
        existing_calib = self._resolveCalibration(detectorName, objectiveId) or {}
        existing = existing_calib.get("affine_matrix")
        rotation_deg = 0.0
        if existing is not None and len(existing) >= 2:
            a = np.array(existing, dtype=float)
            m = a[:2, :2]
            old_sx = float(np.linalg.norm(m[:, 0]))
            old_sy = float(np.linalg.norm(m[:, 1]))
            if old_sx > 0 and old_sy > 0:
                direction = np.array(
                    [
                        [m[0, 0] / old_sx, m[0, 1] / old_sy],
                        [m[1, 0] / old_sx, m[1, 1] / old_sy],
                    ]
                )
                new_m = direction * pixel_size_um
                affine_matrix = [
                    [float(new_m[0, 0]), float(new_m[0, 1]), float(a[0, 2])],
                    [float(new_m[1, 0]), float(new_m[1, 1]), float(a[1, 2])],
                ]
                rotation_deg = float(np.degrees(np.arctan2(direction[1, 0], direction[0, 0])))
            else:
                affine_matrix = [
                    [pixel_size_um, 0.0, 0.0],
                    [0.0, pixel_size_um, 0.0],
                ]
        else:
            affine_matrix = [
                [pixel_size_um, 0.0, 0.0],
                [0.0, pixel_size_um, 0.0],
            ]

        metrics = {
            "scale_x_um_per_pixel": pixel_size_um,
            "scale_y_um_per_pixel": pixel_size_um,
            "rotation_deg": rotation_deg,
            "quality": "manual",
            "method": "manual_two_point",
            "displacement_px": displacement_px,
            "movement_distance_um": float(movementDistanceUm),
            "movement_axis": movementAxis,
            "point1": [float(point1X), float(point1Y)],
            "point2": [float(point2X), float(point2Y)],
        }
        return self.setCalibrationData(
            detectorName=detectorName,
            affineMatrix=affine_matrix,
            objectiveId=objectiveId,
            metrics=metrics,
        )

    # ------------------------------------------------------------------ #
    # API: manual four-point affine calibration                           #
    # ------------------------------------------------------------------ #

    @APIExport(requestType="POST")
    def manualFourPointCalibration(
        self,
        pointA1X: float = 0.0,
        pointA1Y: float = 0.0,
        pointA2X: float = 0.0,
        pointA2Y: float = 0.0,
        movementDistanceXUm: float = 100.0,
        pointB1X: float = 0.0,
        pointB1Y: float = 0.0,
        pointB2X: float = 0.0,
        pointB2Y: float = 0.0,
        movementDistanceYUm: float = 100.0,
        detectorName: str = None,
        objectiveId: str = None,
        previewSubsamplingFactor: float = 1.0,
    ):
        """Compute a full affine calibration from two point-pairs (one per axis).

        Workflow (frontend drives the stage moves):
          1. Mark feature → P_A1, move stage +X, mark same feature → P_A2
          2. Mark feature → P_B1, move stage +Y, mark same feature → P_B2

        The two pixel-shift / stage-shift pairs fully determine a 2×2 affine
        matrix that encodes scale, rotation *and* flip — consistent with the
        automatic ``calibrateStageAffine`` output.

        ``previewSubsamplingFactor``: ratio sensor_pixels / preview_pixels.
        Pass the live-stream subsampling factor so pixel coordinates are
        scaled to full sensor resolution before computation.
        """
        if detectorName is None or detectorName == "":
            detectorName = self._defaultDetectorName()
        objectiveId = self._resolveObjectiveId(objectiveId)

        if movementDistanceXUm <= 0:
            return {"success": False, "error": "movementDistanceXUm must be > 0"}
        if movementDistanceYUm <= 0:
            return {"success": False, "error": "movementDistanceYUm must be > 0"}

        try:
            sub = float(previewSubsamplingFactor) if previewSubsamplingFactor else 1.0
        except (TypeError, ValueError):
            sub = 1.0
        if sub <= 0:
            sub = 1.0

        # Pixel shifts scaled to sensor coordinates
        pixel_shift_x = np.array([
            (pointA2X - pointA1X) * sub,
            (pointA2Y - pointA1Y) * sub,
        ])
        pixel_shift_y = np.array([
            (pointB2X - pointB1X) * sub,
            (pointB2Y - pointB1Y) * sub,
        ])

        min_disp = 1.0
        if np.linalg.norm(pixel_shift_x) < min_disp:
            return {"success": False, "error": "X-axis pixel displacement < 1 px — mark two distinct points or move further."}
        if np.linalg.norm(pixel_shift_y) < min_disp:
            return {"success": False, "error": "Y-axis pixel displacement < 1 px — mark two distinct points or move further."}

        pixel_shifts = np.array([pixel_shift_x, pixel_shift_y])  # (2, 2)
        stage_shifts = np.array([
            [movementDistanceXUm, 0.0],
            [0.0, movementDistanceYUm],
        ])  # (2, 2)

        # Solve for A: stage = pixel @ A^T  →  A^T = inv(pixel_shifts) @ stage_shifts
        try:
            A_T = np.linalg.solve(pixel_shifts, stage_shifts)
        except np.linalg.LinAlgError:
            return {
                "success": False,
                "error": "Pixel shifts are collinear — the four points don't span both axes.",
            }
        A = A_T.T  # 2×2, maps the content displacement to stage µm

        # Quality: with exactly 2 data points the fit is exact (RMSE = 0)
        predicted = pixel_shifts @ A.T
        residuals = stage_shifts - predicted
        rmse = float(np.sqrt(np.mean(np.sum(residuals ** 2, axis=1))))

        # Store it like calibrateStageAffine does: that one maps the registering shift
        # (minus the content displacement), so the same camera gets the same matrix,
        # signs and flips from either workflow.
        A = -A
        det_A = float(np.linalg.det(A))
        # Build 2×3 affine matrix (zero translation — we measured shifts, not positions)
        affine_matrix = [
            [float(A[0, 0]), float(A[0, 1]), 0.0],
            [float(A[1, 0]), float(A[1, 1]), 0.0],
        ]

        metrics = {
            **signed_scales(A),
            "rmse_um": rmse,
            "quality": "manual",
            "method": "manual_four_point",
            "condition_number": float(np.linalg.cond(A)),
            "determinant": det_A,
            "point_a1": [float(pointA1X), float(pointA1Y)],
            "point_a2": [float(pointA2X), float(pointA2Y)],
            "point_b1": [float(pointB1X), float(pointB1Y)],
            "point_b2": [float(pointB2X), float(pointB2Y)],
            "movement_distance_x_um": float(movementDistanceXUm),
            "movement_distance_y_um": float(movementDistanceYUm),
            "pixel_shift_x": [float(pixel_shift_x[0]), float(pixel_shift_x[1])],
            "pixel_shift_y": [float(pixel_shift_y[0]), float(pixel_shift_y[1])],
        }
        return self.setCalibrationData(
            detectorName=detectorName,
            affineMatrix=affine_matrix,
            objectiveId=objectiveId,
            metrics=metrics,
        )

    # ------------------------------------------------------------------ #
    # Internal helpers                                                    #
    # ------------------------------------------------------------------ #

    def _validateCameraIntensity(self, detectorName: str):
        """Check that a detector frame is usable for calibration.

        Returns ``(ok, reason)``. ``ok`` is False when the frame is too dark
        *or* too saturated (clipped) — both starve phase correlation of the
        texture it needs to find a reliable shift. RGB frames are reduced to
        grayscale (matching the calibration grab) but thresholds are keyed off
        the original dtype.
        """
        try:
            detector = self._master.detectorsManager[detectorName]
            if not hasattr(detector, "getLatestFrame"):
                return True, "ok"
            frame = detector.getLatestFrame()
            if frame is None:
                return True, "ok"
            orig_dtype = frame.dtype
            if frame.ndim > 2:  # RGB -> grayscale, matching the calibration grab
                frame = np.mean(frame, axis=2)
            max_val = float(np.max(frame))
            mean_val = float(np.mean(frame))
            if orig_dtype == np.uint8:
                min_threshold = 10
                sat_level = 255.0
            elif orig_dtype == np.uint16:
                min_threshold = 50 if max_val < 4096 else 500
                sat_level = 4095.0 if max_val < 4096 else 65535.0
            else:
                min_threshold = 0.02
                sat_level = max(max_val, 1.0)
            if mean_val <= min_threshold:
                self._logger.warning(
                    f"[{detectorName}] frame too dark (mean={mean_val:.1f}, threshold={min_threshold})"
                )
                return False, f"frame too dark (mean intensity {mean_val:.1f})"
            sat_fraction = float(np.mean(frame >= 0.98 * sat_level))
            if sat_fraction > 0.20:
                self._logger.warning(
                    f"[{detectorName}] frame saturated ({sat_fraction * 100:.0f}% of pixels clipped)"
                )
                return False, f"frame saturated ({sat_fraction * 100:.0f}% of pixels clipped)"
            self._logger.info(
                f"[{detectorName}] intensity OK: mean={mean_val:.1f}, max={max_val:.1f}, "
                f"saturated={sat_fraction * 100:.1f}%"
            )
            return True, "ok"
        except Exception as exc:
            self._logger.warning(f"Intensity validation failed: {exc}")
            return True, "ok"


class PixelCalibrationClass:
    """Camera-to-stage affine calibration math (kept verbatim from the legacy controller)."""

    def __init__(self, parent: PixelCalibrationController, detectorName: str = None):
        self._parent = parent
        self._detectorName = detectorName or parent._defaultDetectorName()

    # ---------- detector access -------------------------------------------------
    @property
    def _detector(self):
        return self._parent._master.detectorsManager[self._detectorName]

    def _grab_timeout_s(self, frameSync: int) -> float:
        """Frame-grab timeout that scales with exposure.

        The grab waits for the frame counter to advance by ``frameSync``. On a
        slow camera (e.g. RGB / long exposure) a fixed 1 s timeout fires before
        a genuinely new frame arrives, so the loop returns a *stale* frame —
        identical to the reference — giving ~0 displacement and an absurd pixel
        size. Scaling the timeout with exposure keeps the grab honest.
        """
        try:
            exposure_s = getDetectorExposureSeconds(self._detector)
        except Exception:
            exposure_s = None
        if not exposure_s or exposure_s <= 0:
            return 2.0
        return max(2.0, (frameSync + 2) * exposure_s + 1.0)

    def _grab_image(self, crop_size: int = 1024, frameSync: int = 3, returnFrameNumber: bool = False):
        # Deterministic path: during a triggered run, fire a software trigger and
        # use the frame it produces — guaranteed exposed after the move/settle.
        if getattr(self, "_useTriggeredGrab", False) and hasattr(self._detector, "snapSync"):
            mFrame = self._detector.snapSync(timeout=self._grab_timeout_s(frameSync))
            if mFrame is None:
                mFrame = self._detector.getLatestFrame(returnFrameNumber=False)
            cur_fn = self._detector.getFrameNumber() if hasattr(self._detector, "getFrameNumber") else -1
            if mFrame.ndim > 2:
                mFrame = np.mean(mFrame, axis=2)
            cropped = np.array(nip.extract(mFrame, (crop_size, crop_size)))
            return (cropped, cur_fn) if returnFrameNumber else cropped
        # Flush first so the frame-counter wait below starts from a frame
        # acquired after the (just-completed) move, not one buffered during it.
        self._flush_camera_buffer()
        timeout_s = self._grab_timeout_s(frameSync)
        t0 = time.time()
        last_fn = -1
        cur_fn = None
        mFrame = None
        iiter = 0 
        while True:
            iiter += 1
            mFrameTmp, cur_fn = self._detector.getLatestFrame(returnFrameNumber=True)
            mFrame = mFrameTmp.copy()
            if last_fn == -1:
                last_fn = cur_fn
            if time.time() - t0 > timeout_s:
                if mFrame is None:
                    mFrame = self._detector.getLatestFrame(returnFrameNumber=False)
                    if mFrame is None:
                        raise RuntimeError("Triggered grab failed: detector returned no frame")
                break
            if cur_fn <= last_fn + frameSync:
                time.sleep(0.01)
            else:
                break
        # self._parent._logger.debug(f"Grabbed frame {cur_fn} after {iiter} iterations in {time.time() - t0:.2f}s")
        if mFrame.ndim > 2:
            mFrame = np.mean(mFrame, axis=2)
        cropped = np.array(nip.extract(mFrame, (crop_size, crop_size)))
        if returnFrameNumber:
            return cropped, cur_fn
        return cropped

    def _get_stage_position(self):
        stage = self._parent._master.positionersManager[
            self._parent._master.positionersManager.getAllDeviceNames()[0]
        ]
        pos = stage.getPosition()
        return np.array([pos["X"], pos["Y"], pos["Z"]])

    def _move_stage(self, position_um):
        stage = self._parent._master.positionersManager[
            self._parent._master.positionersManager.getAllDeviceNames()[0]
        ]
        # Move one axis at a time. A simultaneous multi-axis ("XY") move on the
        # UC2 firmware does not reliably emit a per-command completion, so the
        # blocking call can return *before* the stage has settled — and the
        # orphaned late response then desyncs the serial stream for subsequent
        # moves (the cause of "images grabbed at the wrong position" after the
        # first calibration). Sequential single-axis blocking moves each get a
        # clean completion, keeping the image grabs in sync with the stage.
        stage.move(value=float(position_um[0]), axis="X", is_absolute=True, is_blocking=True)
        stage.move(value=float(position_um[1]), axis="Y", is_absolute=True, is_blocking=True)
        if len(position_um) > 2:
            stage.move(value=float(position_um[2]), axis="Z", is_absolute=True, is_blocking=True)

    def _flush_camera_buffer(self):
        """Drop frames buffered before/during a move so the next grab is post-move.

        ``getLatestFrame`` returns the newest buffered frame, so on its own it is
        not stale — but flushing guarantees the frame-counter wait in
        ``_grab_image`` starts from a frame acquired *after* the stage settled,
        which makes the grab robust even if a move returned a touch early.
        """
        for owner in (self._detector, getattr(self._detector, "_camera", None)):
            if owner is not None and hasattr(owner, "flushBuffer"):
                try:
                    owner.flushBuffer()
                    return
                except Exception:
                    pass

    def _begin_triggered_acquisition(self):
        """Switch the camera to software trigger so each grab is exposed post-move.

        Free-running acquisition buffers frames asynchronously, so a grab can
        return a frame from before the stage settled. Software trigger removes
        that ambiguity. No-op (returns False) if the detector can't trigger.

        Starts the camera first: with Live View off nothing grabbed and every grab
        came back None ('NoneType' object has no attribute 'ndim').
        """
        self._acq = self._parent._master.detectorsManager.startAcquisition()
        det = self._detector
        if not hasattr(det, "snapSync") or not hasattr(det, "setTriggerSource"):
            self._useTriggeredGrab = False
            return False
        try:
            ok = bool(det.setTriggerSource("software"))
        except Exception as exc:
            self._parent._logger.warning(f"Could not enable software trigger: {exc}")
            ok = False
        self._useTriggeredGrab = ok
        if ok:
            self._parent._logger.info("Calibration: camera in software-trigger mode (in-sync grabs)")
        return ok

    def _end_triggered_acquisition(self):
        """Restore continuous (free-run) acquisition for the live view, release the camera."""
        if getattr(self, "_useTriggeredGrab", False):
            self._useTriggeredGrab = False
            try:
                if hasattr(self._detector, "setTriggerSource"):
                    self._detector.setTriggerSource("continuous")
                    self._parent._logger.info("Calibration: camera restored to continuous mode")
            except Exception as exc:
                self._parent._logger.warning(f"Could not restore continuous mode: {exc}")
        acq, self._acq = getattr(self, "_acq", None), None
        if acq is not None:
            try:
                self._parent._master.detectorsManager.stopAcquisition(acq)
            except Exception as exc:
                self._parent._logger.warning(f"Could not release the calibration's camera: {exc}")

    # ---------- main routine ----------------------------------------------------
    def calibrate_affine(
        self,
        detector_name: str = None,
        step_size_um: float = 100.0,
        pattern: str = "cross",
        n_steps: int = 4,
        settle_time: float = 0.5,
        crop_size: int = 1024,
        isDEBUG: bool = False,
        backlash_um: float = 0.0,
        hp_sigma: float = 10.0,
    ):
        """Capture high-pass FFT tracking samples and compute an affine matrix."""
        if detector_name and detector_name != self._detectorName:
            self._detectorName = detector_name
        self._parent._logger.info(
            f"Starting affine calibration on detector '{self._detectorName}'"
        )

        start_position = self._get_stage_position()
        self._parent._logger.info(f"Starting position: {start_position[:2]} µm")

        # Backlash take-up: pre-load the mechanical slack in the SAME direction
        # as the first measurement move, so that move doesn't begin with a
        # direction reversal (which the backlash would otherwise corrupt by up to
        # one backlash distance). We approach `start` from the opposite side, so
        # the final leg of this pre-move travels in the first-step direction.
        if backlash_um > 0:
            # cross starts with +X (then +Y); grid starts at the (-,-) corner.
            first_dir = np.array([-1.0, -1.0, 0.0]) if pattern == "grid" else np.array([1.0, 1.0, 0.0])
            self._parent._logger.info(
                f"Backlash take-up: {backlash_um} µm, loading slack in direction {first_dir[:2]}"
            )
            self._move_stage(start_position - first_dir * backlash_um)
            time.sleep(settle_time)
            self._move_stage(start_position)  # final leg travels in +first_dir
            time.sleep(settle_time)

        time.sleep(settle_time)
        ref_image = self._grab_image(crop_size=crop_size)
        # Build the high-pass FFT template from the reference once; every step
        # correlates against it (illumination-robust, with an honest quality).
        ref_template = high_pass_fft_template(np.array(ref_image), sigma=hp_sigma, pad=False)

        if pattern == "cross":
            offsets = [
                (0, 0),
                (step_size_um, 0),
                (-step_size_um, 0),
                (0, 0),
                (0, step_size_um),
                (0, -step_size_um),
                (0, 0),
            ]
        elif pattern == "grid":
            offsets = []
            half_range = (n_steps - 1) / 2.0
            for i in range(n_steps):
                for j in range(n_steps):
                    offsets.append(((i - half_range) * step_size_um, (j - half_range) * step_size_um))
        else:
            raise ValueError(f"Unknown pattern: {pattern}")

        pixel_shifts = []
        stage_shifts = []
        correlations = []
        self._parent._calibrationProgress["total"] = len(offsets)
        try:
            for idx, (dx, dy) in enumerate(offsets):
                # Cooperative abort point (Stop button) between steps.
                if self._parent._calibrationAbort.is_set():
                    raise _CalibrationAborted()
                self._parent._calibrationProgress.update(
                    {"step": idx, "message": f"Measuring step {idx + 1}/{len(offsets)}…"}
                )
                target = start_position + np.array([dx, dy, 0])
                self._move_stage(target)
                time.sleep(settle_time)
                image = self._grab_image(crop_size=crop_size)
                shift, corr = displacement_from_template(*ref_template, np.array(image))
                pixel_shifts.append(shift)
                stage_shifts.append([dx, dy])
                correlations.append(corr)
                self._parent._calibrationProgress["step"] = idx + 1
                self._parent._logger.debug(
                    f"Step {idx + 1}/{len(offsets)}: stage=({dx:.1f},{dy:.1f}) "
                    f"px=({shift[0]:.2f},{shift[1]:.2f}) corr={corr:.3f}"
                )
                if isDEBUG:
                    import tifffile
                    tifffile.imwrite("affine_calib_image_.tif", image.astype(np.float32), append=True)
        finally:
            try:
                self._move_stage(start_position)
            except Exception:  # pragma: no cover — best-effort recovery
                pass

        pixel_shifts = np.array(pixel_shifts)
        stage_shifts = np.array(stage_shifts)
        correlations = np.array(correlations)

        affine_matrix, inlier_mask, metrics = compute_affine_matrix(pixel_shifts, stage_shifts)
        metrics["mean_correlation"] = float(np.mean(correlations))
        metrics["min_correlation"] = float(np.min(correlations))

        # Degenerate-measurement guard: if commanded moves produced essentially no
        # image displacement, the frames were stale/identical (slow camera, no
        # texture) and the pixel size would be meaningless — fail loudly instead
        # of storing an "arbitrary" calibration.
        nonzero = np.linalg.norm(stage_shifts, axis=1) > 1e-6
        if np.any(nonzero):
            measured_disp = np.linalg.norm(pixel_shifts[nonzero], axis=1)
            if float(np.max(measured_disp)) < 1.0:
                raise RuntimeError(
                    "Calibration failed: commanded stage moves produced < 1 px image "
                    "displacement (stale frames or no visible texture). Increase exposure, "
                    "add contrast/texture to the sample, or increase the step size."
                )

        # Attach a quality verdict so the frontend can warn before applying.
        try:
            ok, msg = validate_calibration(np.array(affine_matrix), metrics, self._parent._logger)
            metrics["validation_ok"] = bool(ok)
            metrics["validation_message"] = str(msg)
        except Exception as exc:  # pragma: no cover - validation must never crash a run
            metrics["validation_ok"] = None
            metrics["validation_message"] = f"validation skipped: {exc}"

        self._parent._logger.info(
            f"Calibration done: quality={metrics.get('quality', 'n/a')} "
            f"rmse={metrics.get('rmse_um', 0):.3f}µm "
            f"rot={metrics.get('rotation_deg', 0):.2f}° "
            f"scale=({metrics.get('scale_x_um_per_pixel', 0):.3f},{metrics.get('scale_y_um_per_pixel', 0):.3f})"
        )

        return {
            "affine_matrix": affine_matrix,
            "metrics": metrics,
            "pixel_displacements": pixel_shifts,
            "stage_displacements": stage_shifts,
            "correlation_values": correlations,
            "inlier_mask": inlier_mask,
            "starting_position": start_position,
        }

    # ---------- backlash measurement -------------------------------------------
    def measure_backlash(
        self,
        axis: str = "X",
        step_size_um: float = 20.0,
        n_steps: int = 8,
        settle_time: float = 0.5,
        crop_size: int = 1024,
        hp_sigma: float = 10.0,
    ):
        """Estimate the backlash of one axis from a reversing, camera-tracked scan.

        The stage approaches from the positive side down to ``-n_steps`` and then
        reverses up to ``+n_steps`` (one direction reversal). The image is tracked
        with the high-pass FFT tracker; the backlash is the value that best
        linearises commanded-stage -> observed-image (see ``fit_backlash_1d``).

        .. note:: Measure with the stage's own backlash compensation **disabled**
            (config backlash = 0). With compensation enabled this reports the
            *residual* backlash that remains after compensation.
        """
        axis = (axis or "X").upper()
        if axis not in ("X", "Y"):
            raise ValueError("axis must be 'X' or 'Y'")
        ax_idx = 0 if axis == "X" else 1

        start_position = self._get_stage_position()
        self._parent._logger.info(
            f"Backlash scan on {axis}: {n_steps} steps of {step_size_um} µm"
        )

        # Commanded offsets: 0 -> -N·d (approach), then reverse up to +N·d.
        down = -step_size_um * np.arange(0, n_steps + 1)
        up = -step_size_um * n_steps + step_size_um * np.arange(1, 2 * n_steps + 1)
        commanded = np.concatenate([down, up])

        self._parent._calibrationProgress.update(
            {"running": True, "total": int(commanded.size), "step": 0,
             "message": f"Backlash {axis}…", "detectorName": self._detectorName}
        )

        ref_template = None
        pixel_shifts = []
        qualities = []
        try:
            for idx, off in enumerate(commanded):
                if self._parent._calibrationAbort.is_set():
                    raise _CalibrationAborted()
                target = start_position.copy()
                target[ax_idx] = start_position[ax_idx] + float(off)
                self._move_stage(target)
                time.sleep(settle_time)
                frame = np.array(self._grab_image(crop_size=crop_size))
                if ref_template is None:
                    ref_template = high_pass_fft_template(frame, sigma=hp_sigma, pad=False)
                    pixel_shifts.append((0.0, 0.0))
                    qualities.append(1.0)
                else:
                    shift, q = displacement_from_template(*ref_template, frame)
                    pixel_shifts.append(shift)
                    qualities.append(q)
                self._parent._calibrationProgress.update(
                    {"step": idx + 1,
                     "message": f"Backlash {axis} {idx + 1}/{commanded.size}"}
                )
        finally:
            try:
                self._move_stage(start_position)
            except Exception:  # pragma: no cover — best-effort recovery
                pass
            self._parent._calibrationProgress["running"] = False

        pts = np.array(pixel_shifts, dtype=float)
        pts_centered = pts - pts.mean(axis=0)
        # Project onto the principal direction of image motion so the estimate is
        # robust to camera rotation (image axes need not align with stage axes).
        _, _, vt = np.linalg.svd(pts_centered, full_matrices=False)
        image_pos = pts_centered @ vt[0]
        fit = fit_backlash_1d(commanded, image_pos)

        result = {
            "axis": axis,
            "backlash_um": float(fit["backlash"]),
            "scale_px_per_um": float(abs(fit["scale"])),
            "residual_px": float(fit["residual_std"]),
            "residual_px_zero_backlash": float(fit["residual_std_zero"]),
            "quality_min": float(np.min(qualities)) if qualities else 0.0,
            "quality_mean": float(np.mean(qualities)) if qualities else 0.0,
            "n_samples": int(commanded.size),
            "step_size_um": float(step_size_um),
        }
        self._parent._logger.info(
            f"Backlash {axis}: {result['backlash_um']:.1f} µm "
            f"(residual {result['residual_px_zero_backlash']:.2f} -> "
            f"{result['residual_px']:.2f} px, min corr {result['quality_min']:.2f})"
        )
        return result


# Copyright (C) 2020-2024 ImSwitch developers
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

