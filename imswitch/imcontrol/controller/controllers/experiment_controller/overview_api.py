"""The plate map's overview layer, and the background-task status the stitching reports through.

Mixed into ExperimentController; the methods keep their state on ``self``. The pictures come
from the Slide Scanner's tray overview (SlideScannerController.captureTrayOverview). The
earlier per-slide registration (clicked corners, snapshots, autonomous slot visits) is gone.
"""
import base64
import threading
from typing import Optional

import cv2
import numpy as np
from fastapi import HTTPException

from imswitch.imcommon.model import APIExport
from imswitch.imcontrol.model import slide_scan


class OverviewRegistrationMixin:
    """Overview pictures for the plate map; async bookkeeping shared with the stitching."""

    @APIExport()
    def getOverviewOverlayData(self, camera_name: str = "", layout_name: str = slide_scan.TRAY_NAME):
        """The overview camera's picture of each slide, for the plate map:
        {"cameraName", "layoutName", "slides": {slot: {imageBase64, stageBounds, ...}}}. Slides of
        the 4-slide tray only; other layouts get none."""
        slides = {}
        if layout_name == slide_scan.TRAY_NAME:
            try:
                scanner = self._master.getController("SlideScanner")
                slides = scanner.traySlidePictures() if scanner is not None else {}
            except Exception as e:
                self._logger.warning(f"No tray overview for the plate map: {e}")
        return {"cameraName": camera_name, "layoutName": layout_name, "slides": slides}

    @APIExport(requestType="POST")
    def snapOverviewImage(self, slot_id: str = "1", camera_name: str = ""):
        """One frame of the overview camera as it is, lights untouched (the hardware tests use
        it to see a light's effect; the Slide Scanner's snapOverviewCamera switches to the
        overview light): {"imageBase64", "imageMimeType", "stagePosition"}. 400 without an
        overview camera. ``slot_id`` and ``camera_name`` are ignored (kept for old callers)."""
        cam = self._overviewCamera()
        if cam is None:
            raise HTTPException(status_code=400, detail="Overview camera not available")
        frame = cam.getLatestFrame()
        if frame is None:
            raise HTTPException(status_code=500, detail="No frame from overview camera")
        frame = np.ascontiguousarray(frame)
        if frame.ndim == 3 and frame.shape[2] >= 3:      # ImSwitch carries RGB, OpenCV writes BGR
            frame = cv2.cvtColor(np.ascontiguousarray(frame[..., :3]), cv2.COLOR_RGB2BGR)
        _, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
        pos = {}
        try:
            pos = self.mStage.getPosition() if self.mStage is not None else {}
        except Exception:
            pass
        return {"imageBase64": base64.b64encode(jpg.tobytes()).decode("ascii"), "imageMimeType": "image/jpeg",
                "stagePosition": {k.lower(): float(pos.get(k, 0.0)) for k in ("X", "Y", "Z")}}

    def _overviewCamera(self):
        """The detector of experiment.overviewCameraName, else one named ObservationCamera, else None."""
        names = self._master.detectorsManager.getAllDeviceNames()
        for name in (getattr(self._master.experimentManager, "overviewCameraName", None), "ObservationCamera"):
            if name and name in names:
                return self._master.detectorsManager[name]
        return None

    # -- background tasks (ashlar stitching) ------------------------------------------------------
    def _tryStartOverviewAsync(self, task_name: str) -> bool:
        """Reserve the single background-task slot. Returns False if busy."""
        with self._overview_async_lock:
            t = self._overview_async_thread
            if t is not None and t.is_alive():
                return False
            self._overview_async_status = {"running": True, "task": task_name, "result": None,
                                           "error": None, "message": ""}
            self._overview_async_thread = None
            return True

    def _finishOverviewAsync(self, result=None, error=None) -> None:
        with self._overview_async_lock:
            self._overview_async_status = {"running": False,
                                           "task": self._overview_async_status.get("task"),
                                           "result": result, "error": error}

    @APIExport(requestType="GET")
    def getOverviewAsyncStatus(self):
        """Return the current background-task state for polling."""
        with self._overview_async_lock:
            return dict(self._overview_async_status)

    def _init_overview(self):
        self._overview_async_lock = threading.Lock()
        self._overview_async_thread: Optional[threading.Thread] = None
        self._overview_async_status: dict = {"running": False, "task": None, "result": None, "error": None}
        self._ashlar_proc = None  # subprocess.Popen handle for the running ashlar process


# Copyright (C) 2025 Benedict Diederich
