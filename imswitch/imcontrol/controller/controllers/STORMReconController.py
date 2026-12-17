"""STORM / SMLM: every camera frame to disk, localized on the fly.

The recording is a ``BurstRecorder`` (no frame is skipped for the analysis), the analysis a
``LiveLocalization`` on its own thread, and webSMLM can look at the same frames through
``model/websmlm.py``. docs/STORM_INLOOP_ANALYSIS.md describes the whole chain.
"""
import datetime
import json
import re
import threading
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np
from fastapi import HTTPException, Response

from imswitch.imcommon.model import APIExport, dirtools, initLogger
from imswitch.imcontrol.model.aufgaben.storage import save_image
from imswitch.imcontrol.model.io.burst import BurstRecorder
from imswitch.imcontrol.model.smlm import LiveLocalization, estimate_offset, render_detections
from imswitch.imcontrol.model.storm_models import (
    STORMAcquisitionParameters, STORMProcessingParameters, STORMProcessingRequest,
    STORMReconstructionRequest)
from imswitch.imcontrol.model.websmlm import BRIDGE

from ..basecontrollers import ImConWidgetController
from ..busy import busy_reasons


class STORMReconController(ImConWidgetController):
    """Linked to the STORM page."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._logger = initLogger(self, tryInheritParent=True)
        self._settings = STORMProcessingParameters()
        self._start_lock = threading.Lock()
        self._burst: Optional[BurstRecorder] = None
        self._live: Optional[LiveLocalization] = None
        self._finisher: Optional[threading.Thread] = None
        self._session: Optional[str] = None
        self._folder: Optional[Path] = None
        self._reconstruction_path: Optional[str] = None
        self._offset: Optional[float] = None    # for webSMLM when nothing is localized here

    # ------------------------------------------------------------------ run
    @APIExport(requestType="POST")
    def startSTORMReconstructionLocal(self, request: STORMReconstructionRequest) -> Dict[str, Any]:
        """Record every frame of the camera and localize the molecules meanwhile.

        Returns at once; ends after ``max_frames``, ``duration_s`` or with
        ``stopSTORMReconstructionLocal``. Moves nothing and switches no light. Files go to
        ``<data>/STORMController/<date>_<session>/``: the raw frames, ``*_frames.csv`` (camera
        frame numbers and times), ``*_locs.csv`` (nm, photons; ThunderSTORM columns) and
        ``*_reconstruction.ome.tiff``. 409 while something else uses the microscope.
        """
        with self._start_lock:
            others = busy_reasons(self._master, self._logger, camera=True)
            if others:
                raise HTTPException(status_code=409, detail=f"Refused: {', '.join(others)}.")
            acq = request.acquisition_parameters
            if request.processing_parameters is not None:
                self._settings = request.processing_parameters
            detector = self._detector(acq.detector_name)
            self._prepare_camera(detector, acq)
            return self._start(detector, acq, request.session_id, request.save_enabled)

    def _detector(self, name: Optional[str]):
        names = self._master.detectorsManager.getAllDeviceNames()
        if name is not None and name not in names:
            raise HTTPException(status_code=400, detail=f"No camera {name}; there is {names}")
        return self._master.detectorsManager[name or names[0]]

    def _prepare_camera(self, detector, acq: STORMAcquisitionParameters) -> None:
        settings = self._master.getController("Settings")
        if acq.crop_enabled and acq.crop_width and acq.crop_height:
            result = settings.setDetectorROI(detector.name, (acq.crop_x, acq.crop_y),
                                             (acq.crop_width, acq.crop_height))
            if result.get("status") != "ok":
                raise HTTPException(status_code=400, detail=f"Crop: {result.get('error')}")
        if acq.exposure_time is not None:
            settings.setDetectorExposureTime(detector.name, acq.exposure_time)

    def _start(self, detector, acq, session: Optional[str], save: bool) -> Dict[str, Any]:
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        session = re.sub(r"[^\w.-]+", "_", session or "storm").strip("._") or "storm"
        self._session = f"{stamp}_{session}"
        self._folder = self._live = self._reconstruction_path = self._offset = None
        path = csv = None
        if save:
            self._folder = (Path(dirtools.UserFileDirs.getValidatedDataPath())
                            / "STORMController" / self._session)
            self._folder.mkdir(parents=True)
            suffix = "zarr" if acq.save_format == "omezarr" else "tiff"
            path = self._folder / f"{self._session}.ome.{suffix}"
            csv = self._folder / f"{self._session}_locs.csv"
        pixel_nm = self._pixel_nm(detector)
        if acq.process_locally:
            self._live = LiveLocalization(self._settings, pixel_nm, csv)
        self._burst = BurstRecorder(
            detector, path, n_frames=acq.max_frames if acq.max_frames > 0 else None,
            duration_s=acq.duration_s, on_frames=self._on_frames, pixel_size_um=pixel_nm / 1000,
            exposure_ms=self._exposure_ms(detector), annotations={
                "storm": {"session": self._session, **self._settings.model_dump()}})
        BRIDGE.start()
        try:
            self._burst.start()
        except Exception as e:
            BRIDGE.end()
            if self._live:
                self._live.stop()
            raise HTTPException(status_code=500, detail=f"The camera did not start: {e}") from e
        self._finisher = threading.Thread(
            target=self._finish, args=(self._burst, self._live, self._folder), daemon=True,
            name="STORMFinish")
        self._finisher.start()
        self._logger.info(f"STORM run {self._session} started, saving to {self._folder}")
        return {"success": True, "session_id": self._session,
                "data_directory": str(self._folder) if self._folder else None,
                "message": "STORM acquisition started"}

    def _on_frames(self, frames, first_index: int) -> None:
        if self._live is not None:
            self._live.on_frames(frames, first_index)
        elif self._offset is None:
            self._offset = self._settings.offset_adu
            if self._offset is None:
                self._offset = estimate_offset(frames[0])
        BRIDGE.on_frames(frames, first_index)

    def _finish(self, burst: BurstRecorder, live: Optional[LiveLocalization],
                folder: Optional[Path]) -> None:
        """When the recording ended, by itself or by a stop: finish the analysis, save it."""
        burst.wait()
        BRIDGE.end()
        if live is None:
            return
        live.stop()
        if folder is None or live.reconstruction is None:
            return
        try:
            stats = {k: v for k, v in live.stats().items() if k != "history"}
            pixel_um = live.reconstruction.super_resolution_pixel_nm / 1000
            image = np.minimum(live.reconstruction.image, 65535).astype(np.uint16)
            path = folder / f"{folder.name}_reconstruction.ome.tiff"
            save_image(str(path), image, axes="YX", pixel_size_um=pixel_um,
                       annotations={"storm": {**live.settings.model_dump(), **stats}})
            (folder / f"{folder.name}_storm.json").write_text(json.dumps(
                {"settings": live.settings.model_dump(), "pixel_size_nm": live.pixel_nm,
                 "recording": burst.status(), "analysis": stats}, indent=1))
            self._reconstruction_path = str(path)
        except Exception as e:
            live.error = f"The reconstruction was not saved: {e}"
            self._logger.error(live.error, exc_info=True)

    @APIExport(runInThreadpool=True)
    def stopSTORMReconstructionLocal(self) -> Dict[str, Any]:
        """Stop the run; returns when every recorded frame is written and analysed."""
        if not self.isSTORMRunning():
            return {"success": False, "error": "No acquisition active"}
        self._burst.stop()
        self._finisher.join()
        status = self._burst.status()
        return {"success": status["error"] is None, "session_id": self._session,
                "final_reconstruction_path": self._reconstruction_path,
                "data_directory": str(self._folder) if self._folder else None,
                "message": f"{status['written']} frames recorded, "
                           f"{status['lostCamera'] + status['lostDisk']} lost",
                "error": status["error"]}

    @APIExport()
    def isSTORMRunning(self) -> bool:
        """True from the start until the last file of the run is written."""
        return self._finisher is not None and self._finisher.is_alive()

    @APIExport(runInThreadpool=True)
    def startFastSTORMAcquisition(self, session_id: Optional[str] = None,
                                  exposure_time: Optional[float] = None, max_frames: int = -1,
                                  save_format: str = "tiff", process_locally: bool = False
                                  ) -> Dict[str, Any]:
        """``startSTORMReconstructionLocal`` as a GET: by default only the raw frames."""
        return self.startSTORMReconstructionLocal(STORMReconstructionRequest(
            session_id=session_id, acquisition_parameters=STORMAcquisitionParameters(
                exposure_time=exposure_time, max_frames=max_frames, save_format=save_format,
                process_locally=process_locally)))

    @APIExport(runInThreadpool=True)
    def stopFastSTORMAcquisition(self) -> Dict[str, Any]:
        """The same as ``stopSTORMReconstructionLocal``."""
        return self.stopSTORMReconstructionLocal()

    # ------------------------------------------------------------------ settings
    @APIExport(requestType="POST")
    def setSTORMProcessingParameters(self, request: STORMProcessingRequest) -> Dict[str, Any]:
        """How blinks are found and fitted; a running analysis takes it over at once (the
        pixel sizes with the next run)."""
        self._settings = request.processing_parameters
        if self._live is not None and self.isSTORMRunning():
            self._live.set_settings(self._settings)
        return {"success": True, "parameters": self._settings.model_dump()}

    @APIExport()
    def getSTORMProcessingParameters(self) -> Dict[str, Any]:
        """The settings, their JSON schema (ranges, descriptions), the camera pixel in the
        sample (nm) that applies and ``region``, the part of the sensor that is read out
        (``frameStart``, ``shape``, ``fullShape``, all (x, y) in px)."""
        detector = self._detector(None)
        return {"success": True, "parameters": self._settings.model_dump(),
                "schema": STORMProcessingParameters.model_json_schema(),
                "pixelSizeNm": self._pixel_nm(detector),
                "exposureMs": self._exposure_ms(detector), "detectorName": detector.name,
                "croppable": bool(getattr(detector, "croppable", False)),
                "region": self._region(detector)}

    @staticmethod
    def _region(detector) -> Optional[Dict[str, Any]]:
        try:
            return {key: [int(v) for v in getattr(detector, key)[:2]]
                    for key in ("frameStart", "shape", "fullShape")}
        except Exception:
            return None

    def _pixel_nm(self, detector) -> float:
        return float(self._settings.pixel_size_nm or 1000 * detector.pixelSizeUm[-1])

    @staticmethod
    def _exposure_ms(detector) -> Optional[float]:
        try:
            return float(detector.getParameter("exposure"))
        except Exception:
            return None

    # ------------------------------------------------------------------ results
    @APIExport()
    def getSTORMReconstructionStatus(self) -> Dict[str, Any]:
        """The running or last run: ``recording`` (frames, fps, lost frames), ``analysis``
        (localizations, medians of the latest ones, skipped frames, one line of history per
        second; None when only webSMLM localizes) and ``webSMLM`` (the connected page).
        ``data_folder`` is the run's folder below the data folder, for the File Manager."""
        running = self.isSTORMRunning()
        return {
            "isReconstructing": running, "acquisition_active": running,
            "session_id": self._session,
            "data_directory": str(self._folder) if self._folder else None,
            "data_folder": f"/{self._folder.parent.name}/{self._folder.name}"
                           if self._folder else None,
            "offsetAdu": self._live.stats()["offsetAdu"] if self._live else self._offset,
            "last_reconstruction_path": self._reconstruction_path,
            "recording": self._burst.status() if self._burst else None,
            "analysis": self._live.stats() if self._live else None,
            "webSMLM": BRIDGE.status(),
        }

    @APIExport()
    def getSTORMStatus(self) -> Dict[str, Any]:
        """The same as ``getSTORMReconstructionStatus``."""
        return self.getSTORMReconstructionStatus()

    @APIExport()
    def getLastReconstructedImagePath(self) -> Optional[str]:
        """Path of the last saved reconstruction (OME-TIFF, localizations per pixel), or None."""
        return self._reconstruction_path

    @APIExport(runInThreadpool=True)
    def getSTORMImage(self, kind: str = "reconstruction", maxSize: int = 1024):
        """A JPEG of the running or last run, long side <= maxSize px: ``reconstruction``,
        ``widefield`` (the mean frame) or ``frame`` (the latest frame, its localizations
        circled). 404 before the first frames are analysed."""
        live = self._live
        size = max(64, min(int(maxSize), 4096))
        if kind not in ("reconstruction", "widefield", "frame"):
            raise HTTPException(status_code=400, detail="kind: reconstruction, widefield or frame")
        if live is None or live.reconstruction is None or live.last is None:
            raise HTTPException(status_code=404, detail="nothing analysed yet")
        if kind == "frame":
            picture = render_detections(*live.last, live.settings.psf_sigma_px, size)
        else:
            picture = live.reconstruction.render(kind, size)
        ok, data = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 90])
        return Response(content=data.tobytes() if ok else b"", media_type="image/jpeg",
                        headers={"Cache-Control": "no-store"})

    def closeEvent(self):
        if self._burst is not None:
            self._burst.stop()


# Copyright (C) 2020-2024 ImSwitch developers
# This file is part of ImSwitch.
#
# ImSwitch is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
