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
from imswitch.imcontrol.model.smlm_focus import FocusKeeper, WidthMeter
from imswitch.imcontrol.model.smlm_report import save_trace
from imswitch.imcontrol.model.storm_models import (
    STORMAcquisitionParameters, STORMProcessingParameters, STORMProcessingRequest,
    STORMReconstructionRequest)
from imswitch.imcontrol.model.system_load import system_load
from imswitch.imcontrol.model.websmlm import BRIDGE

from ..basecontrollers import ImConWidgetController
from ..busy import busy_reasons
from ..lights import set_light
from .storm.runs_api import RunsApiMixin
from .storm.setup_api import SetupApiMixin


class STORMReconController(SetupApiMixin, RunsApiMixin, ImConWidgetController):
    """Linked to the STORM page. Camera region and test frames are in storm/setup_api.py,
    stored runs in storm/runs_api.py."""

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
        self._focus: Optional[FocusKeeper] = None
        self._init_setup()
        self._init_runs()

    # ------------------------------------------------------------------ run
    @APIExport(requestType="POST")
    def startSTORMReconstructionLocal(self, request: STORMReconstructionRequest) -> Dict[str, Any]:
        """Record every frame of the camera and localize the molecules meanwhile.

        Returns at once; ends after ``max_frames``, ``duration_s`` or with
        ``stopSTORMReconstructionLocal``. Switches no light on; when the recording ends all
        lights go off unless ``lights_off_after`` is false. Moves nothing, except Z by at most
        ``focus.limit_um`` µm when ``focus`` is given. Files go to
        ``<data>/STORMController/<date>_<session>/``: the raw frames, ``*_frames.csv`` (camera
        frame numbers and times), ``*_locs.csv`` (nm, photons; ThunderSTORM columns, as
        measured), ``*_drift.csv`` (nm, to subtract) and ``*_reconstruction.ome.tiff`` (drift
        taken out). 409 while something else uses the microscope.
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
        session = f"{stamp}_{session}"
        if acq.focus is not None and not acq.process_locally:
            raise HTTPException(status_code=400, detail="Following the focus needs the "
                                "localizations: let this computer localize.")
        path = csv = folder = live = None
        if save:
            folder = (Path(dirtools.UserFileDirs.getValidatedDataPath())
                      / "STORMController" / session)
            folder.mkdir(parents=True)
            suffix = "zarr" if acq.save_format == "omezarr" else "tiff"
            path = folder / f"{session}.ome.{suffix}"
            csv = folder / f"{session}_locs.csv"
        pixel_nm = self._pixel_nm(detector)
        if acq.process_locally:
            live = LiveLocalization(self._settings, pixel_nm, csv)
        burst = BurstRecorder(
            detector, path, n_frames=acq.max_frames if acq.max_frames > 0 else None,
            duration_s=acq.duration_s, on_frames=self._on_frames, pixel_size_um=pixel_nm / 1000,
            exposure_ms=self._exposure_ms(detector), annotations={
                "storm": {"session": session, **self._settings.model_dump()}})
        focus = self._focus_keeper(acq.focus, burst, live) if acq.focus else None
        self._launch(burst, live, folder, session, focus, acq.lights_off_after)
        self._logger.info(f"STORM run {session} started, saving to {folder}")
        return {"success": True, "session_id": session,
                "data_directory": str(folder) if folder else None,
                "message": "STORM acquisition started"}

    def _launch(self, source, live: Optional[LiveLocalization], folder: Optional[Path],
                session: str, focus: Optional[FocusKeeper] = None,
                lights_off: bool = False, offset: Optional[float] = None) -> None:
        """Start ``source`` (a BurstRecorder or a StackReplay) and the thread that finishes.
        ``offset``: that of the camera where it is known before the first frame."""
        self._burst, self._live, self._focus = source, live, focus
        self._folder, self._session = folder, session
        self._reconstruction_path, self._offset = None, offset
        BRIDGE.start()
        try:
            source.start()
        except Exception as e:
            BRIDGE.end()
            if live:
                live.stop()
            if lights_off:
                self._lights_off()
            raise HTTPException(status_code=500, detail=f"The camera did not start: {e}") from e
        if focus is not None:
            focus.start()
        self._finisher = threading.Thread(
            target=self._finish, args=(source, live, folder, focus, lights_off), daemon=True,
            name="STORMFinish")
        self._finisher.start()

    def _focus_keeper(self, check, burst: BurstRecorder, live: LiveLocalization) -> FocusKeeper:
        manager = self._master.positionersManager
        stage = next((manager[name] for name in manager.getAllDeviceNames()
                      if "Z" in manager[name].axes), None)
        if stage is None:
            raise HTTPException(status_code=400, detail="There is no Z axis to focus with.")
        meter = WidthMeter(lambda: burst.received - 1)
        live.on_found = meter.on_found
        return FocusKeeper(
            lambda um: stage.move(value=um, axis="Z", is_absolute=False, is_blocking=True),
            meter, check.every_s, check.step_um, check.limit_um,
            away=-getattr(stage, "zTowardSign", 1))

    def _lights_off(self) -> None:
        for name, light in getattr(self._master, "lasersManager", ()):
            try:
                if getattr(light, "enabled", True):
                    set_light(self._master, name, enabled=False)
            except Exception as e:
                self._logger.error(f"Could not switch {name} off after the STORM run: {e}")

    def _on_frames(self, frames, first_index: int) -> None:
        if self._live is not None:
            self._live.on_frames(frames, first_index)
        elif self._offset is None:
            self._offset = self._settings.offset_adu
            if self._offset is None:
                self._offset = estimate_offset(frames[0])
        BRIDGE.on_frames(frames, first_index)

    def _finish(self, source, live: Optional[LiveLocalization], folder: Optional[Path],
                focus: Optional[FocusKeeper], lights_off: bool) -> None:
        """When the recording ended, by itself or by a stop: lights off, finish the analysis,
        save it, and give the camera region back if the page was left meanwhile."""
        source.wait()
        if lights_off:
            self._lights_off()
        BRIDGE.end()
        if focus is not None:
            focus.stop()
        if live is not None:
            live.stop()
            if folder is not None and live.reconstruction is not None:
                self._save_analysis(live, folder)
        if folder is not None:
            self._save_summary(source, live, folder, focus)
        if self._restore_region:
            self._finisher = None       # the run is over, its region may go
            try:
                self.restoreSTORMRegion()
            except Exception as e:
                self._logger.warning(f"The camera region was not given back: {e}")

    def _save_analysis(self, live: LiveLocalization, folder: Path) -> None:
        try:
            stats = {k: v for k, v in live.stats().items() if k != "history"}
            image = np.minimum(live.reconstruction.image, 65535).astype(np.uint16)
            path = folder / f"{folder.name}_reconstruction.ome.tiff"
            save_image(str(path), image, axes="YX",
                       pixel_size_um=live.reconstruction.super_resolution_pixel_nm / 1000,
                       annotations={"storm": {**live.settings.model_dump(), **stats}})
            if live.reconstruction.drift is not None:
                save_trace(folder / f"{folder.name}_drift.csv",
                           np.array(live.reconstruction.drift.trace))
            self._reconstruction_path = str(path)
        except Exception as e:
            live.error = f"The reconstruction was not saved: {e}"
            self._logger.error(live.error, exc_info=True)

    def _save_summary(self, source, live: Optional[LiveLocalization], folder: Path,
                      focus: Optional[FocusKeeper]) -> None:
        summary: Dict[str, Any] = {"settings": self._settings.model_dump(),
                                   "recording": source.status()}
        if live is not None:
            summary.update(settings=live.settings.model_dump(), pixel_size_nm=live.pixel_nm,
                           analysis={k: v for k, v in live.stats().items() if k != "history"},
                           focus=focus.status() if focus else None)
        try:
            (folder / f"{folder.name}_storm.json").write_text(json.dumps(summary, indent=1))
        except OSError as e:
            self._logger.error(f"The summary of the run was not saved: {e}")

    @APIExport(runInThreadpool=True)
    def stopSTORMReconstructionLocal(self) -> Dict[str, Any]:
        """Stop the run; returns when every recorded frame is written and analysed."""
        if not self.isSTORMRunning():
            return {"success": False, "error": "No acquisition active"}
        burst, finisher = self._burst, self._finisher
        burst.stop()
        finisher.join()
        status = burst.status()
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
        second; None when only webSMLM localizes), ``focus`` (how far Z followed it, µm),
        ``webSMLM`` (the connected page) and ``system`` (load of the computer, data disk).
        ``data_folder`` is the run's folder below the data folder, for the File Manager."""
        running = self.isSTORMRunning()
        analysis = self._live.stats() if self._live else None
        offset = analysis["offsetAdu"] if analysis else None
        return {
            "isReconstructing": running, "acquisition_active": running,
            "session_id": self._session,
            "data_directory": str(self._folder) if self._folder else None,
            "data_folder": self._below_data(self._folder) if self._folder else None,
            "offsetAdu": self._offset if offset is None else offset,
            "last_reconstruction_path": self._reconstruction_path,
            "recording": self._burst.status() if self._burst else None,
            "analysis": analysis,
            "focus": self._focus.status() if self._focus else None,
            "webSMLM": BRIDGE.status(),
            "system": system_load(self._folder or dirtools.UserFileDirs.getValidatedDataPath()),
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
