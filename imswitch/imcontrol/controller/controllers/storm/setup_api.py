"""STORMReconController endpoints for what comes before a run: the region of the camera that is
read out, and a few test frames to find the analysis settings with."""
import base64
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from fastapi import HTTPException

from imswitch.imcommon.model import APIExport
from imswitch.imcontrol.controller.busy import busy_reasons
from imswitch.imcontrol.controller.lights import light_back, light_on
from imswitch.imcontrol.model.io.burst import BurstRecorder
from imswitch.imcontrol.model.smlm import (
    FRAME, PHOTONS, PRECISION, SIGMA, Localizer, judge_frames, render_detections,
    suggest_settings)
from imswitch.imcontrol.model.storm_models import STORMProcessingRequest, STORMTestRequest


class SetupApiMixin:

    def _init_setup(self):
        self._region_before: Optional[Dict[str, Any]] = None    # what the page found
        self._restore_region = False                            # when the run has ended
        self._test: Optional[Dict[str, Any]] = None             # frames, pixel_nm, exposure_ms

    # ------------------------------------------------------------------ camera region
    @APIExport(runInThreadpool=True)
    def setSTORMRegion(self, width: int = 0, height: int = 0, x: Optional[int] = None,
                       y: Optional[int] = None) -> Dict[str, Any]:
        """Read out only ``width`` x ``height`` camera pixels from (x, y), or around the middle
        of the sensor without x and y; width 0 reads all of it. ``restoreSTORMRegion`` brings
        back what was set before the first call. Returns the region in use. Moves nothing."""
        if self.isSTORMRunning():
            raise HTTPException(status_code=409, detail="A STORM run is using the camera.")
        detector = self._detector(None)
        before = self._region(detector)
        if before is None:
            raise HTTPException(status_code=400, detail="This camera has no adjustable region.")
        full = before["fullShape"]
        if width > 0 and height > 0:
            size = (min(width, full[0]), min(height, full[1]))
            start = [(f - s) // 2 if v is None else min(max(v, 0), f - s)
                     for v, f, s in zip((x, y), full, size)]
            self._set_region(detector, start, size)
        else:
            self._set_region(detector)
        if self._region_before is None:
            self._region_before = before
        return self._region(detector)

    @APIExport(runInThreadpool=True)
    def restoreSTORMRegion(self) -> Dict[str, Any]:
        """Give the camera region back as it was before ``setSTORMRegion``: at once, or when the
        running recording has ended. The STORM page calls it when it is left."""
        if self._region_before is None:
            return {"restored": False, "region": self._region(self._detector(None))}
        if self.isSTORMRunning():
            self._restore_region = True
            return {"restored": False, "afterRun": True}
        detector, before = self._detector(None), self._region_before
        if before["shape"] == before["fullShape"]:
            self._set_region(detector)
        else:
            self._set_region(detector, before["frameStart"], before["shape"])
        self._region_before, self._restore_region = None, False
        return {"restored": True, "region": self._region(detector)}

    def _set_region(self, detector, start=None, size=None) -> None:
        result = self._master.getController("Settings").setDetectorROI(
            detector.name, start and tuple(start), size and tuple(size), fullFrame=size is None)
        if result.get("status") != "ok":
            raise HTTPException(status_code=400, detail=f"Camera region: {result.get('error')}")

    # ------------------------------------------------------------------ test frames
    @APIExport(requestType="POST")
    def snapSTORMTestFrames(self, request: STORMTestRequest) -> Dict[str, Any]:
        """Take a few frames and fit them, to set up the analysis before a run.

        Switches ``lights`` on for these frames only and puts them back as they were. Moves
        nothing and saves nothing; the frames stay in memory for ``fitSTORMTestFrames``, so
        that trying other settings needs no more light. Returns what that returns, with
        settings suggested from the frames. 409 while something else uses the microscope.
        """
        with self._start_lock:
            others = busy_reasons(self._master, self._logger, camera=True)
            if others:
                raise HTTPException(status_code=409, detail=f"Refused: {', '.join(others)}.")
            detector = self._detector(request.detector_name)
            if request.exposure_time is not None:
                self._master.getController("Settings").setDetectorExposureTime(
                    detector.name, request.exposure_time)
            frames = self._take_with_lights(detector, request.lights, request.frames)
        self._test = {"frames": frames, "pixel_nm": self._pixel_nm(detector),
                      "exposure_ms": self._exposure_ms(detector)}
        return self._fit_test(suggest_settings(frames, self._settings, self._test["pixel_nm"]))

    def _take_with_lights(self, detector, lights: Dict[str, float], n: int) -> List[np.ndarray]:
        self._check_lights(lights)
        frames: List[np.ndarray] = []
        before = []
        try:
            for name, value in lights.items():
                before.append(light_on(self._master, {"name": name, "intensity": value},
                                       self._logger, "STORM test"))
            burst = BurstRecorder(detector, None, n_frames=n + 1,
                                  on_frames=lambda block, first: frames.extend(block)).start()
            # ten exposures more than needed, and time for a camera to start
            if not burst.wait(10 + (n + 10) * (self._exposure_ms(detector) or 100) / 1000):
                burst.stop()
        finally:
            for state in reversed(before):
                light_back(self._master, state, self._logger, "STORM test")
        if len(frames) < 2:
            raise HTTPException(status_code=500, detail="The camera delivered no frames.")
        return frames[1:]       # the first was partly exposed before the light was on

    def _check_lights(self, lights: Dict[str, float]) -> None:
        for name, value in lights.items():
            if name not in self._master.lasersManager.getAllDeviceNames():
                raise HTTPException(status_code=400, detail=f"No light {name}")
            top = getattr(self._master.lasersManager[name], "valueRangeMax", None)
            if value <= 0 or (top is not None and value > top):
                raise HTTPException(status_code=400,
                                    detail=f"{name}: {value:g} is not above 0 and up to {top}")

    @APIExport(requestType="POST")
    def fitSTORMTestFrames(self, request: STORMProcessingRequest, frame: int = 0,
                           maxSize: int = 900) -> Dict[str, Any]:
        """Fit the test frames again with other settings (not stored: that is
        ``setSTORMProcessingParameters``). ``perFrame`` localizations, medians (photons,
        ``precisionNm``, ``sigmaPx``), histograms, ``notes`` in words, and ``picture``, a JPEG
        data URL of test frame ``frame`` with the localizations circled. 404 without frames."""
        if self._test is None:
            raise HTTPException(status_code=404, detail="Take test frames first.")
        return self._fit_test(request.processing_parameters, frame, maxSize)

    def _fit_test(self, settings, frame: int = 0, max_size: int = 900) -> Dict[str, Any]:
        frames = self._test["frames"]
        pixel_nm = settings.pixel_size_nm or self._test["pixel_nm"]
        localizer = Localizer(settings.model_copy(update={"remove_static": False}))
        found = localizer.localize(frames, 0, pixel_nm)
        frame = min(max(frame, 0), len(frames) - 1)
        picture = render_detections(frames[frame], found[found[:, FRAME] == frame],
                                    settings.psf_sigma_px, max(64, min(max_size, 2048)))
        _, data = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 90])

        def median(column, factor=1.0):
            return float(np.median(found[:, column])) * factor if len(found) else None

        def histogram(column, factor=1.0):
            if not len(found):
                return None
            values = found[:, column] * factor
            counts, edges = np.histogram(values, 20, (0, float(np.percentile(values, 98)) * 1.1))
            return {"counts": counts.tolist(), "edges": edges.tolist()}

        return {"success": True, "parameters": settings.model_dump(), "frames": len(frames),
                "frame": frame, "exposureMs": self._test["exposure_ms"], "pixelSizeNm": pixel_nm,
                "perFrame": len(found) / len(frames), "photons": median(PHOTONS),
                "precisionNm": median(PRECISION, pixel_nm), "sigmaPx": median(SIGMA),
                "offsetAdu": localizer.offset, "brightest": int(max(f.max() for f in frames)),
                "histograms": {"photons": histogram(PHOTONS),
                               "precisionNm": histogram(PRECISION, pixel_nm),
                               "sigmaPx": histogram(SIGMA)},
                "notes": judge_frames(frames, found, settings.psf_sigma_px),
                "picture": "data:image/jpeg;base64," + base64.b64encode(data).decode()}
