"""One grid that the stage controller scans on its own (see experiment_performance_mode).

Mixed into ExperimentController.
"""
from typing import List

from fastapi import HTTPException

from imswitch.imcommon.model import APIExport
from imswitch.imcontrol.controller.busy import busy_reasons


class FastStageScanMixin:
    """Hardware-triggered fast stage scan."""

    @property
    def fastStageScanIsRunning(self) -> bool:
        return self.performance_mode.is_scan_running()

    @APIExport(runOnUIThread=False)
    def startFastStageScanAcquisition(self,
                      xstart:float=None, xstep:float=500, nx:int=10,
                      ystart:float=None, ystep:float=500, ny:int=10,
                      zstart:float=None, zstep:float=0, nz:int=1,
                      tsettle:float=90, tExposure:float=50,
                      illumination:List[int]=None, led:float=None,
                      tPeriod:float=1, nTimes:int=1,
                      triggerMode:str="hardware") -> str:
        """Start a scan that the stage controller does on its own: it moves, switches the light and
        triggers the camera. Returns at once, with the path of the (first) OME-Zarr below the data
        folder; getExperimentStatus tells when the scan is over, and why if it ended early.

        Rows go in Y, the fields of a row in X, every other row backwards.

        Args:
            xstart, ystart: First field (µm); not given: where the stage stands
            xstep, ystep: From field to field (µm)
            nx, ny: Number of fields in X and Y
            zstart: First plane (µm); not given: where the stage stands. It is there again at the end.
            zstep, nz: From plane to plane (µm), and their number
            tsettle: Wait after each move, with the light on, before the picture (ms)
            tExposure: From the trigger until the stage moves on (ms); longer if the exposure needs it
            illumination: Level of each of the controller's lights 0 to 4; one picture with each that
                is not 0, and it is off afterwards. None: the light is left as it is
            led: Level of the LED array (0-255), one more picture
            tPeriod: From the start of a time point to the start of the next (s)
            nTimes: Number of time points, each in an OME-Zarr of its own
            triggerMode: "hardware": a cable from the controller triggers the camera; "software":
                the computer does when the controller tells it, a little slower
        """
        others = busy_reasons(self._master, self._logger, camera=True)
        why_not = self.performance_mode.cannot_scan()
        if others or why_not:
            raise HTTPException(status_code=409, detail=f"Refused: {', '.join(others) or why_not}.")
        return self.performance_mode.scan_grid(
            nTimes, tPeriod, triggerMode == "software", xstart=xstart, xstep=xstep, nx=nx,
            ystart=ystart, ystep=ystep, ny=ny, zstart=zstart, zstep=zstep, nz=nz, tsettle=tsettle,
            tExposure=tExposure, illumination=illumination, led=led)

    @APIExport(runOnUIThread=False, runInThreadpool=True)
    def stopFastStageScanAcquisition(self):
        """Stop the stage at once; the pictures taken so far are saved."""
        return self.performance_mode.stop_scan()
