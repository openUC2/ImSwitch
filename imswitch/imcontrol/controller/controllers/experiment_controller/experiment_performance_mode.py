"""Performance mode: the stage controller does the scan on its own.

It moves, switches the light, triggers the camera and goes on, each at its time and without asking
the computer (start_stage_scanning); ImSwitch only files the pictures. That is faster than the
normal mode, which waits for every single step. The price: one exposure for the whole run and one
height for an area, every area is scanned as its full rectangle, and there is no autofocus, focus
map or flat-field correction.

The camera is triggered by a cable from the controller or, without one, by the computer whenever
the controller asks it for a picture (message "cam"). It goes on when the computer has done so: a
busy computer is a few 100 ms late now and then, and the stage must not move during the exposure.

A slow disk costs time, not pictures: an area is scanned in parts whose pictures fit into the
memory, and the next part begins when those of the last one are written.

Strobed, the stage does not even stop (strobed_sweep.py): it travels through each line of fields, and a
flash of some µs takes each picture. One light, which the controller must be able to flash; its
brightness is the length of the flash. Only the fields that were asked for are kept, and with a focus
map every sweep has the height of its fields.
"""
import os
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import numpy as np
from fastapi import HTTPException

from imswitch.imcommon.model import dirtools
from imswitch.imcontrol.model.io import OMEWriter
from imswitch.imcontrol.model.io.burst import BurstRecorder, queue_budget
from imswitch.imcontrol.model.io.ome_writers.ome_writer import _cluster
from imswitch.imcontrol.model.managers.positioners.PositionerManager import StageLimitError

from .experiment_mode_base import ExperimentModeBase
from .scan_plan import stage_scan_frame_count, stage_scan_frame_table
from .strobed_sweep import StrobedSweep, split_line

REACTION_MS = 5.0           # from the trigger to the exposure, at most
PICTURE_TIMEOUT_S = 10.0    # a trigger that brings no picture for so long ends the scan
LAST_PICTURE_S = 2.0        # how long after the end of a scan its last picture may come
MAX_SPEED_Z = 5000          # steps/s, as move_stage_z; the controller has one speed for all axes
SWEEPS = 4                  # so often a line is scanned until every field has its picture

NO_SIGNAL = ("The camera sent no pictures: it gets no trigger signal. Check the trigger cable, "
             "or let the computer trigger the camera.")
NO_PICTURES = "The camera sends no pictures. Check its cable, then restart ImSwitch."
STOPPED = "The stage was stopped."


@dataclass
class Grid:
    """A rectangle of fields, one image for every time point."""
    scan: Dict[str, Any]            # what start_stage_scanning takes: µm, ms
    path: Callable[[int], str]      # time point -> its image, without the ending
    lights: List[str]               # their names, in the order in which the controller fires them
    about: Dict[str, Any] = field(default_factory=dict)     # region, well: for the OMEWriter
    wanted: Optional[List[int]] = None      # strobed: the numbers of the fields that are kept
    first_plane: float = 0.0        # µm from the focus

    @property
    def pictures(self) -> int:
        if self.wanted is not None:
            return len(self.wanted) * self.scan["nz"]
        return stage_scan_frame_count(self.scan["nx"], self.scan["ny"], self.scan["nz"],
                                      self.scan["illumination"], self.scan["led"])

    @property
    def fields(self) -> List[Tuple[float, float]]:
        """Their centres (µm), row by row: what their numbers in the files count."""
        xs, ys = ([round(self.scan[f"{axis}start"] + i * self.scan[f"{axis}step"], 2) for i in range(self.scan[f"n{axis}"])]
                  for axis in "xy")
        return [(x, y) for y in ys for x in xs]


class ExperimentPerformanceMode(ExperimentModeBase):
    """One scan at a time, on a thread of its own: the areas and time points of an experiment
    (execute_experiment), or a single grid for the scan endpoint and the jobs (scan_grid)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._starting = threading.Lock()
        self._idle = threading.Event()
        self._idle.set()
        self._stop = threading.Event()
        self._go = threading.Event()        # cleared while the scan is paused
        self._by_software = False
        self._is_strobed = False
        self._triggers = self._pictures = self._expected = 0
        self._unanswered = None     # since when a trigger waits for its picture
        self._unclear = False       # pictures are missing, and it is not known which
        self._strobed = StrobedSweep(self.controller, self._logger)

    # ------------------------------------------------------------------ what it can do
    def why_not(self, plan, areas: List[List[Dict]], z_positions: List[float], strobed: bool = False) -> Optional[str]:
        """What of an experiment the stage controller cannot do on its own; None: it can."""
        why_not = self._strobed.why_not([] if plan.passthrough else [
            name for name, level in zip(plan.sources, plan.intensities) if level > 0]) if strobed else self.cannot_scan()
        if why_not:
            return why_not
        if not plan.passthrough:
            try:
                self.prepare_illumination_parameters(plan.intensities, plan.sources)
            except ValueError as e:
                return str(e)
        if len(self._exposure_gain(plan.intensities, plan.exposures, plan.gains)) > 1:
            return "its lights have different exposures or gains"
        steps = np.diff(z_positions)
        if len(steps) and np.ptp(steps) > 0.01:
            return "its slices are not evenly spaced"
        if any(self.grid_of(tiles) is None for tiles in areas):
            return "the fields of an area do not lie on a grid"
        if any(len({tile.get("z") for tile in tiles}) > 1 for tiles in areas):
            return "the fields of an area are at different heights"
        return None

    def cannot_scan(self) -> Optional[str]:
        """Why this microscope has no performance mode; None: it has."""
        stage, camera = self.controller.mStage, self.controller.mDetector
        if not getattr(stage, "scanTriggersFrames", hasattr(stage, "start_stage_scanning")):
            return "the stage triggers no camera"
        if "trigger_source" not in camera.parameters:
            return "the camera cannot be triggered"
        return None

    @staticmethod
    def _exposure_gain(levels, exposures, gains) -> set:
        """{(ms, gain)} of the lights that are on"""
        return {(ms, gain) for level, ms, gain in zip(levels, exposures, gains) if level > 0}

    @staticmethod
    def grid_of(tiles: List[Dict]) -> Optional[Dict[str, Any]]:
        """The rectangle around the fields of an area, as start_stage_scanning takes it; None
        when they do not lie on a grid (within 1 µm)."""
        grid = {}
        for axis in "xy":
            places = np.array(_cluster(sorted(float(tile[axis]) for tile in tiles)))
            n, step = 1, 0.0
            if len(places) > 1:
                n = int(round((places[-1] - places[0]) / np.diff(places).min())) + 1
                step = (places[-1] - places[0]) / (n - 1)
                index = np.rint((places - places[0]) / step)
                if np.abs(places[0] + index * step - places).max() > 1:
                    return None
            grid.update({f"{axis}start": float(places[0]), f"{axis}step": float(step), f"n{axis}": n})
        return grid

    @staticmethod
    def _numbers(grid: Dict[str, Any], tiles: List[Dict]) -> List[int]:
        """The numbers of these fields in their grid, row by row."""
        ix, iy = ([int(round((tile[axis] - grid[f"{axis}start"]) / (grid[f"{axis}step"] or 1))) for tile in tiles]
                  for axis in "xy")
        return sorted({i + grid["nx"] * j for i, j in zip(ix, iy)})

    # ------------------------------------------------------------------ start, state, stop
    def execute_experiment(self, ctx) -> Dict[str, Any]:
        """Start an experiment; returns at once."""
        p, z = ctx.experiment.parameterValue, ctx.z_positions
        levels, lights = [], ctx.illumination_sources[:1]
        if not ctx.illumination_passthrough:        # else the light is the operator's
            levels = self.prepare_illumination_parameters(ctx.illumination_intensities, ctx.illumination_sources)
            lights = self.light_names(levels)
        grids = []
        for i, tiles in enumerate(ctx.snake_tiles):
            region, focus = tiles[0]["region_id"], tiles[0].get("z")    # the area's own, or as it is now
            meta = ctx.region_meta.get(region, {})
            name = ctx.file_name + (f"_r{i:03d}" if len(ctx.snake_tiles) > 1 else "")
            grid = self.grid_of(tiles)
            first = None if focus is None and z == [0.0] else z[0] + (ctx.initial_z_position if focus is None else focus)
            grids.append(Grid(
                scan={**grid, "zstart": first, "zstep": z[1] - z[0] if len(z) > 1 else 0.0,
                      "nz": len(z), "tsettle": p.performanceTPreMs, "tExposure": p.performanceTPostMs,
                      "illumination": levels, "led": 0},
                path=lambda t, name=name: os.path.join(ctx.dir_path, f"{name}_t{t:04d}_FastStageScan"),
                lights=lights,
                about={"region_id": region, "image_name": meta.get("areaName") or None,
                       "well_metadata": self.well_metadata(meta)},
                wanted=self._numbers(grid, tiles) if p.performanceStrobe else None, first_plane=z[0]))
        self.write_plate_sidecar(ctx.snake_tiles, ctx.region_meta, ctx.dir_path)
        if p.performanceStrobe:
            self.controller._prepareRunFlatFields(ctx)
        self._start(grids, ctx.n_times, ctx.t_period, p.performanceTriggerMode == "software", ctx)
        return {"status": "running", "mode": "performance"}

    def scan_grid(self, n_times: int = 1, period: float = 0.0, by_software: bool = False, **scan) -> str:
        """Start one grid outside of an experiment; returns the path of its (first) OME-Zarr below
        the data folder at once. scan: as start_stage_scanning takes it; without xstart, ystart
        from where the stage stands."""
        here = self.controller.mStage.getPosition()
        for axis in "xy":
            if scan.get(f"{axis}start") is None:
                scan[f"{axis}start"] = here[axis.upper()]
        scan = {"zstart": None, "zstep": 0.0, "nz": 1, **scan,
                "illumination": list(scan.get("illumination") or []), "led": scan.get("led") or 0}
        lights = self.light_names(scan["illumination"]) + (["led"] if scan["led"] else [])
        base = os.path.join(self.controller.save_dir, datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3])
        return self._start([Grid(scan, lambda t: base + (f"_t{t:04d}" if n_times > 1 else "") + "_FastStageScan",
                                 lights or ["default"])], n_times, period, by_software)

    def _start(self, grids: List[Grid], n_times, period, by_software, ctx=None) -> str:
        c = self.controller
        with self._starting:
            if self.is_scan_running():
                raise HTTPException(status_code=400, detail="A scan in performance mode is running already.")
            streams, focus = getattr(c.mDetector, "_running", False), c.mStage.getPosition().get("Z", 0)
            url = self._show(grids[0].path(0))
            self._stop.clear()
            self._go.set()
            self._idle.clear()
        c._runError = None
        self._by_software, self._triggers, self._pictures, self._unclear = by_software, 0, 0, False
        self._expected = n_times * sum(grid.pictures for grid in grids)
        self._is_strobed = any(grid.wanted is not None for grid in grids)
        threading.Thread(target=self._work, args=(grids, n_times, period, ctx, streams, focus),
                         name="PerformanceScan", daemon=True).start()
        return url

    def is_scan_running(self) -> bool:
        return not self._idle.is_set()

    def wait(self, timeout: Optional[float] = None) -> bool:
        """Until the scan is over and the camera is back; False when it still runs after timeout (s).
        controller._runError tells why it ended early."""
        return self._idle.wait(timeout)

    def get_scan_status(self) -> Dict[str, Any]:
        running = self.is_scan_running()
        return {
            "status": "idle" if not running else "stopping" if self._stop.is_set()
                      else "running" if self._go.is_set() else "paused",
            "running": running,
            "mode": "performance",
            "triggers": self._triggers,             # pictures that the controller has asked for
            "frames_received": self._pictures,      # pictures in the files
            "expected_frames": self._expected,
            "software_trigger_mode": self._by_software,
        }

    def pause_scan(self, paused: bool = True) -> Dict[str, Any]:
        """The stage waits before its next field, with the lights off; False: it goes on."""
        stage = self.controller.mStage
        if not self.is_scan_running() or self._stop.is_set():
            return {"status": "error", "message": "No performance mode scan is running"}
        if not self._is_strobed and not hasattr(stage, "pause_stage_scanning"):
            return {"status": "error", "message": "This stage cannot pause a scan, only stop it"}
        if self._is_strobed:                        # it ends the sweep first
            (self._go.clear if paused else self._go.set)()
            return {"status": "paused" if paused else "resumed"}
        went = self._go.is_set()
        if paused:
            self._go.clear()                        # no further area or time point
        try:
            stage.pause_stage_scanning(paused)
        except Exception:                           # it goes on, or waits, as before
            if went:
                self._go.set()
            raise
        if not paused:
            self._go.set()
        return {"status": "paused" if paused else "resumed"}

    def stop_scan(self) -> Dict[str, Any]:
        """Stop the stage at once, and the scan when the pictures taken so far are written."""
        if not self.is_scan_running():
            return {"status": "not_running", "message": "No performance mode scan is running"}
        self._stop.set()                            # no further area or time point
        self._go.set()
        self._try(self.controller.mStage.stopAll)
        if self._idle.wait(5.0):
            return {"status": "stopped", "message": "Performance mode scan stopped"}
        return {"status": "stopping", "message": "Performance mode scan is stopping"}

    def force_stop_scan(self) -> Dict[str, Any]:
        """As stop_scan, and a scan that somebody else has started on the stage ends too."""
        if not self.is_scan_running() and hasattr(self.controller.mStage, "stop_stage_scanning"):
            self._try(self.controller.mStage.stop_stage_scanning)
        return self.stop_scan()

    # ------------------------------------------------------------------ the scan's thread
    def _work(self, grids: List[Grid], n_times: int, period: float, ctx, streamed: bool, focus: float) -> None:
        c, camera, writers, stopped = self.controller, self.controller.mDetector, [], False
        try:
            c._finalizer.reset_stats()
            c._lockCameraForScan()                  # the same colour and brightness in all pictures
            if ctx is not None:
                for ms, gain in self._exposure_gain(ctx.illumination_intensities, ctx.exposures, ctx.gains):
                    c.set_exposure_time_gain(None if self._is_strobed else ms, gain, None, None)
            if self._is_strobed:                    # the exposure is the flash
                image_ms, flash = 0, self._strobed.begin(grids[0].lights[0], self._stop.is_set)
                self._logger.info(f"Strobed scan: {flash}")
            else:
                camera.stopAcquisition()
                camera.setTriggerSource("Internal trigger" if self._by_software else "External trigger")
                image_ms = self._image_ms()
            step = getattr(c.mStage, "scanStep", lambda axis, um: um)
            for grid in grids:          # what the camera needs, and the steps that the motors can do
                grid.scan.update(tExposure=max(grid.scan["tExposure"], image_ms),
                                 xstep=step("X", grid.scan["xstep"]), ystep=step("Y", grid.scan["ystep"]))
            self._logger.info(f"Performance mode: {len(grids)} area(s), {n_times} time point(s), "
                              f"{self._expected} pictures of {grids[0].scan['tExposure']:.0f} ms")
            if ctx is not None:
                self._save_protocol(ctx, grids)
            begin = time.monotonic()
            for t in range(n_times):
                early = begin + t * period - time.monotonic()
                if early < -1 and period:
                    self._logger.warning(f"Time point {t} begins {-early:.0f} s late: a scan takes longer than the period")
                self._stop.wait(max(0.0, early))
                for grid in grids:
                    self._go.wait()
                    if not self._stop.is_set():
                        self._area(grid, t, focus, writers, getattr(ctx, "flat_fields", None))
            missing = self._expected - self._pictures
            if missing and not self._stop.is_set() and not self._is_strobed:    # _fly() says so itself
                raise RuntimeError(f"{missing} of {self._expected} pictures are missing." + (
                    " It is not known which: others may be at the wrong place." if self._unclear else ""))
        except Exception as e:
            stopped = getattr(e, "reason", None) == "stopped"
            if not self._stop.is_set():
                self._logger.error(f"Performance mode: {e}", exc_info=not isinstance(e, (RuntimeError, StageLimitError)))
                c._runError = str(e) or STOPPED
        finally:
            if self._is_strobed:
                self._try(self._strobed.end)
            if (self._is_strobed or any(grid.scan["zstart"] is not None for grid in grids)) and not (stopped or self._stop.is_set()):
                self._try(c.move_stage_z, focus, relative=False)
            self._try(self._give_camera_back, streamed)
            if ctx is not None:
                self._try(self._end_experiment, stopped or self._stop.is_set())
            self._idle.set()
        # The next run may start; the rest is done in the background, as after a normal run
        c._finalizer.wait_idle()
        for writer in writers:
            self._try(writer.finalize)
        if ctx is not None:
            self._try(c._announceFinished, ctx, writers)

    def _try(self, step: Callable, *args, **kwargs) -> None:
        """A step that must not keep the ones after it from being done."""
        try:
            step(*args, **kwargs)
        except Exception as e:
            self._logger.error(f"Performance mode: {e}", exc_info=True)

    def _give_camera_back(self, streamed: bool) -> None:
        c, camera = self.controller, self.controller.mDetector
        camera.stopAcquisition()
        if getattr(c, "_useTriggeredGrab", False):      # a job goes on taking its pictures one by one
            c._beginTriggeredAcquisition()
        else:
            camera.setTriggerSource("Continuous")
        c._restoreCameraAfterScan()
        if streamed:
            camera.startAcquisition()

    def _end_experiment(self, stopped: bool) -> None:
        c = self.controller
        if c._return_to_origin and not stopped:
            c.return_to_initial_position(include_z_position=True)
        c.set_led_status("error" if c._runError else "idle")
        c._stopCameraAfterRun()

    def _image_ms(self) -> float:
        """How long the stage and the light have to stay for a picture: exposure and readout."""
        rate = getattr(self.controller.mDetector, "getResultingFrameRate", lambda: None)()
        camera_ms = 1000 / rate if rate else self.controller._getExposureTimeSec() * 1000
        return camera_ms + REACTION_MS

    def _show(self, path: str) -> str:
        """Tell the web app's viewer which image grows now."""
        url = path.split(dirtools.UserFileDirs.getValidatedDataPath())[-1] + ".ome.zarr"
        self.controller.setOmeZarrUrl(url)
        return url

    def _save_protocol(self, ctx, grids: List[Grid]) -> None:
        self.save_experiment_protocol({
            "experiment_name": ctx.exp_name,
            "filename": ctx.file_name,
            "trigger": "strobed" if self._is_strobed else "software" if self._by_software else "hardware",
            "total_timepoints": ctx.n_times,
            "period_s": ctx.t_period,
            "tile_count": len(ctx.snake_tiles),
            "snake_tiles": [[{**tiles[0], "iterator": i, "iX": i % grid.scan["nx"], "iY": i // grid.scan["nx"], "x": x, "y": y}
                             for i, (x, y) in enumerate(grid.fields) if grid.wanted is None or i in grid.wanted] for tiles, grid in zip(ctx.snake_tiles, grids)],
            "z_positions": ctx.z_positions,
            "illumination_sources": ctx.illumination_sources,
            "illumination_intensities": ctx.illumination_intensities,
            "exposures": ctx.exposures,
            "gains": ctx.gains,
            "scans": [grid.scan for grid in grids],
            "total_frames": self._expected,
            "camera": self.controller._cameraSnapshot(),
        }, os.path.join(ctx.dir_path, ctx.file_name), mode="performance")

    # ------------------------------------------------------------------ one area
    def _area(self, grid: Grid, t: int, focus: float, writers: List[OMEWriter], flat_fields=None) -> None:
        """One grid into one image."""
        c, scan, fields = self.controller, dict(grid.scan), grid.fields
        height = focus if scan["zstart"] is None else scan["zstart"]
        if scan["nz"] == 1 and scan["zstart"] is not None and grid.wanted is None:      # now: in the scan X and Y would go as slowly as Z
            c.move_stage_z(height, relative=False)
            scan["zstart"] = None
        nx, ny = scan["nx"], scan["ny"]
        url = self._show(grid.path(t))
        config = self.create_writer_config(
            write_tiff=c._ome_write_tiff,
            write_zarr=c._ome_write_zarr or not grid.about,     # scan_grid has promised an OME-Zarr
            write_stitched_tiff=c._ome_write_stitched_tiff,
            write_individual_tiffs=c._ome_write_individual_tiffs, pyramid=c._ome_pyramid,
            n_z_planes=scan["nz"], z_step=scan["zstep"], n_channels=len(grid.lights), channel_names=list(grid.lights))
        writer = OMEWriter(
            file_paths=self.create_ome_file_paths(grid.path(t)), tile_shape=self.tile_shape(),
            grid_shape=(nx, ny), grid_geometry=(*fields[0], scan["xstep"], scan["ystep"]),
            config=config, logger=self._logger, isRGB=c.isRGB, tile_positions=fields,
            **({"flat_fields": flat_fields} if flat_fields else {}), **grid.about)
        writers.append(writer)

        def save(picture, row):
            chunk = writer.write_frame(picture, row)
            self._pictures += 1
            if chunk and "rel_chunk" in chunk:
                c.sigUpdateOMEZarrStore.emit({"event": "zarr_chunk", "path": chunk["rel_chunk"], "zarr": url})
            c._announceTileAcquired(picture, {
                "posX": row["x"], "posY": row["y"], "pixel_size": config.pixel_size, "time_index": t,
                "channel_index": row["channel_index"], "z_index": row["z_index"]})

        if grid.wanted is not None:
            self._fly(grid, height - grid.first_plane, save)
            if not self._stop.is_set():
                c._finalizer.schedule(writer, should_stop=self._stop.is_set)
            return
        for column, columns, line, lines in self._parts(nx, ny, scan["nz"] * len(grid.lights)):
            if self._stop.is_set():
                return
            xstart, ystart = fields[line * nx + column]
            part = {**scan, "xstart": xstart, "nx": columns, "ystart": ystart, "ny": lines}
            rows = stage_scan_frame_table(
                columns, lines, scan["nz"], 0, 0, height, 1, 1, scan["zstep"], scan["illumination"], scan["led"])
            for row in rows:
                i = (line + row["iy"]) * nx + column + row["ix"]
                row.update(x=fields[i][0], y=fields[i][1], iterator=i,
                           illuminationChannel=grid.lights[row["channel_index"]])
            self._part(part, rows, save)
        c._finalizer.schedule(writer, should_stop=self._stop.is_set)

    def _parts(self, nx: int, ny: int, n: int) -> Iterator[Tuple[int, int, int, int]]:
        """(first column, columns, first line, lines) of the parts of a grid with n pictures at a
        field: as large as the pictures fit into the memory that is free when its turn comes."""
        width, height = self.tile_shape()
        picture = width * height * (3 if self.controller.isRGB else 2)
        line = 0
        while line < ny:
            fields = max(1, queue_budget() // (picture * n))
            lines, columns = min(fields // nx, ny - line), nx
            if lines == 0:
                lines, columns = 1, fields
            elif 1 < lines < ny - line:
                lines -= lines % 2          # ends on the left, where the next part begins
            for column in range(0, nx, columns):
                yield column, min(columns, nx - column), line, lines
            line += lines

    # ------------------------------------------------------------------ one area, strobed
    def _fly(self, grid: Grid, focus: float, save: Callable) -> None:
        """Every line of a grid without a stop, back and forth. focus: where no focus map tells it."""
        c, scan, nx = self.controller, grid.scan, grid.scan["nx"]
        width, height = self.tile_shape()
        picture = width * height * (3 if c.isRGB else 2)
        region, failed, here = grid.about.get("region_id"), [], -float("inf")
        for line in sorted({number // nx for number in grid.wanted}):
            columns = [number % nx for number in grid.wanted if number // nx == line]
            heights = {i: self._focus_at(*grid.fields[line * nx + i], region, focus) for i in columns}
            x = {i: grid.fields[line * nx + i][0] for i in columns}
            parts = split_line(columns, [heights[i] for i in columns])
            if abs(here - x[columns[-1]]) < abs(here - x[columns[0]]):
                parts.reverse()
            for part in parts:
                z = (max(heights[i] for i in part) + min(heights[i] for i in part)) / 2
                for plane in range(scan["nz"]):
                    self._go.wait()
                    c._finalizer.wait_for_memory(len(part) * picture, should_stop=self._stop.is_set)
                    if self._stop.is_set():
                        return
                    c.move_stage_z(z + grid.first_plane + plane * scan["zstep"], relative=False)
                    here = self._sweep(grid, line, part, plane, z + grid.first_plane + plane * scan["zstep"], here, save, failed)
                    if failed:
                        raise RuntimeError(f"The pictures could not be saved: {failed[0]}")

    def _focus_at(self, x: float, y: float, region, focus: float) -> float:
        """The height (µm) of the focus map there, as in the normal mode, else ``focus``."""
        c, z = self.controller, None
        if getattr(c, "_focus_map_active", False):
            z = c.apply_focus_map_z(x=x, y=y, group_id=region)
            if z is None and not getattr(c, "_focus_map_fit_by_region", True):
                z = c.apply_focus_map_z(x=x, y=y, group_id="global")
        return focus if z is None else z

    def _sweep(self, grid: Grid, line: int, part: List[int], plane: int, z: float, here: float,
               save: Callable, failed: list) -> float:
        """Some fields of a line at one height, each with its picture; returns where the stage is (X)."""
        c, scan, nx = self.controller, grid.scan, grid.scan["nx"]
        places = {i: grid.fields[line * nx + i] for i in part}
        width = self.tile_shape()[0] * float(c.detectorPixelSize[-1])
        y, step = places[part[0]][1], scan["xstep"] or width
        beside = min(max(width - step, step / 10), step / 2)    # further from its field a picture would leave a gap

        def start(x):
            c.move_stage_xy(posX=x, posY=y)
            self._stop.wait(scan["tsettle"] / 1000)

        for _ in range(SWEEPS):
            ends = places[min(places)][0], places[max(places)][0]
            first, last = ends if abs(here - ends[0]) <= abs(here - ends[1]) else ends[::-1]
            taken = self._strobed.sweep(first, last, step, start)
            for i in list(places) if taken else ():
                x, picture = min(taken, key=lambda one: abs(one[0] - places[i][0]))
                if abs(x - places[i][0]) > beside:
                    continue
                del places[i]
                self._triggers += 1
                c._frame_saver.submit(save, picture, {
                    "x": x, "y": y, "z": z, "ix": i, "iy": line, "z_index": plane, "channel_index": 0,
                    "illuminationChannel": grid.lights[0], "illuminationValue": max(scan["illumination"]), "time_index": 0,
                    "iterator": line * nx + i, "runningNumber": self._triggers}, on_error=failed.append)
            here = last
            if not places or self._stop.is_set():
                return here
        raise RuntimeError(f"{len(places)} fields of a line have no picture after {SWEEPS} sweeps: the camera "
                           "misses triggers. Calibrate the strobe.")

    # ------------------------------------------------------------------ one part
    def _part(self, scan: Dict[str, Any], rows: List[Dict], save: Callable) -> None:
        """What the controller scans in one go; every picture is saved with its row of the table."""
        c, camera, stage = self.controller, self.controller.mDetector, self.controller.mStage
        asked, failed, self._unanswered = [], [], None

        def triggered(number):                      # the controller tells of picture ``number``
            self._triggers += 1
            self._unanswered = self._unanswered or time.monotonic()
            if self._by_software:
                asked.append(number)
                camera.sendSoftwareTrigger()

        def arrived(frames, first):
            try:
                for i, frame in enumerate(frames, first):
                    if not failed:
                        place = pictures.place(i)
                        save(frame, rows[asked[place] if self._by_software else place])
            except Exception as e:
                self._logger.error(f"Performance mode: a picture could not be saved: {e}", exc_info=True)
                failed.append(e)

        speeds = [c.SPEED_X, c.SPEED_Y] + ([c.SPEED_Z, MAX_SPEED_Z] if scan["zstart"] is not None else [])
        pictures = BurstRecorder(camera, n_frames=len(rows), on_frames=arrived)
        camera.flushBuffers()
        pictures.start()
        scanning = None
        try:
            scanning = stage.start_stage_scanning(**scan, speed=min(speeds), acceleration=c.ACCELERATION,
                                                  on_frame=triggered, host_trigger=self._by_software)
            if not self._go.is_set():               # paused while it was about to start
                stage.pause_stage_scanning()
            self._follow(scanning, pictures, failed, len(rows), PICTURE_TIMEOUT_S + scan["tExposure"] / 1000)
        finally:
            if scanning is not None and scanning.end is None:
                self._try(stage.stop_stage_scanning)
            pictures.stop()                         # returns when all of them are saved
        if failed or pictures.error:
            raise RuntimeError(f"The pictures could not be saved: {failed[0] if failed else pictures.error}")
        came = len(asked) if self._by_software else len(rows)
        self._unclear |= came - pictures.received > pictures.lost_camera

    def _follow(self, scanning, pictures: BurstRecorder, failed: list, n: int, patience: float) -> None:
        """Until the scan and its pictures are over. Raises what ended it early."""
        received, last = 0, None
        while pictures.received < n or scanning.end is None:
            if self._stop.is_set() or failed or pictures.error:
                return
            if pictures.received > received:
                received, self._unanswered = pictures.received, None
            if self._unanswered is not None and time.monotonic() - self._unanswered > patience:
                break
            try:
                if scanning.wait(0.05) != "reached":
                    break
            except TimeoutError:
                continue                            # it runs
            last = last or time.monotonic()
            if time.monotonic() - last > LAST_PICTURE_S:
                break
            time.sleep(0.02)
        if pictures.received >= n:
            return
        if scanning.end == "stopped":
            raise StageLimitError(STOPPED, "stopped")
        if scanning.end not in (None, "reached"):
            raise RuntimeError(f"The stage controller ended the scan: {scanning.result.get('message') or scanning.end}.")
        if scanning.end is None or not pictures.received:
            raise RuntimeError(NO_PICTURES if self._by_software or self._pictures else NO_SIGNAL)
