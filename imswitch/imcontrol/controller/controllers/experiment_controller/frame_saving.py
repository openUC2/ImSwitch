"""Frame -> OME writer dispatch, OMERO/writer config endpoints.

Mixed into ExperimentController; the methods keep their state on ``self``.
"""
import json
import os
import re
import time
from fastapi import HTTPException
import numpy as np
from typing import Any, Dict, List, Optional


from imswitch.imcontrol.model.managers.WorkflowManager import WorkflowContext
from imswitch.imcommon.model import dirtools, APIExport

from imswitch.imcontrol.model.slide_scan import scan_pace
from imswitch.imcontrol.model.io.burst import BurstRecorder


class FrameSavingMixin:
    """Frame -> OME writer dispatch, OMERO/writer config endpoints."""

    @APIExport(requestType="GET")
    def getOMEROConfig(self):
        """Get current OMERO configuration from the experiment manager."""
        try:
            if hasattr(self._master, 'experimentManager'):
                return self._master.experimentManager.getOmeroConfig()
            else:
                return {"error": "ExperimentManager not available"}
        except Exception as e:
            self._logger.error(f"Failed to get OMERO config: {e}")
            return {"error": str(e)}

    @APIExport(requestType="POST")
    def setOMEROConfig(self, config: dict):
        """Set OMERO configuration via the experiment manager."""
        try:
            if hasattr(self._master, 'experimentManager'):
                self._master.experimentManager.setOmeroConfig(config)
                return {"success": True, "message": "OMERO configuration updated"}
            else:
                return {"error": "ExperimentManager not available"}
        except Exception as e:
            self._logger.error(f"Failed to set OMERO config: {e}")
            return {"error": str(e)}

    @APIExport(requestType="GET")
    def isOMEROEnabled(self):
        """Check if OMERO integration is enabled."""
        try:
            if hasattr(self._master, 'experimentManager'):
                return {"enabled": self._master.experimentManager.isOmeroEnabled()}
            else:
                return {"enabled": False, "error": "ExperimentManager not available"}
        except Exception as e:
            self._logger.error(f"Failed to check OMERO status: {e}")
            return {"enabled": False, "error": str(e)}

    @APIExport(requestType="GET")
    def getOMEROConnectionParams(self):
        """Get OMERO connection parameters (excluding password for security)."""
        try:
            if hasattr(self._master, 'experimentManager'):
                params = self._master.experimentManager.getOmeroConnectionParams()
                if params:
                    # Remove password for security when returning via API
                    safe_params = params.copy()
                    safe_params["password"] = "***"
                    return safe_params
                else:
                    return {"error": "OMERO not enabled"}
            else:
                return {"error": "ExperimentManager not available"}
        except Exception as e:
            self._logger.error(f"Failed to get OMERO connection params: {e}")
            return {"error": str(e)}

    @APIExport(requestType="GET")
    def getOMEWriterConfig(self):
        """Get current OME writer configuration."""
        return {
            "write_tiff": getattr(self, '_ome_write_tiff', False),
            "write_zarr": getattr(self, '_ome_write_zarr', True),
            "write_stitched_tiff": getattr(self, '_ome_write_stitched_tiff', False),
            "write_single_tiff": getattr(self, '_ome_write_single_tiff', False),
            "write_individual_tiffs": getattr(self, '_ome_write_individual_tiffs', False)
        }

    @APIExport()
    def getExperimentRuns(self, limit: int = 10) -> Dict[str, Any]:
        """The most recent runs, newest first, with the images they produced.

        Per run: ``id`` (folder name, the start time), ``name``, ``images``
        (``path`` below the data folder, as the file manager and the OME-Zarr
        viewer take it; ``kind`` zarr | tiff; ``area``: the slide or area it
        shows), ``tiles``, ``flatField`` (was the stitched image corrected),
        ``wallS`` / ``sPerFrame`` of the imaging once finished, and ``running``
        for the run in progress. ``pace``: how fast it scanned lately
        (``slide_scan.scan_pace``), to estimate the next run; None before the first.
        """
        data_root = dirtools.UserFileDirs.getValidatedDataPath()
        base = os.path.join(data_root, "ExperimentController")
        names = sorted((n for n in os.listdir(base) if n[:8].isdigit()), reverse=True) \
            if os.path.isdir(base) else []
        running_dir = getattr(self, "_last_experiment_dir", None) \
            if self.workflow_manager.get_status().get("status") in ("running", "paused") else None
        runs = []
        for name in names[:max(1, int(limit))]:
            folder = os.path.join(base, name)
            if os.path.isdir(folder):
                runs.append(self._runSummary(folder, data_root, folder == running_dir))
        return {"runs": runs, "pace": self._scanPace([os.path.join(base, n) for n in names[:10]])}

    PACE_IMAGES = 50     # a shorter run is mostly its start and its end

    @classmethod
    def _scanPace(cls, folders: List[str]) -> Optional[Dict[str, Any]]:
        """``scan_pace`` of the newest of these runs that took PACE_IMAGES images, else of the
        newest that has one."""
        newest = None
        for folder in folders:
            try:
                with open(os.path.join(folder, "step_timings.json"), encoding="utf-8") as f:
                    pace = scan_pace(json.load(f))
            except (OSError, ValueError):
                continue
            if pace and pace["images"] >= cls.PACE_IMAGES:
                return pace
            newest = newest or pace
        return newest

    @staticmethod
    def _runSummary(folder: str, data_root: str, running: bool) -> Dict[str, Any]:
        files = sorted(os.listdir(folder))
        rel = "/" + os.path.relpath(folder, data_root).replace(os.sep, "/")
        # The OME-Zarr of an area lies in the run's folder, its OME-TIFF in the area's own
        found = [f for f in files if f.endswith(".ome.zarr") and not f.startswith(".")]
        found += [f for f in files if f.endswith((".ome.tif", ".ome.tiff")) and not f.startswith(".")]
        found += [f"{f}/stitched.ome.tif" for f in files
                  if os.path.isfile(os.path.join(folder, f, "stitched.ome.tif"))]
        run = {"id": os.path.basename(folder), "dir": rel, "name": "", "images": [],
               "tiles": None, "flatField": None, "running": running}
        protocol = next((f for f in files if f.endswith("_protocol.json")), None)
        for fname, read in ((protocol, "protocol"), ("step_timings.json", "timing")):
            if not fname or not os.path.isfile(os.path.join(folder, fname)):
                continue
            try:
                with open(os.path.join(folder, fname), encoding="utf-8") as f:
                    data = json.load(f)
            except Exception:
                continue
            if read == "protocol":
                run["name"] = data.get("experiment_name", "")
                run["tiles"] = data.get("tile_count")
                run["flatField"] = bool((data.get("flat_field") or {}).get("applied"))
            else:
                summary = data.get("summary", {})
                run["wallS"], run["sPerFrame"] = summary.get("wall_s"), summary.get("s_per_frame")

        def area(path: str) -> str:
            """The area's name in "<run>_<name><i>_<t>_<name>_<i>_<area>" (one image per time point)."""
            stem = re.sub(r"\.ome\.(zarr|tiff?)$", "", path.split("/")[0])
            name = re.escape(run["name"])
            found = re.fullmatch(rf"{re.escape(run['id'])}_{name}(\d+)_(\d+)_{name}_\1_(.+)", stem)
            if not found:
                return stem
            return found[3] + (f" t{found[2]}" if int(found[2]) else "")

        run["images"] = [{"name": f, "path": f"{rel}/{f}", "area": area(f),
                          "kind": "zarr" if f.endswith(".ome.zarr") else "tiff"} for f in found]
        return run

    @APIExport()
    def getLastScanAsOMEZARR(self):
        """Path of the last scan's OME-Zarr below the data folder, or null if none yet."""
        try:
            return self.getOmeZarrUrl()
        except Exception as e:
            self._logger.error(f"Error while getting last scan as OME-Zarr: {e}")
            raise HTTPException(status_code=500, detail="Error while getting last scan as OME-Zarr.")

    def _announceTileAcquired(self, img, kwargs: Dict[str, Any]) -> None:
        """Tell the plate map a tile is taken: its centre and size in stage µm.

        Once per tile (first channel, first plane), so the map can shade what
        is scanned while the run goes on. ``run`` tells runs apart.
        """
        if kwargs.get("channel_index", 0) or kwargs.get("z_index", 0):
            return
        signal = getattr(self, "sigExperimentTileAcquired", None)
        if signal is None:
            return
        pixel = float(kwargs.get("pixel_size") or 0.0)
        x, y = float(kwargs.get("posX", 0.0)), float(kwargs.get("posY", 0.0))
        signal.emit({
            "x": x, "y": y,
            "w": pixel * img.shape[1], "h": pixel * img.shape[0],
            "t": int(kwargs.get("time_index", 0) or 0),
            "run": os.path.basename(getattr(self, "_last_experiment_dir", "") or ""),
        })
        # the real sample over the prescan on the plate map (StageMapController)
        master = getattr(self, "_master", None)
        stage_map = master.getController("StageMap") if (master is not None and pixel > 0) else None
        if stage_map is not None and hasattr(stage_map, "paintScanTile"):
            stage_map.paintScanTile(img, x, y, pixel)

    def save_frame_ome(self, context: WorkflowContext, metadata: Dict[str, Any], **kwargs):
        """
        Saves a single frame using the unified OME writer (both stitched TIFF and OME-Zarr).

        Args:
            context: WorkflowContext containing relevant data.
            metadata: A dictionary containing the image data and other metadata.
            **kwargs: Additional keyword arguments, including tile position, channel, etc.
        """
        # Get the latest image from the camera
        img = metadata.get("result")
        if img is None:
            self._logger.debug("No image found in metadata!")
            return

        # Colour (RGB) detectors deliver (H, W, 3) arrays. Preserve the colour
        # for RGB cameras (the OME writer now carries a trailing samples axis);
        # only collapse to grayscale for non-RGB detectors that nonetheless
        # hand us a 3-channel frame.
        if img.ndim == 3 and img.shape[2] == 3 and not getattr(self, 'isRGB', False):
            img = np.dot(img[..., :3], [0.299, 0.587, 0.114]).astype(img.dtype) # TODO: Is this common sense @Franzili?

        # Get tile index to identify the correct OME writer
        position_center_index = kwargs.get("position_center_index")
        if position_center_index is None:
            self._logger.error("No position_center_index provided for OME writer lookup")
            metadata["frame_saved"] = False
            return

        # Prepare metadata for OME writer
        ome_metadata = {
            "x": kwargs.get("posX", 0),
            "y": kwargs.get("posY", 0),
            "z": kwargs.get("posZ", 0),
            "runningNumber": kwargs.get("runningNumber", 0),
            "iterator": kwargs.get("iterator", kwargs.get("runningNumber", 0)),
            "illuminationChannel": kwargs.get("illuminationChannel", "unknown"),
            "illuminationValue": kwargs.get("illuminationValue", 0),
            "tile_index": kwargs.get("tile_index", 0),
            "time_index": kwargs.get("time_index", 0),
            "z_index": kwargs.get("z_index", 0),
            "channel_index": kwargs.get("channel_index", 0),
        }

        # Enrich metadata with MetadataHub data if available
        try:
            if hasattr(self._master, 'metadataHub') and self._master.metadataHub is not None:
                detector_name = self._master.detectorsManager.getAllDeviceNames()[0]

                # Get objective info from hub
                hub_global = self._master.metadataHub.get_latest(flat=True, filter_category='Objective')
                for key, value_dict in hub_global.items():
                    if 'PixelSizeUm' in key:
                        ome_metadata['objective_pixel_size_um'] = value_dict.get('value')
                    elif 'Name' in key:
                        ome_metadata['objective_name'] = value_dict.get('value')
                    elif 'Magnification' in key:
                        ome_metadata['objective_magnification'] = value_dict.get('value')
                    elif 'NA' in key:
                        ome_metadata['objective_na'] = value_dict.get('value')

                # Get detector context (includes isRGB, exposure, etc.)
                detector_ctx = self._master.metadataHub.get_detector(detector_name)
                if detector_ctx:
                    ome_metadata['detector_is_rgb'] = detector_ctx.is_rgb
                    if detector_ctx.exposure_ms:
                        ome_metadata['exposure_ms'] = detector_ctx.exposure_ms
                    if detector_ctx.pixel_size_um:
                        ome_metadata['pixel_size_um'] = detector_ctx.pixel_size_um
        except Exception as e:
            self._logger.debug(f"Could not enrich OME metadata from MetadataHub: {e}")

        # Environmental (I2C) sensor snapshot alongside the frame, when an I2C
        # sensor controller is configured. Throttled hardware read + optional
        # sidecar-CSV logging (one row per fresh read). No-op otherwise.
        try:
            i2c_reading = (self._read_i2c_snapshot(min_interval_s=10.0)
                           if getattr(self, "_i2c_csv_path", None) else None)
            if i2c_reading and i2c_reading.get("ok"):
                for _k in ("temperature_c", "humidity_pct", "lux", "ch0_full", "ch1_ir"):
                    _v = i2c_reading.get(_k)
                    if _v is not None:
                        ome_metadata[f"i2c_{_k}"] = _v
                _seq = getattr(self, "_i2c_read_seq", 0)
                if _seq != getattr(self, "_i2c_logged_seq", -1):
                    self._i2c_logged_seq = _seq
                    self._log_i2c_row(i2c_reading, ome_metadata.get("time_index", 0))
        except Exception:
            pass

        # Resolve the writer for this tile *before* we hand work to
        # the background saver — pulling from ``context`` on the
        # worker thread would be a lifetime hazard.
        file_writers = context.get_object("file_writers")
        if file_writers is None or position_center_index >= len(file_writers):
            self._logger.error(
                f"No OME writer found for tile index {position_center_index}"
            )
            metadata["frame_saved"] = False
            metadata.pop("result", None)
            return
        ome_writer = file_writers[position_center_index]

        # Free RAM first: while the copy would leave less than the reserve
        # and the writer still has frames or a stitched image in hand, the
        # scan waits here (slower, nothing lost; see BackgroundFinalizer).
        self._finalizer.wait_for_memory(int(getattr(img, "nbytes", 0)),
                                        should_stop=lambda: context.should_stop)

        # Copy the frame so the camera SDK ring buffer can be reused
        # while the background thread writes. Skipping this is the
        # textbook way to end up with torn frames in the output stack.
        # ~5–10 ms for 9 MP on a Pi 5 — much cheaper than the inline
        # write it replaces.
        try:
            img_copy = img.copy()
        except Exception as copy_err:
            self._logger.error(f"Frame copy failed: {copy_err}")
            metadata["frame_saved"] = False
            metadata.pop("result", None)
            return

        # The on_success callback runs on the saver thread. Keep it
        # cheap — signal emission is already thread-safe (see
        # noqt.SignalInstance.emit which run_coroutine_threadsafe's
        # the broadcast onto the shared event loop).
        def _on_success(chunk_info):
            if ome_writer.store:
                data_path = dirtools.UserFileDirs.getValidatedDataPath()
                self.setOmeZarrUrl(
                    ome_writer.store.split(data_path)[-1]
                )
            if chunk_info and "rel_chunk" in chunk_info:
                self.sigUpdateOMEZarrStore.emit({
                    "event": "zarr_chunk",
                    "path": chunk_info["rel_chunk"],
                    "zarr": str(self.getOmeZarrUrl()),
                })

        def _on_error(err):
            self._logger.error(f"Error saving OME frame: {err}")

        # Queue the write. ``submit`` BLOCKS when the queue is full,
        # which is intentional: it lets a slow disk back-pressure the
        # acquisition loop rather than silently dropping frames.
        # maxsize=32 (see __init__) caps peak RAM at ~32 × frame_size.
        self._frame_saver.submit(
            ome_writer.write_frame,
            img_copy,
            ome_metadata,
            on_success=_on_success,
            on_error=_on_error,
        )
        self._announceTileAcquired(img_copy, kwargs)

        # The frame is in the saver's queue or already on disk by the
        # time this method returns; either way it's "saved" from the
        # workflow's perspective. (If the actual disk write later
        # fails, ``_on_error`` logs it.)
        metadata["frame_saved"] = True

        # Release the workflow's reference to the frame. We already
        # made our own copy above; without this pop the array stays
        # alive in WorkflowContext.data for every step, causing
        # unbounded RAM growth during long wellplate experiments.
        metadata.pop("result", None)

        '''
        if tiff_writer is None:
            self._logger.debug("No TIFF writer found in context!")
            return
        img = metadata["result"]
        # append the image to the tiff file
        try:
            tiff_writer.write(img)
            metadata["frame_saved"] = True
        except Exception as e:
            self._logger.error(f"Error saving TIFF: {e}")
            metadata["frame_saved"] = False
        '''

    def close_ome_zarr_store(self, omezarr_store):
        # If you need to do anything special (like flush) for the store, do it here.
        # Otherwise, Zarr’s FS-store or disk-store typically closes on its own.
        # This function can be effectively a no-op if you do not require extra steps.
        try:
            if omezarr_store:
                omezarr_store.close()
            else:
                self._logger.debug("OME-Zarr store not found in context.")
            return
        except Exception as e:
            self._logger.error(f"Error closing OME-Zarr store: {e}")
            raise e

    def save_frame_ome_zarr(self, context: Dict[str, Any], metadata: Dict[str, Any], **kwargs):
        """
        Saves a single frame (tile) to an OME-Zarr store, handling coordinate transformation mismatch.

        Args:
            context: A dictionary containing the OME-Zarr store and other relevant data.
            metadata: A dictionary containing the image data and other metadata.
            **kwargs: Additional keyword arguments, including tile position, channel, etc.
        """
        omeZarrStore = context.get_object("omezarr_store")
        if omeZarrStore is None:
            raise ValueError("OME-Zarr store not found in context.")

        img = metadata.get("result")
        if img is None:
            return

        posX = kwargs.get("posX", 0)
        posY = kwargs.get("posY", 0)
        posZ = kwargs.get("posZ", 0)
        channel_str = kwargs.get("channel", "Mono")

        # 3) Write the frame with stage coords:
        if 0:
            omeZarrStore.write(img, x=posX, y=posY, z=posZ)
        else:
            # TODO: This is not working as the posY and posX are in microns, but the OME-Zarr store expects pixel coordinates.
            # Convert to pixel coordinates
            omeZarrStore.write_tile(img, t=0, c=0, z=0, y_start=posY, x_start=posX)

        time.sleep(0.01)


    def setOmeZarrUrl(self, url):
        """Set the OME-Zarr URL for the experiment."""
        self._omeZarrUrl = url
        self._logger.info(f"OME-Zarr URL set to: {self._omeZarrUrl}")

    def getOmeZarrUrl(self):
        """Get the OME-Zarr URL for the experiment (None before the first scan)."""
        return getattr(self, "_omeZarrUrl", None)

    def record_burst(self, context: WorkflowContext, metadata: Dict[str, Any], path: str,
                     n_frames: Optional[int], duration_s: Optional[float], channel: str,
                     intensity: float, step_id: int):
        """Every frame of the free-running camera into ``path`` until the limits or a stop.

        Blocks the workflow; ``getExperimentStatus().burst`` follows it. Raises when the
        recording failed, which ends the run.
        """
        detector = self.mDetector
        if "software" in str(getattr(detector, "getCurrentTriggerType", lambda: "")()).lower():
            detector.setTriggerSource("continuous")     # a burst is free-running
        position = self.mStage.getPosition()
        burst = self._burst = BurstRecorder(
            detector, path, n_frames=n_frames, duration_s=duration_s, channel=channel,
            pixel_size_um=float(self.detectorPixelSize[-1]),
            exposure_ms=self._getExposureTimeSec() * 1000,
            annotations={"stage_um": {axis: float(position.get(axis, 0)) for axis in "XYZ"},
                         "illumination": {"channel": channel, "intensity": intensity},
                         "camera": self._cameraSnapshot()}).start()
        last_report = 0.0
        while not burst.wait(0.1):
            if context.should_stop:
                break
            if time.time() - last_report > 1:
                last_report = time.time()
                s = burst.status()
                lost = s["lostCamera"] + s["lostDisk"]
                context.emit_event("progress", {
                    "status": "started", "step_id": step_id,
                    "name": f"Burst: {s['received']} frames, {s['fps']:.0f} fps"
                            + (f", {lost} lost" if lost else "")})
        status = burst.stop()
        self._logger.info(f"Burst finished: {status}")
        if status["error"]:
            raise RuntimeError(f"Burst: {status['error']}")

    def schedule_tile_ome_writer(self, context: WorkflowContext, metadata: Dict[str, Any], tile_index: int):
        """Hand a scan area's writer to the background writer (BackgroundFinalizer).

        Returns at once unless ``max_pending`` areas are still being written;
        then the scan waits here. The export starts after the area's frames
        still queued in the frame saver are written.
        """
        file_writers = context.get_object("file_writers")
        if file_writers is None or tile_index >= len(file_writers):
            self._logger.warning(f"No OME writer found for tile index when finalizing writer: {tile_index}")
            return
        if not self._finalizer.schedule(file_writers[tile_index],
                                        should_stop=lambda: context.should_stop):
            self._logger.info(f"Stopped before area {tile_index} was handed to the writer: "
                              "it is finalized when the run ends")
