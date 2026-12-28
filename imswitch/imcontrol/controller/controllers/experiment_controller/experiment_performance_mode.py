"""
Performance mode implementation for ExperimentController.

This module handles experiment execution where parameters are sent to hardware
directly for time-critical operations with hardware triggering.
"""

import os
import time
import threading
from datetime import datetime
from typing import List, Dict, Any, Optional
from fastapi import HTTPException

from .experiment_mode_base import ExperimentModeBase
from .scan_plan import stage_scan_frame_table, stage_scan_frame_count, stage_scan_channel_sequence
from imswitch.imcontrol.model.io import OMEFileStorePaths
from imswitch.imcommon.model import dirtools


# Default timeout multiplier for scan operations
SCAN_TIMEOUT_MULTIPLIER = 1.25
# Default margin for exposure time calculations
EXPOSURE_TIME_MARGIN = 1.25
# No picture for this long ends the scan (a stalled SD card holds the writer for a few seconds)
FRAME_TIMEOUT_SECONDS = 20.0
# How long the writer may take for the pictures still in the camera when a scan is over
WRITER_DRAIN_SECONDS = 120.0
NO_TRIGGER_SIGNAL = ("The camera sent no pictures: it gets no trigger signal. "
                     "Check the trigger cable, or turn performance mode off.")
NO_TRIGGER_MESSAGES = ("No pictures were taken: the stage controller sends no trigger messages. "
                       "Update its firmware, or turn performance mode off.")


class ExperimentPerformanceMode(ExperimentModeBase):
    """
    Performance mode experiment execution.

    In performance mode, the microcontroller handles stage movement, triggering,
    and illumination directly for optimal timing performance. ImSwitch mainly
    listens to the camera and stores images.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._scan_thread = None
        self._scan_running = False
        self._last_frame_time = None
        self._frame_count = 0
        self._frames_saved = 0
        self._expected_frames = 0
        self._use_software_trigger = False  # Option to use software trigger via callback
        self._camera_trigger_callback_registered = False
        self._stagescan_callback_registered = False
        self._stagescan_complete_event = threading.Event()
        self._stop_requested = threading.Event()

    def execute_experiment(self,
                         snake_tiles: List[List[Dict]] = None,
                         illumination_intensities: List[float] = None,
                         experiment_params: Dict[str, Any] = None,
                         ctx=None,
                         **kwargs) -> Dict[str, Any]:
        """
        Execute experiment in performance mode.

        Preferred call form (used by ``ExperimentController.startWellplateExperiment``)::

            self.execute_experiment(ctx=execution_context)

        The historical kwargs-based form is still supported.

        Args:
            ctx: Optional :class:`ExecutionContext` to derive
                ``snake_tiles``, ``illumination_intensities`` and
                ``experiment_params`` from.
            snake_tiles: List of tiles containing scan points (legacy).
            illumination_intensities: List of illumination values (legacy).
            experiment_params: Dictionary containing experiment parameters (legacy).
            **kwargs: Additional parameters

        Returns:
            Dictionary with execution results
        """
        if ctx is not None:
            snake_tiles = ctx.snake_tiles if snake_tiles is None else snake_tiles
            illumination_intensities = (
                ctx.illumination_intensities
                if illumination_intensities is None
                else illumination_intensities
            )
            if experiment_params is None:
                experiment_params = ctx.performance_experiment_params()

        self._logger.debug("Performance mode is enabled. Executing on hardware directly.")
        
        # Extract trigger mode from experiment parameters
        m_experiment = experiment_params.get('mExperiment')
        if m_experiment and hasattr(m_experiment, 'parameterValue'):
            trigger_mode = getattr(m_experiment.parameterValue, 'performanceTriggerMode', 'hardware')
            self._use_software_trigger = (trigger_mode == 'software')
            self._logger.info(f"Performance mode trigger: {trigger_mode} (software_trigger={self._use_software_trigger})")

        # Start the scan in a background thread to make it non-blocking
        if self._scan_running:
            raise HTTPException(status_code=400, detail="Performance mode scan is already running.")

        # Start background thread to execute the scan
        self._scan_thread = threading.Thread(
            target=self._execute_scan_background,
            args=(snake_tiles, illumination_intensities, experiment_params),
            daemon=True
        )
        self._stop_requested.clear()
        self._scan_running = True
        self._scan_thread.start()

        return {"status": "running", "mode": "performance"}

    def _execute_scan_background(self,
                               snake_tiles: List[List[Dict]],
                               illumination_intensities: List[float],
                               experiment_params: Dict[str, Any]) -> None:
        """
        Execute the scan in background thread.

        Args:
            snake_tiles: List of tiles containing scan points
            illumination_intensities: List of illumination values
            experiment_params: Dictionary containing experiment parameters
        """
        try:
            t_period = experiment_params.get('tPeriod', 1)
            n_times = experiment_params.get('nTimes', 1)

            self.write_plate_sidecar(snake_tiles, experiment_params.get("region_meta") or {},
                                     experiment_params["dirPath"])

            protocol_saved = False  # Ensure protocol is written only once per experiment
            for region_index, snake_tile in enumerate(snake_tiles):
                if self._stop_requested.is_set():
                    break
                # Multi-region runs need one output per region: with a shared
                # name each region reopened the same zarr store in "w" mode.
                experiment_params["region_suffix"] = (
                    f"_r{region_index:03d}" if len(snake_tiles) > 1 else "")
                # Calculate timeout based on scan parameters
                scan_timeout = self._calculate_scan_timeout(snake_tile, illumination_intensities, experiment_params)
                
                # Stop any previous fast stage scan if still running (with timeout)
                self._stop_previous_scan_with_timeout(scan_timeout)

                # Compute scan parameters
                scan_params = self._compute_scan_parameters(snake_tile, illumination_intensities, experiment_params)

                # Validate scan parameters
                if scan_params['nx'] > 100 or scan_params['ny'] > 100:
                    raise ValueError("Performance mode scans at most 100 fields per row and column; "
                                     f"this area has {scan_params['nx']} x {scan_params['ny']}.")

                # Switch off all illumination levels before starting scan
                self.controller._switch_off_all_illumination()

                # Execute fast stage scan
                zarr_url = self._execute_fast_stage_scan(scan_params, t_period, n_times, experiment_params)
                self._logger.info(f"Performance mode scan completed. Data saved to: {zarr_url}")
                
                # Save experiment protocol to JSON exactly once per experiment
                # (guard prevents re-saving on subsequent tiles/wells).
                if not protocol_saved:
                    self._save_performance_protocol(scan_params, experiment_params, zarr_url)
                    protocol_saved = True

            # Reset camera to software triggering after scan
            self._reset_camera_to_continous_trigger()

            # Set LED status to idle when scan completes successfully
            self.controller.set_led_status("idle")

        except Exception as e:
            self._logger.error(f"Error in performance mode scan: {str(e)}")
            self.controller._runError = str(e)
            # Set LED status to error
            self.controller.set_led_status("error")
            # Ensure camera is reset on error
            self._reset_camera_to_continous_trigger()
        finally:
            self.controller._stopCameraAfterRun()
            self.controller.fastStageScanIsRunning = False
            self._scan_running = False

    def _calculate_scan_timeout(self,
                               snake_tile: List[Dict],
                               illumination_intensities: List[float],
                               experiment_params: Dict[str, Any]) -> float:
        """
        Calculate timeout for scan operation based on parameters.
        
        Formula: nScans * nChannels * (tPre + tPost) * 1.25
        
        Args:
            snake_tile: Single tile containing scan points
            illumination_intensities: List of illumination values
            experiment_params: Dictionary containing experiment parameters
            
        Returns:
            Timeout in seconds
        """
        # Calculate number of positions
        n_positions = len(snake_tile) if snake_tile else 1
        
        # Calculate number of active channels
        n_channels = sum(1 for i in illumination_intensities if i > 0) or 1
        
        exposure_times = self._exposures_ms(experiment_params)
        t_exposure = max(exposure_times) if exposure_times else 50
        
        t_settle = experiment_params.get('tSettle', 90)
        
        # Calculate timeout with margin
        timeout_ms = n_positions * n_channels * (t_settle + t_exposure) * SCAN_TIMEOUT_MULTIPLIER
        timeout_seconds = timeout_ms / 1000.0
        
        # Add minimum timeout
        return max(timeout_seconds, FRAME_TIMEOUT_SECONDS)

    def _stop_previous_scan_with_timeout(self, timeout: float) -> None:
        """
        Wait for previous fast stage scan to finish, with timeout.
        If timeout is reached, force stop the scan.
        
        Args:
            timeout: Maximum time to wait in seconds
        """
        start_time = time.time()
        
        while self.controller.fastStageScanIsRunning:
            elapsed = time.time() - start_time
            
            if elapsed > timeout:
                self._logger.warning(f"Previous scan timeout after {elapsed:.1f}s. Force stopping...")
                try:
                    self.controller.mStage.stop_stage_scanning()
                    self.controller.fastStageScanIsRunning = False
                except Exception as e:
                    self._logger.error(f"Error stopping previous scan: {e}")
                break
                
            # Check if frames are being produced
            if self._last_frame_time is not None:
                time_since_last_frame = time.time() - self._last_frame_time
                if time_since_last_frame > FRAME_TIMEOUT_SECONDS:
                    self._logger.warning(
                        f"No frames received for {time_since_last_frame:.1f}s. "
                        "Hardware trigger may not be working. Stopping scan..."
                    )
                    try:
                        self.controller.mStage.stop_stage_scanning()
                        self.controller.fastStageScanIsRunning = False
                    except Exception as e:
                        self._logger.error(f"Error stopping scan due to frame timeout: {e}")
                    break
            
            self._logger.debug("Waiting for previous fast stage scan to finish...")
            time.sleep(0.1)

    def _reset_camera_to_continous_trigger(self) -> None:
        """
        Reset camera to software/continuous triggering after scan completion.
        """
        try:
            if hasattr(self.controller, 'mDetector'):
                self.controller.mDetector.stopAcquisition()
                self.controller.mDetector.setTriggerSource("Continuous")
                self.controller.mDetector.flushBuffers()
                self.controller.mDetector.startAcquisition()
                self._logger.debug("Camera reset to continuous/software trigger mode")
        except Exception as e:
            self._logger.error(f"Error resetting camera trigger: {e}")

    def _calculate_tpre_from_exposures(self, experiment_params: Dict[str, Any]) -> float:
        """
        Calculate tPre (settle time) from maximum exposure time with margin.
        
        tPre = max(exposure_times) * 1.25
        
        Args:
            experiment_params: Dictionary containing experiment parameters
            
        Returns:
            tPre value in milliseconds
        """
        exposure_times = self._exposures_ms(experiment_params)
        if exposure_times:
            return max(exposure_times) * EXPOSURE_TIME_MARGIN
        return 90  # no exposure info

    @staticmethod
    def _exposures_ms(experiment_params: Dict[str, Any]) -> List[float]:
        """Per-channel exposures (ms) as resolved by the controller; [] when unknown."""
        return [float(e) for e in (experiment_params.get("exposures") or []) if e is not None and e > 0]

    def _extract_timing_parameters(self, experiment_params: Dict[str, Any]) -> tuple:
        """
        Extract tPre (settle time) and tPost (exposure) from experiment parameters.
        
        Priority:
        1. Use performanceTPreMs/performanceTPostMs from frontend if set
        2. Fall back to calculated values from exposure times
        3. Use defaults
        
        Args:
            experiment_params: Dictionary containing experiment parameters
            
        Returns:
            Tuple of (tPre, tPost) in milliseconds
        """
        m_experiment = experiment_params.get('mExperiment')
        
        # Default values
        t_pre = 90.0
        t_post = 50.0
        
        if m_experiment and hasattr(m_experiment, 'parameterValue'):
            param_value = m_experiment.parameterValue
            
            # Check for frontend-provided values first
            frontend_t_pre = getattr(param_value, 'performanceTPreMs', None)
            frontend_t_post = getattr(param_value, 'performanceTPostMs', None)
            
            if frontend_t_pre is not None and frontend_t_pre > 0:
                t_pre = frontend_t_pre
                self._logger.debug(f"Using frontend tPre: {t_pre}ms")
            else:
                # Calculate from exposure times
                t_pre = self._calculate_tpre_from_exposures(experiment_params)
            
            if frontend_t_post is not None and frontend_t_post > 0:
                t_post = frontend_t_post
                self._logger.debug(f"Using frontend tPost: {t_post}ms")
            else:
                exposure_times = self._exposures_ms(experiment_params)
                t_post = exposure_times[0] if exposure_times else 50.0
        
        self._logger.info(f"Timing parameters: tPre={t_pre}ms, tPost={t_post}ms")
        return (t_pre, t_post)

    def _compute_scan_parameters(self,
                                snake_tile: List[Dict],
                                illumination_intensities: List[float],
                                experiment_params: Dict[str, Any]) -> Dict[str, Any]:
        """
        Compute scan parameters for hardware execution.

        Args:
            snake_tile: Single tile containing scan points
            illumination_intensities: List of illumination values
            experiment_params: Dictionary containing experiment parameters

        Returns:
            Dictionary with computed scan parameters
        """
        # Compute scan ranges
        xStart, xEnd, yStart, yEnd, xStep, yStep = self.compute_scan_ranges([snake_tile])

        # Calculate number of steps
        nx = int((xEnd - xStart) // xStep) + 1 if xStep != 0 else 1
        ny = int((yEnd - yStart) // yStep) + 1 if yStep != 0 else 1

        # Firmware laser channels 0..4, mapped by source name -> channel_index
        illumination_list = self.prepare_illumination_parameters(
            illumination_intensities, experiment_params.get("illumination_sources"))

        # The firmware's ``led`` drives the LED *array*. In ImSwitch that is the
        # LED-matrix, which only appears as synthetic ring/DPC channels, and those
        # force normal mode (scan_plan.resolve_channels). A laser manager merely
        # named "LED" is already a laser channel above, so ``led`` stays off here
        # or the same light would be fired twice per position.
        led_value = 0

        # Extract Z-stack parameters
        z_params = self._extract_z_stack_parameters(experiment_params)
        
        # Get tPre and tPost from experiment parameters or calculate defaults
        t_pre, t_post = self._extract_timing_parameters(experiment_params)

        return {
            'xstart': xStart,
            'xstep': xStep,
            'nx': nx,
            'ystart': yStart,
            'ystep': yStep,
            'ny': ny,
            'zstart': z_params['zstart'],
            'zstep': z_params['zstep'],
            'nz': z_params['nz'],
            'tsettle': t_pre,
            'tExposure': t_post,
            'illumination': illumination_list,
            'led': led_value
        }

    def _extract_z_stack_parameters(self, experiment_params: Dict[str, Any]) -> Dict[str, Any]:
        """
        Extract Z-stack parameters from experiment configuration.
        
        Args:
            experiment_params: Dictionary containing experiment parameters
            
        Returns:
            Dictionary with zstart, zstep, nz
        """
        # Relative offsets from the plan; the firmware steps uniformly, so
        # hand-picked non-uniform slices are scanned with their first step.
        z = [float(v) for v in (experiment_params.get("z_positions") or [0.0])]
        return {"zstart": z[0], "zstep": (z[1] - z[0]) if len(z) > 1 else 0.0, "nz": len(z)}

    def _extract_led_value(self, experiment_params: Dict[str, Any]) -> float:
        """
        Extract LED value from experiment parameters.

        Args:
            experiment_params: Dictionary containing experiment parameters

        Returns:
            LED intensity value (0-255)
        """
        m_experiment = experiment_params.get('mExperiment')
        if not m_experiment:
            return 0

        illumination_sources = getattr(m_experiment.parameterValue, 'illumination', [])
        illumination_intensities = getattr(m_experiment.parameterValue, 'illuIntensities', [])

        if not isinstance(illumination_sources, list):
            illumination_sources = [illumination_sources] if illumination_sources else []
        if not isinstance(illumination_intensities, list):
            illumination_intensities = [illumination_intensities] if illumination_intensities else []

        # Find LED index
        led_index = next((i for i, item in enumerate(illumination_sources)
                         if item and "led" in item.lower()), None)

        if led_index is not None and led_index < len(illumination_intensities):
            # Limit LED intensity to 255
            return min(illumination_intensities[led_index], 255)

        return 0

    def _execute_fast_stage_scan(self,
                               scan_params: Dict[str, Any],
                               t_period: float,
                               n_times: int,
                               experiment_params: Dict[str, Any]) -> str:
        """
        Execute the fast stage scan with hardware triggering.
        
        This method has been moved from ExperimentController.startFastStageScanAcquisition
        to consolidate all performance mode logic in one place.

        Args:
            scan_params: Dictionary with scan parameters
            t_period: Period between scans (for timelapse)
            n_times: Number of time points
            experiment_params: Full experiment parameters

        Returns:
            OME-Zarr URL for the saved data
        """
        # Mark scan as running
        self.controller.fastStageScanIsRunning = True
        self.controller._stop()  # Ensure all prior runs are stopped
        
        self.controller._switch_off_all_illumination()

        # Get illumination list from scan params
        illumination_list = list(scan_params.get('illumination', []))
        led_value = scan_params['led']

        # Channels in the order the firmware fires them; the writer's channel
        # axis is exactly this list (at least one so the loop runs once).
        nIlluminations = max(len(stage_scan_channel_sequence(illumination_list, led_value)), 1)

        nx, ny, nz = scan_params['nx'], scan_params['ny'], scan_params['nz']
        xstart, ystart = scan_params['xstart'], scan_params['ystart']
        xstep, ystep, zstep = scan_params['xstep'], scan_params['ystep'], scan_params['zstep']
        zstart = scan_params.get('zstart', 0)       # µm from the current focus, like the plan's offsets
        focus = self.controller.mStage.getPosition().get("Z", 0)
        stack = nz > 1 or zstart != 0

        total_frames = stage_scan_frame_count(nx, ny, nz, illumination_list, led_value)
        self._logger.info(f"Stage-scan: {nx}×{ny}×{nz} ({total_frames} frames)")

        # One row per camera frame-id, in firmware order (scan_plan pins it).
        metadata_list = self._build_scan_metadata(
            nx, ny, nz, xstart, ystart, zstart, xstep, ystep, zstep,
            illumination_list, led_value,
        )

        frame_timeout = max(FRAME_TIMEOUT_SECONDS,
                            3 * (scan_params["tsettle"] + scan_params["tExposure"]) / 1000)

        t_exposure = scan_params["tExposure"]

        # Execute timelapse loop # TODO: check if we have the outer loop for different wells/areas .. should actually come AFTER time points
        for iTime in range(n_times):
            if self._stop_requested.is_set():
                break
            # The firmware takes a start of 0 as "from here" and any other as an absolute place, and
            # it stays where the last field was: go to the start of each time point first.
            self.controller.move_stage_xy(posX=xstart, posY=ystart, relative=False)
            if stack:
                self.controller.move_stage_z(focus + zstart, relative=False)
            # Started anew each time: the pictures are placed by the camera's frame number, which
            # counts from the start of the acquisition.
            if self._use_software_trigger:
                # Software trigger: camera uses internal trigger, we send software triggers
                self._register_camera_trigger_callback()
            else:
                # Hardware trigger: camera receives external TTL signal from firmware
                self._configure_camera_for_hardware_trigger()
            # Reset frame tracking
            self._last_frame_time = time.time()
            self._frame_count = self._frames_saved = 0
            self._expected_frames = total_frames
            # Set up OME-Zarr writer for this time point
            self.controller.mFilePath = os.path.join(
                experiment_params["dirPath"],
                f"{experiment_params['mFileName']}{experiment_params.get('region_suffix', '')}"
                f"_t{iTime:04d}_FastStageScan")
            omezarr_store = OMEFileStorePaths(self.controller.mFilePath)
            data_path = dirtools.UserFileDirs.getValidatedDataPath()
            self.controller.setOmeZarrUrl(self.controller.mFilePath.split(data_path)[-1] + ".ome.zarr")
            
            # Start writer thread
            self.controller._stop_writer_evt = threading.Event()
            frames_taken = threading.Event()
            self.controller._writer_thread_ome = threading.Thread(
                target=self.controller._writer_loop_ome,
                # Keywords: the positional form shifted these into
                # min_period/is_tiff/write_stitched_tiff/is_performance_mode
                # and left nZ_planes = nIlluminations = 1, so every plane and
                # channel was written to z=0, c=0. Each iTime has its own file,
                # so a writer holds one timepoint.
                args=(omezarr_store, total_frames, metadata_list, xstart, ystart,
                      xstep, ystep, nx, ny),
                kwargs=dict(min_period=0, is_performance_mode=True,
                            is_tiff=getattr(self.controller, "_ome_write_tiff", False),
                            write_stitched_tiff=getattr(self.controller, "_ome_write_stitched_tiff", True),
                            nTimePoints=1, nZ_planes=nz,
                            nIlluminations=nIlluminations,
                            on_frame=self._on_frame_saved, frames_taken=frames_taken),
                daemon=True
            )
            self.controller._writer_thread_ome.start()
            
            # illumination_list is already indexed by firmware channel (0..4);
            # trailing zeros only fill unused channels and never shift a value.
            illumination_tuple = tuple((illumination_list + [0] * 5)[:5])
            
            # Reset stagescan completion flag and register callback
            self._register_stagescan_callback()
            
            scan_completed = False
            try:
                # Execute stage scan (non-blocking call to firmware)
                self.controller.mStage.start_stage_scanning(
                    xstart=0, xstep=xstep, nx=nx,  # Use 0 as we start from current position
                    ystart=0, ystep=ystep, ny=ny,
                    zstart=0, zstep=zstep, nz=nz,
                    tsettle=scan_params['tsettle'],
                    tExposure=t_exposure,
                    illumination=illumination_tuple,
                    led=led_value,
                    tTrig=scan_params.get('tTrig'),
                )
                scan_completed = self._wait_for_scan_completion(total_frames, frame_timeout)
            finally:
                if not scan_completed:      # stopped, or no pictures: the firmware would go on alone
                    self.controller.mStage.stop_stage_scanning()
                self._end_writer(self.controller._writer_thread_ome, frames_taken)
                self._unregister_stagescan_callback()
                if stack:
                    self.controller.move_stage_z(focus, relative=False)

            missing = total_frames - self._frames_saved
            if scan_completed and missing > 0:
                self.controller._runError = f"{missing} of {total_frames} pictures are missing."
                self._logger.error(self.controller._runError)

            # If timelapse with multiple time points, wait for period
            if n_times > 1 and iTime < n_times - 1:
                self._stop_requested.wait(max(0, t_period))

        self.controller.fastStageScanIsRunning = False
        return self.controller.getOmeZarrUrl()

    def _build_scan_metadata(self, nx: int, ny: int, nz: int,
                            xstart: float, ystart: float, zstart: float,
                            xstep: float, ystep: float, zstep: float,
                            illumination: List[float], led: float) -> List[Dict]:
        """One metadata row per camera frame, in the firmware's trigger order.

        Delegates to :func:`scan_plan.stage_scan_frame_table`, the single
        definition of that order shared with the fast-stage-scan API (and
        mirrored by the uc2-ESP native test), so frame-id -> row can't drift.
        """
        return stage_scan_frame_table(nx, ny, nz, xstart, ystart, zstart,
                                      xstep, ystep, zstep, illumination, led, snake=True)

    def _register_stagescan_callback(self) -> None:
        """Register callback for stagescan completion signal from firmware."""
        if self._stagescan_callback_registered:
            return
        
        self._stagescan_complete_event.clear()
        
        try:
            if hasattr(self.controller, 'mStage'):
                self.controller.mStage.reset_stagescan_complete()
                self.controller.mStage.register_stagescan_callback(self._on_stagescan_complete)
                self._stagescan_callback_registered = True
                self._logger.debug("Stagescan callback registered")
        except Exception as e:
            self._logger.warning(f"Could not register stagescan callback: {e}")

    def _unregister_stagescan_callback(self) -> None:
        """Unregister stagescan completion callback."""
        try:
            if hasattr(self.controller, 'mStage') and self._stagescan_callback_registered:
                self.controller.mStage.unregister_stagescan_callback(self._on_stagescan_complete)
                self._stagescan_callback_registered = False
                self._logger.debug("Stagescan callback unregistered")
        except Exception as e:
            self._logger.debug(f"Could not unregister stagescan callback: {e}")

    def _on_stagescan_complete(self, data: Dict[str, Any]) -> None:
        """
        Callback function for stagescan completion signal from firmware.
        
        Expected JSON: {"stagescan": true, "frames": N, "moveTimeouts": k,
                        "aborted": 0|1, "qid": 0, "success": 1}
        (older firmware sends only stagescan/qid/success).

        Args:
            data: Dictionary with completion information
        """
        self._logger.info(f"Stagescan completion signal received: {data}")
        fired = data.get("frames")
        if fired is not None and self._expected_frames and int(fired) != int(self._expected_frames):
            # The writer pairs frame-id k with row k of the frame table; a
            # different trigger count means the two sides disagree on the order.
            self._logger.error(
                f"Firmware fired {fired} triggers but the frame table has {self._expected_frames} rows; "
                "frames after the first mismatch carry the wrong metadata")
        if data.get("aborted") or data.get("moveTimeouts"):
            self._logger.warning(
                f"Stagescan ended with aborted={data.get('aborted')} moveTimeouts={data.get('moveTimeouts')}")
        time.sleep(0.5)  # let the last frame reach the writer before we finish
        self._stagescan_complete_event.set()

    def _end_writer(self, writer: threading.Thread, frames_taken: threading.Event) -> None:
        """Let the writer save what the camera still holds, then read no more frames.

        To be done before the camera runs free again: after missed triggers the writer went on
        waiting, took every live picture (the live view stood still) and saved them as pictures
        of the scan (FRAME, 2026-12-22).
        """
        self.controller._stop_writer_evt.set()
        deadline = time.time() + WRITER_DRAIN_SECONDS
        while writer.is_alive() and not frames_taken.wait(0.05):
            if time.time() > deadline:
                self._logger.warning("The writer is still busy with the pictures of the scan")
                return

    def _on_frame_saved(self, saved: int) -> None:
        """A picture is in the file: with a hardware trigger the only count of frames there is."""
        self._frames_saved = saved
        self._last_frame_time = time.time()
        if not self._use_software_trigger:
            self._frame_count = saved

    def _wait_for_scan_completion(self, expected_frames: int, frame_timeout: float) -> bool:
        """Until the firmware says the scan is over or every frame is in; False after a stop.

        Raises TimeoutError when no frame came for ``frame_timeout`` seconds.
        """
        while not self._stagescan_complete_event.wait(0.1):
            if self._stop_requested.is_set():
                return False
            if self._frame_count >= expected_frames:
                self._logger.info(f"All {expected_frames} frames received")
                # The firmware refuses a new scan until it has ended this one, and with a software
                # trigger the last picture is still on its way
                if not self._stagescan_complete_event.wait(2.0):    # the message got lost: do not
                    self.controller.mStage.stop_stage_scanning()    # let the next scan wait for it
                return True
            if time.time() - self._last_frame_time > frame_timeout:
                raise TimeoutError(NO_TRIGGER_MESSAGES if self._use_software_trigger else NO_TRIGGER_SIGNAL)
        return not self._stop_requested.is_set()

    def _configure_camera_for_hardware_trigger(self) -> None:
        """
        Configure camera for hardware (external) trigger mode.
        
        In hardware trigger mode, the camera receives TTL pulses from the 
        ESP32 firmware to trigger image acquisition.
        """
        try:
            self._logger.debug("Configuring camera for hardware trigger mode")
            self.controller.mDetector.stopAcquisition()
            self.controller.mDetector.setTriggerSource("External trigger")
            self.controller.mDetector.flushBuffers()
            self.controller.mDetector.startAcquisition()
            self._logger.debug("Camera configured for external trigger")
        except Exception as e:
            self._logger.warning(f"Could not configure camera for hardware trigger: {e}")

    def _register_camera_trigger_callback(self) -> None:
        """
        Register callback for camera trigger signal from firmware.
        This enables software-triggered acquisition based on hardware events.
        """
        if self._camera_trigger_callback_registered and False: # TODO:we don't derigster that properly yet
            return
        
        self.controller.mDetector.stopAcquisition()
        self.controller.mDetector.setTriggerSource("Internal trigger") # should be Internal trigger for software trigger
        self.controller.mDetector.flushBuffers()
        self.controller.mDetector.startAcquisition()

        try:
            if hasattr(self.controller, 'mStage') and hasattr(self.controller.mStage, '_rs232manager'):
                esp32 = self.controller._master.UC2ConfigManager.ESP32 # TODO: Hacky, but works
                if hasattr(esp32, 'camera_trigger'):
                    esp32.camera_trigger.register_callback(0, self._on_camera_trigger)
                    self._camera_trigger_callback_registered = True
                    self._logger.debug("Camera trigger callback registered")
        except Exception as e:
            self._logger.warning(f"Could not register camera trigger callback: {e}")

    def _unregister_camera_trigger_callback(self) -> None:
        """
        Unregister camera trigger callback.
        """
        
        # 1. prepare camera TODO: We should move this to performance mode class?
        self.controller.mDetector.stopAcquisition()
        self.controller.mDetector.setTriggerSource("External trigger")
        self.controller.mDetector.flushBuffers()
        self.controller.mDetector.startAcquisition()

        try:
            if hasattr(self.controller, 'mStage') and hasattr(self.controller.mStage, '_rs232manager'):
                esp32 = self.controller.mStage._rs232manager._esp32
                if hasattr(esp32, 'camera_trigger'):
                    esp32.camera_trigger.unregister_callback(0)
                    self._camera_trigger_callback_registered = False
        except Exception as e:
            self._logger.debug(f"Could not unregister camera trigger callback: {e}")

    def _on_camera_trigger(self, trigger_info: Dict[str, Any]) -> None:
        """
        Callback function for camera trigger events from firmware.
        
        Args:
            trigger_info: Dictionary with trigger information
        """
        self._last_frame_time = time.time()
        # Newer firmware numbers the triggers ({"cam":1,"frame":n}); a gap
        # means a notification was lost, so the frame count is unreliable.
        frame = trigger_info.get("frame") if isinstance(trigger_info, dict) else None
        if frame is not None and int(frame) != self._frame_count:
            self._logger.warning(f"Camera trigger notification {frame} arrived, expected {self._frame_count}")
            self._frame_count = int(frame)
        self._frame_count += 1

        if self._use_software_trigger:
            # Trigger software capture
            try:
                if hasattr(self.controller, 'mDetector'):
                    self.controller.mDetector.sendSoftwareTrigger() # TODO: This function is not implemented  in all detectors
                    self._logger.info(f"Software trigger sent for frame {self._frame_count}")
            except Exception as e:
                self._logger.error(f"Error during software trigger: {e}")

    def set_software_trigger_mode(self, enabled: bool) -> None:
        """
        Enable or disable software trigger mode.
        
        When enabled, the camera will be triggered via software when the
        firmware sends {"cam":1} signals, instead of relying on hardware triggers.
        
        Args:
            enabled: True to use software triggering, False for hardware triggering
        """
        self._use_software_trigger = enabled
        self._logger.info(f"Software trigger mode {'enabled' if enabled else 'disabled'}")

        if enabled:
            self._register_camera_trigger_callback()
        else:
            self._unregister_camera_trigger_callback()

    def is_hardware_capable(self) -> bool:
        """
        Check if hardware supports performance mode execution.

        Returns:
            True if hardware supports performance mode, False otherwise
        """
        return (hasattr(self.controller.mStage, "start_stage_scanning") and
                hasattr(self.controller.mDetector, "setTriggerSource"))

    def is_scan_running(self) -> bool:
        """
        Check if a performance mode scan is currently running.

        Returns:
            True if scan is running, False otherwise
        """
        return self._scan_running

    def get_scan_status(self) -> Dict[str, Any]:
        """
        Get the current status of the performance mode scan.

        Returns:
            Dictionary with scan status information
        """
        status = "idle" if not self._scan_running else (
            "stopping" if self._stop_requested.is_set() else "running")
        return {
            "status": status,
            "running": self._scan_running,
            "mode": "performance",
            "frames_received": self._frame_count,
            "expected_frames": self._expected_frames,
            "software_trigger_mode": self._use_software_trigger
        }

    def stop_scan(self) -> Dict[str, Any]:
        """
        Stop the performance mode scan.

        Returns:
            Dictionary with stop result
        """
        if self._scan_running:
            self._stop_requested.set()      # no further area or time point

            # Stop hardware scan
            try:
                self.controller.mStage.stop_stage_scanning()
            except Exception as e:
                self._logger.warning(f"Error stopping stage scan: {e}")

            # The scan's thread saves what the camera still holds and gives the camera back
            if self._scan_thread:
                self._scan_thread.join(timeout=5.0)
            if self._scan_running:
                return {"status": "stopping", "message": "Performance mode scan is stopping"}
            return {"status": "stopped", "message": "Performance mode scan stopped"}
        else:
            return {"status": "not_running", "message": "No performance mode scan is running"}

    def force_stop_scan(self) -> Dict[str, Any]:
        """
        Force stop the performance mode scan.

        Returns:
            Dictionary with force stop result
        """
        self._stop_requested.set()
        self._scan_running = False
        
        # Force stop hardware
        try:
            self.controller.mStage.stop_stage_scanning()
            self.controller.fastStageScanIsRunning = False
        except Exception as e:
            self._logger.warning(f"Error force stopping scan: {e}")
        
        # Reset camera
        self._reset_camera_to_continous_trigger()
        
        if self._scan_thread and self._scan_thread.is_alive():
            # Don't wait for thread to finish gracefully in force stop
            pass
        return {"status": "force_stopped", "message": "Performance mode scan force stopped"}

    def pause_scan(self) -> Dict[str, Any]:
        """
        Pause is not supported in performance mode.

        Returns:
            Dictionary indicating pause is not supported
        """
        return {"status": "not_supported", "message": "Pause is not supported in performance mode"}

    def resume_scan(self) -> Dict[str, Any]:
        """
        Resume is not supported in performance mode.

        Returns:
            Dictionary indicating resume is not supported
        """
        return {"status": "not_supported", "message": "Resume is not supported in performance mode"}
    
    def _save_performance_protocol(self,
                                  scan_params: Dict[str, Any],
                                  experiment_params: Dict[str, Any],
                                  zarr_url: str) -> None:
        """
        Save performance mode experiment protocol to JSON.
        
        Args:
            scan_params: Dictionary with scan parameters
            experiment_params: Dictionary with experiment parameters
            zarr_url: URL/path to the saved OME-Zarr data
        """
        try:
            # Extract experiment info
            m_experiment = experiment_params.get('mExperiment')
            illumination_sources = []
            illumination_intensities = []
            exposures = []
            
            if m_experiment and hasattr(m_experiment, 'parameterValue'):
                param_value = m_experiment.parameterValue
                illumination_sources = getattr(param_value, 'illumination', [])
                illumination_intensities = getattr(param_value, 'illuIntensities', [])
                exposures = self._exposures_ms(experiment_params)
            
            # Build protocol data
            protocol_data = {
                "experiment_name": getattr(m_experiment, 'name', 'performance_scan') if m_experiment else 'performance_scan',
                "experiment_mode": "performance",
                "trigger_mode": "software" if self._use_software_trigger else "hardware",
                "data_path": zarr_url,
                "scan_parameters": {
                    "xstart": scan_params['xstart'],
                    "xstep": scan_params['xstep'],
                    "nx": scan_params['nx'],
                    "ystart": scan_params['ystart'],
                    "ystep": scan_params['ystep'],
                    "ny": scan_params['ny'],
                    "zstart": scan_params['zstart'],
                    "zstep": scan_params['zstep'],
                    "nz": scan_params['nz'],
                    "tsettle": scan_params['tsettle'],
                    "tExposure": scan_params['tExposure'],
                    "illumination": scan_params['illumination'],
                    "led": scan_params['led']
                },
                "timelapse": {
                    "tPeriod": experiment_params.get('tPeriod', 1),
                    "nTimes": experiment_params.get('nTimes', 1)
                },
                "illumination_sources": illumination_sources,
                "illumination_intensities": illumination_intensities,
                "exposures": exposures,
                "total_frames": stage_scan_frame_count(scan_params['nx'], scan_params['ny'], scan_params['nz'],
                                                       scan_params['illumination'], scan_params['led']),
            }
            
            # Create protocol file path from controller's mFilePath
            if hasattr(self.controller, 'mFilePath') and self.controller.mFilePath:
                protocol_file_path = self.controller.mFilePath
            else:
                # Fallback to save_dir
                timeStamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                protocol_file_path = os.path.join(self.controller.save_dir, f"{timeStamp}_FastStageScan")
            
            self.save_experiment_protocol(protocol_data, protocol_file_path, mode="performance")
            
        except Exception as e:
            self._logger.error(f"Failed to save performance mode protocol: {e}")
