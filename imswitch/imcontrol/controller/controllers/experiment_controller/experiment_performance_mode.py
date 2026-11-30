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
from imswitch.imcontrol.model.io import OMEWriter, OMEFileStorePaths
from imswitch.imcommon.model import dirtools


# Default timeout multiplier for scan operations
SCAN_TIMEOUT_MULTIPLIER = 1.25
# Default margin for exposure time calculations
EXPOSURE_TIME_MARGIN = 1.25
# Frame timeout - if no frames received within this time, abort scan (only for hardware trigger)
FRAME_TIMEOUT_SECONDS = 10.0
# Default stagescan completion timeout in seconds
STAGESCAN_COMPLETION_TIMEOUT = 300.0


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
        self._expected_frames = 0
        self._use_software_trigger = False  # Option to use software trigger via callback
        self._camera_trigger_callback_registered = False
        self._stagescan_callback_registered = False
        self._stagescan_complete_event = threading.Event()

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

            # Check if single TIFF writing is enabled
            is_single_tiff_mode = getattr(self.controller, '_ome_write_single_tiff', False)
            file_writers = []

            if is_single_tiff_mode:
                # Set up OME writers similar to normal mode for single TIFF output
                file_writers = self._setup_ome_writers(
                    snake_tiles, illumination_intensities, experiment_params
                )

            protocol_saved = False  # Ensure protocol is written only once per experiment
            for region_index, snake_tile in enumerate(snake_tiles):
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
                    self._logger.error("Too many points in X/Y direction. Please reduce the number of points.")
                    return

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

            # Finalize OME writers if they were created
            if file_writers:
                self._finalize_ome_writers(file_writers)

            # Reset camera to software triggering after scan
            self._reset_camera_to_continous_trigger()

            # Set LED status to idle when scan completes successfully
            self.controller.set_led_status("idle")

        except Exception as e:
            self._logger.error(f"Error in performance mode scan: {str(e)}")
            # Set LED status to error
            self.controller.set_led_status("error")
            # Ensure camera is reset on error
            self._reset_camera_to_continous_trigger()
        finally:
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
        
        # Move to initial position first
        self.controller.move_stage_xy(
            posX=scan_params['xstart'],
            posY=scan_params['ystart'],
            relative=False
        )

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
        zstart = scan_params.get('zstart', 0)

        total_frames = stage_scan_frame_count(nx, ny, nz, illumination_list, led_value)
        self._logger.info(f"Stage-scan: {nx}×{ny}×{nz} ({total_frames} frames)")

        # One row per camera frame-id, in firmware order (scan_plan pins it).
        metadata_list = self._build_scan_metadata(
            nx, ny, nz, xstart, ystart, zstart, xstep, ystep, zstep,
            illumination_list, led_value,
        )

        # Reset frame tracking
        self._last_frame_time = time.time()
        self._frame_count = 0
        self._expected_frames = total_frames
        
        # Configure camera trigger source based on mode
        if self._use_software_trigger:
            # Software trigger: camera uses internal trigger, we send software triggers
            self._register_camera_trigger_callback()
        else:
            # Hardware trigger: camera receives external TTL signal from firmware
            self._configure_camera_for_hardware_trigger()

        t_exposure = scan_params["tExposure"]

        # Execute timelapse loop # TODO: check if we have the outer loop for different wells/areas .. should actually come AFTER time points
        for iTime in range(n_times):
            # Set up OME-Zarr writer for this time point
            self.controller.mFilePath = os.path.join(
                experiment_params["dirPath"],
                f"{experiment_params['mFileName']}{experiment_params.get('region_suffix', '')}"
                f"_t{iTime:04d}_FastStageScan")
            omezarr_store = OMEFileStorePaths(self.controller.mFilePath)
            data_path = dirtools.UserFileDirs.getValidatedDataPath()
            self.controller.setOmeZarrUrl(self.controller.mFilePath.split(data_path)[-1] + ".ome.zarr")
            
            # Start writer thread
            self.controller._stop_writer_evt.clear()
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
                            nIlluminations=nIlluminations),
                daemon=True
            )
            self.controller._writer_thread_ome.start()
            
            # illumination_list is already indexed by firmware channel (0..4);
            # trailing zeros only fill unused channels and never shift a value.
            illumination_tuple = tuple((illumination_list + [0] * 5)[:5])
            
            # Reset stagescan completion flag and register callback
            self._register_stagescan_callback()
            
            # Execute stage scan (non-blocking call to firmware)
            self.controller.mStage.start_stage_scanning(
                xstart=0, xstep=xstep, nx=nx,  # Use 0 as we start from current position
                ystart=0, ystep=ystep, ny=ny,
                zstart=zstart, zstep=zstep, nz=nz,
                tsettle=scan_params['tsettle'],
                tExposure=t_exposure,
                illumination=illumination_tuple,
                led=led_value,
                tTrig=scan_params.get('tTrig'),
            )

            # Wait for stagescan completion with timeout
            scan_completed = self._wait_for_scan_completion(total_frames, t_period)
            
            if not scan_completed:
                self._logger.warning(f"Scan timeout or incomplete at time point {iTime+1}/{n_times}")
            
            # Unregister stagescan callback
            self._unregister_stagescan_callback()
            
            # If timelapse with multiple time points, wait for period
            if n_times > 1 and iTime < n_times - 1:
                time.sleep(max(0, t_period))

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

    def _wait_for_scan_completion(self, expected_frames: int, timeout: float) -> bool:
        """
        Wait for scan completion using stagescan callback.
        
        In software trigger mode, we rely on the stagescan completion callback.
        In hardware trigger mode, we also monitor frame count as backup.
        
        Args:
            expected_frames: Number of frames expected
            timeout: Maximum wait time in seconds (ignored for software trigger)
            
        Returns:
            True if scan completed successfully, False if timeout
        """
        # Calculate a reasonable timeout based on expected frames
        # For software trigger mode, use a longer timeout since we actively trigger # TODO or stop if we have collected all the frames 
        '''
        if self._use_software_trigger:
            # Software trigger: wait for stagescan completion signal only
            max_timeout = STAGESCAN_COMPLETION_TIMEOUT
            self._logger.debug(f"Waiting for stagescan completion (software trigger mode, timeout={max_timeout}s)")
            
            completed = self._stagescan_complete_event.wait(timeout=max_timeout)
            return completed
        else:
        '''
        if 1:
            # Hardware trigger mode: wait for stagescan completion OR frame timeout
            max_timeout = max(STAGESCAN_COMPLETION_TIMEOUT, timeout * 2)
            start_time = time.time()
            
            self._logger.debug(f"Waiting for stagescan completion (hardware trigger mode)")
            self._stagescan_complete_event.clear()
            while not self._stagescan_complete_event.is_set():  # TODO: We need to set this event from the ExperimentController when a new experiment is started or stopped
                elapsed = time.time() - start_time
                
                # Check for overall timeout
                if elapsed > max_timeout:
                    self._logger.warning(f"Stagescan timeout after {elapsed:.1f}s")
                    return False
                # TODO: We need to listen to the stop flag from the Experimentcontroller here, too
                # Check for frame timeout (no frames received for too long)
                if self._last_frame_time and (time.time() - self._last_frame_time > FRAME_TIMEOUT_SECONDS):
                    self._logger.warning(f"No frames received for {FRAME_TIMEOUT_SECONDS}s - possible hardware issue")
                    # Don't abort yet, wait for completion signal
                
                # Check if we received all expected frames
                if self._frame_count >= expected_frames:
                    time.sleep(0.5)  # Small delay to ensure all processing is done # TODO: We should rather count stored frames not camera triggers? 
                    self._logger.info(f"All {expected_frames} frames received")
                    return True
                
                time.sleep(0.1)
            
            return True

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

    def _setup_ome_writers(self,
                          snake_tiles: List[List[Dict]],
                          illumination_intensities: List[float],
                          experiment_params: Dict[str, Any]) -> List[OMEWriter]:
        """One writer over all positions, single-TIFF mode only (the fast scan writes its own zarr)."""
        if not getattr(self.controller, "_ome_write_single_tiff", False):
            return []
        dir_path, m_file_name = experiment_params["dirPath"], experiment_params["mFileName"]
        grid_shape, grid_geometry = self.calculate_grid_parameters([tile for tiles in snake_tiles for tile in tiles])
        n_channels, channel_names = self.channel_layout(
            illumination_intensities, getattr(self.controller, "_illuminationSources", None), None)
        writer_config = self.create_writer_config(
            write_tiff=False, write_zarr=getattr(self.controller, "_ome_write_zarr", True),
            write_stitched_tiff=False, write_tiff_single=True,
            write_individual_tiffs=getattr(self.controller, "_ome_write_individual_tiffs", False),
            pyramid=getattr(self.controller, "_ome_pyramid", False),
            min_period=0.1, n_time_points=experiment_params.get("nTimes", 1),
            n_z_planes=self._extract_z_stack_parameters(experiment_params)["nz"],
            n_channels=n_channels, channel_names=channel_names,
        )
        writer = OMEWriter(
            file_paths=self.create_ome_file_paths(os.path.join(dir_path, f"{m_file_name}_0_performance_scan"), None),
            tile_shape=self.tile_shape(), grid_shape=grid_shape, grid_geometry=grid_geometry,
            config=writer_config, logger=self._logger, isRGB=getattr(self.controller, "isRGB", False),
        )
        self.write_plate_sidecar(snake_tiles, experiment_params.get("region_meta", {}), dir_path)
        return [writer]

    def _finalize_ome_writers(self, file_writers: List[OMEWriter]) -> None:
        """
        Finalize OME writers after scan completion.
        
        Args:
            file_writers: List of OMEWriter instances to finalize
        """
        for writer in file_writers:
            try:
                writer.finalize()
                self._logger.debug("OME writer finalized successfully")
            except Exception as e:
                self._logger.error(f"Error finalizing OME writer: {str(e)}")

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
        status = "running" if self._scan_running else "idle"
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
            self._scan_running = False
            
            # Stop hardware scan
            try:
                self.controller.mStage.stop_stage_scanning()
            except Exception as e:
                self._logger.warning(f"Error stopping stage scan: {e}")
            
            if self._scan_thread and self._scan_thread.is_alive():
                self._scan_thread.join(timeout=5.0)  # Wait up to 5 seconds for thread to finish

            # Reset camera to software trigger
            self._reset_camera_to_continous_trigger()

            # Set LED status to idle
            self.controller.set_led_status("idle")

            return {"status": "stopped", "message": "Performance mode scan stopped"}
        else:
            return {"status": "not_running", "message": "No performance mode scan is running"}

    def force_stop_scan(self) -> Dict[str, Any]:
        """
        Force stop the performance mode scan.

        Returns:
            Dictionary with force stop result
        """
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
