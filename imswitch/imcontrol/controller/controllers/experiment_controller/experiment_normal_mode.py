"""
Normal mode implementation for ExperimentController.

This module handles experiment execution where Python controls each step
of the scanning process using workflow steps for precise control.
"""

import os
import re
from typing import List, Dict, Any, Optional
import numpy as np

from imswitch.imcontrol.model.managers.WorkflowManager import WorkflowStep
from imswitch.imcontrol.model.io import OMEWriter, OMEROConnectionParams
from .experiment_mode_base import ExperimentModeBase, DPC_SUB_DIRS



def _sanitize_name(name: str, max_len: int = 40) -> str:
    """Make a position/area name safe to use as a file/folder path component.

    Keeps alphanumerics, dot, dash and underscore; collapses every other run of
    characters to a single dash; trims separators and length. Returns "" for an
    empty/None input so callers can fall back to the legacy index-only naming
    (keeping the output byte-identical when no name is set).
    """
    s = re.sub(r"[^0-9A-Za-z._-]+", "-", str(name or "").strip())
    s = s.strip("-_.")
    return s[:max_len]


class ExperimentNormalMode(ExperimentModeBase):
    """
    Normal mode experiment execution.

    In normal mode, Python controls each step: moving stage, setting illumination,
    acquiring frames, and saving data. This provides maximum flexibility and
    precise control over the experiment sequence.
    """

    def execute_experiment(self,
                         snake_tiles: List[List[Dict]] = None,
                         illumination_intensities: List[float] = None,
                         illumination_sources: List[str] = None,
                         isRGB: bool = False,
                         shared_file_writers: Optional[List[OMEWriter]] = None,
                         omero_connection_params: Optional[OMEROConnectionParams] = None,
                         shared_omero_key: Optional[str] = None,
                         ctx=None,
                         **kwargs) -> Dict[str, Any]:
        """
        Execute experiment in normal mode.

        Preferred call form (used by ``ExperimentController.startWellplateExperiment``)::

            self.execute_experiment(ctx=execution_context,
                                    shared_file_writers=...,
                                    omero_connection_params=...,
                                    shared_omero_key=...)

        The historical kwargs-based form is still supported for any
        external callers; when ``ctx`` is provided it is flattened to
        kwargs via ``ExecutionContext.to_kwargs()``.

        Args:
            ctx: Optional :class:`ExecutionContext` carrying snake tiles,
                Z offsets, resolved illumination/exposure/gain lists,
                output paths, the validated ``Experiment`` model, and the
                current timepoint index.
            snake_tiles, illumination_intensities, illumination_sources,
            isRGB: legacy positional/kwarg fallback when ``ctx`` is None.
            shared_file_writers: Optional shared writers from previous timepoints (for timelapse).
            omero_connection_params: Optional OMERO connection parameters for streaming upload.
            shared_omero_key: Optional key for shared OMERO uploader.
            **kwargs: Additional parameters (z_positions, exposures, gains, etc.).

        Returns:
            Dictionary with execution results including workflow steps and file writers
        """
        # If a typed ExecutionContext was provided, flatten it onto kwargs
        # so the existing body below stays unchanged.  Caller-supplied
        # kwargs win over ctx values to keep the override path open.
        # TODO: We should probably use this to always use the experiment object?
        if ctx is not None:
            ctx_kwargs = ctx.to_kwargs()
            snake_tiles = ctx_kwargs.pop("snake_tiles")
            illumination_intensities = ctx_kwargs.pop("illumination_intensities")
            illumination_sources = ctx_kwargs.pop("illumination_sources")
            isRGB = ctx_kwargs.pop("isRGB", isRGB)
            for _key, _val in ctx_kwargs.items():
                kwargs.setdefault(_key, _val)

        self._logger.debug("Normal mode is enabled. Creating workflow steps for precise control.")

        # Extract parameters
        region_meta = kwargs.get('region_meta') or {}
        z_positions = kwargs.get('z_positions', [0])
        exposures = kwargs.get('exposures', [100])
        gains = kwargs.get('gains', [1])
        # Per-source kind tags + kind-specific params (radius/RGB for the
        # LED-matrix synthetic channels).  Default to "default"/empty so
        # callers that don't yet thread these through keep working.
        illumination_kinds = kwargs.get('illumination_kinds') or []
        illumination_params = kwargs.get('illumination_params') or {}
        if not illumination_kinds:
            illumination_kinds = ["default"] * len(illumination_sources or [])
        # Defence-in-depth against array misalignment: build a name→kind dict
        # so every downstream lookup goes by name, never by index.  Earlier
        # bugs collapsed illumination_sources without touching the kinds
        # array, which then mapped a synthetic "LED Matrix Ring" source to
        # the kind "default" at index 0 and tried to drive it through
        # set_laser_power (which has no laser by that name).  With this dict
        # any future asymmetric filtering is harmless.
        def _kind_for(name: str) -> str:
            # Prefer explicit mapping from the parallel arrays as supplied;
            # only fall back to "default" if the source is genuinely unknown.
            for _n, _k in zip(illumination_sources or [], illumination_kinds or []):
                if _n == name:
                    return _k
            return "default"
        # Effective channel-frame count: ring contributes 1, dpc contributes 4,
        # default contributes 1.  Used to size the OME writer's channel axis
        # so DPC's four sub-frames all fit.  (DPC_SUB_DIRS is the module-level
        # constant defined at the top of this file.)
        def _effective_frames_for_kind(kind: str) -> int:
            return 4 if kind == "dpc" else 1
        exp_name = kwargs.get('exp_name', 'experiment')
        dir_path = kwargs.get('dir_path', '')
        m_file_name = kwargs.get('m_file_name', 'experiment')
        t = kwargs.get('t', 0)  # time index
        is_auto_focus = kwargs.get('is_auto_focus', False)
        autofocus_min = kwargs.get('autofocus_min', 0)
        autofocus_max = kwargs.get('autofocus_max', 0)
        autofocus_step_size = kwargs.get('autofocus_step_size', 1)
        # The per-position autofocus searches like the focus map: the panel's range and
        # step, at most ParameterValue.MAX_AUTOFOCUS_PLANES planes, two-stage when asked.
        # From Min/Max/StepSize it swept 2001 planes at 0.1 µm (FRAME, 2026-12-22).
        self._af_kwargs = kwargs.get('autofocus_kwargs') or {}
        autofocus_illumination_channel = kwargs.get('autofocus_illumination_channel', '')
        autofocus_mode = kwargs.get('autofocus_mode', 'software')  # 'hardware' or 'software'
        autofocus_software_method = kwargs.get('autofocus_software_method', 'scan')  # 'scan' or 'hillClimbing'
        autofocus_hc_initial_step = kwargs.get('autofocus_hc_initial_step', 20.0)
        autofocus_hc_min_step = kwargs.get('autofocus_hc_min_step', 1.0)
        autofocus_hc_step_reduction = kwargs.get('autofocus_hc_step_reduction', 0.5)
        autofocus_hc_max_iterations = kwargs.get('autofocus_hc_max_iterations', 50)
        autofocus_max_attempts = kwargs.get('autofocus_max_attempts', 2)
        autofocus_target_focus_setpoint = kwargs.get('autofocus_target_focus_setpoint', None)
        # Autofocus scheduling: every Nth FOV within a round, every Nth round,
        # and whether the result updates the region's Z offset.
        autofocus_every_n_fovs = max(1, int(kwargs.get('autofocus_every_n_fovs', 1) or 1))
        autofocus_period_rounds = max(1, int(kwargs.get('autofocus_period_rounds', 1) or 1))
        # FOV counter for the above, across all regions. Reset per timepoint.
        self._af_fov_count = 0
        autofocus_apply_global_offset = kwargs.get('autofocus_apply_global_offset', True)
        initial_z_position = kwargs.get('initial_z_position', None)
        t_period = kwargs.get('t_period', 1)
        # Timing parameters from GUI (used for settle/exposure waits)
        t_pre_s = np.max((kwargs.get('t_pre_s', 0.09), 0.02))  # Pre-exposure settle time in seconds
        t_post_s = kwargs.get('t_post_s', 0.05)  # Post-exposure time in seconds
        # New parameters for multi-timepoint support
        n_times = kwargs.get('n_times', 1)  # Total number of time points
        # One gapless recording instead of time points (scan_plan.burst_limits)
        burst = kwargs.get('burst')
        if burst:
            # Any TIFF format ticked means TIFF: it writes about ten times faster than Zarr.
            as_zarr = self.controller._ome_write_zarr and not (
                self.controller._ome_write_tiff or self.controller._ome_write_individual_tiffs)
            burst = {**burst, "path": os.path.join(
                dir_path, f"{m_file_name}.ome.{'zarr' if as_zarr else 'tiff'}")}
        # Illumination mode: keep illumination on for entire acquisition?
        keep_illumination_on = kwargs.get('keep_illumination_on', False)
        # Passthrough (no light in the experiment): the sentinel power 1 must
        # not reach the device, or the light lit by hand went dark.
        illumination_passthrough = kwargs.get('illumination_passthrough', False)
        # Turn illumination off during the wait between timelapse rounds even
        # when keep_illumination_on keeps it on within a round.
        turn_off_between_timepoints = kwargs.get('turn_off_between_timepoints', True)

        # Initialize workflow components
        workflow_steps = []
        file_writers = []
        step_id = 0

        # Set up OME writers for each tile
        # If shared_file_writers provided (timelapse), reuse them; otherwise create new
        if shared_file_writers is not None:
            file_writers = shared_file_writers
            self._logger.debug(f"Reusing {len(file_writers)} shared file writers from previous timepoint")
        elif not burst:     # a burst writes its own file
            file_writers = self._setup_ome_writers(
                snake_tiles, region_meta, t, exp_name, dir_path, m_file_name,
                z_positions, illumination_intensities, isRGB=isRGB,
                omero_connection_params=omero_connection_params,
                shared_omero_key=shared_omero_key,
                n_times=n_times,
                illumination_kinds=illumination_kinds,
                flat_fields=kwargs.get('flat_fields') or {},
            )
        # Compute writer offset for multi-timepoint experiments.
        # Each timepoint creates its own set of writers, so the flat
        # file_writers list is indexed as: t * num_tiles + tile_index.
        # This holds for single-position runs too: they still get one writer
        # per region per timepoint (_setup_ome_writers), so the old
        # "single TIFF mode" shortcut (index = t) sent every region's frames
        # to the wrong writer whenever there was more than one region.
        writer_offset = t * len(snake_tiles)

        # If keep_illumination_on, turn on all active illumination sources once
        # at the beginning instead of toggling per frame.
        # LED-matrix synthetic channels ("ring"/"dpc") are excluded — they must
        # be toggled per-frame because each frame uses a different pattern
        # (and DPC explicitly cycles 4 patterns per position).
        if keep_illumination_on and not illumination_passthrough:
            for illu_index, illu_source in enumerate(illumination_sources):
                illu_intensity = illumination_intensities[illu_index] if illu_index < len(illumination_intensities) else 0
                illu_kind = _kind_for(illu_source)  # name-based lookup; immune to array misalignment
                if illu_intensity > 0 and illu_kind == "default":
                    workflow_steps.append(WorkflowStep(
                        name=f"Turn on illumination (continuous): {illu_source}",
                        step_id=step_id,
                        main_func=self.controller.set_laser_power,
                        main_params={"power": illu_intensity, "channel": illu_source},
                        post_funcs=[self.controller.wait_time],
                        post_params={"seconds": t_pre_s},
                    ))
                    step_id += 1

        # Create workflow steps for each tile
        for position_center_index, tiles in enumerate(snake_tiles):
            step_id = self._create_tile_workflow_steps(
                tiles, position_center_index, step_id, workflow_steps,
                z_positions, initial_z_position, illumination_sources, illumination_intensities,
                exposures, gains, t, is_auto_focus, autofocus_min,
                autofocus_max, autofocus_step_size, autofocus_illumination_channel,
                autofocus_mode, autofocus_max_attempts, autofocus_target_focus_setpoint, n_times,
                autofocus_software_method=autofocus_software_method,
                autofocus_hc_initial_step=autofocus_hc_initial_step,
                autofocus_hc_min_step=autofocus_hc_min_step,
                autofocus_hc_step_reduction=autofocus_hc_step_reduction,
                autofocus_hc_max_iterations=autofocus_hc_max_iterations,
                t_pre_s=t_pre_s, t_post_s=t_post_s,
                writer_offset=writer_offset,
                keep_illumination_on=keep_illumination_on,
                illumination_kinds=illumination_kinds,
                illumination_params=illumination_params,
                autofocus_every_n_fovs=autofocus_every_n_fovs,
                autofocus_period_rounds=autofocus_period_rounds,
                autofocus_apply_global_offset=autofocus_apply_global_offset,
                burst=burst,
            )

        # Add finalization steps
        step_id = self._add_finalization_steps(
            workflow_steps, step_id, snake_tiles, illumination_sources,
            illumination_intensities, t_period, t, n_times,
            writer_offset=writer_offset,
            keep_illumination_on=keep_illumination_on,
            illumination_kinds=illumination_kinds,
            turn_off_between_timepoints=turn_off_between_timepoints,
        )

        # Add step to set LED status to idle when done
        workflow_steps.append(WorkflowStep(
            step_id=step_id,
            name="Set LED status to idle",
            main_func=self.controller.set_led_status,
            main_params={"status": "idle"})
        )
        step_id += 1

        # Save experiment protocol to JSON exactly once, on the first timepoint.
        # The file name has no _t{NNNN} suffix so it is stable for the whole
        # experiment and is written only once regardless of n_times.
        if t == 0:
            protocol_data = {
                "experiment_name": exp_name,
                "experiment_mode": "normal",
                "directory": dir_path,
                "filename": m_file_name,
                "total_timepoints": n_times,
                "burst": burst,
                "tile_count": len(snake_tiles),
                "step_count": step_id,
                "snake_tiles": snake_tiles,
                "z_positions": z_positions,
                "illumination_sources": illumination_sources,
                "illumination_intensities": illumination_intensities,
                "illumination_kinds": illumination_kinds,
                "illumination_params": illumination_params,
                "exposures": exposures,
                "gains": gains,
                "camera": self.controller._cameraSnapshot()
                if hasattr(self.controller, "_cameraSnapshot") else None,
                "flat_field": kwargs.get('flat_field_info') or {"requested": False},
                "autofocus": {
                    "enabled": is_auto_focus,
                    "min": autofocus_min,
                    "max": autofocus_max,
                    "step_size": autofocus_step_size,
                    "channel": autofocus_illumination_channel,
                    "mode": autofocus_mode,
                    "software_method": autofocus_software_method,
                    "max_attempts": autofocus_max_attempts,
                    "target_focus_setpoint": autofocus_target_focus_setpoint,
                    "hc_initial_step": autofocus_hc_initial_step,
                    "hc_min_step": autofocus_hc_min_step,
                    "hc_step_reduction": autofocus_hc_step_reduction,
                    "hc_max_iterations": autofocus_hc_max_iterations,
                },
                "workflow_steps": [self._serialize_workflow_step(step) for step in workflow_steps]
            }
            # Protocol file path — no _t{NNNN} suffix
            protocol_file_path = os.path.join(dir_path, m_file_name)
            self.save_experiment_protocol(protocol_data, protocol_file_path, mode="normal")

        return {
            "status": "workflow_created",
            "mode": "normal",
            "workflow_steps": workflow_steps,
            "file_writers": file_writers,
            "step_count": step_id
        }

    def _serialize_workflow_step(self, step) -> Dict[str, Any]:
        """
        Serialize a WorkflowStep object to a dictionary for JSON export.

        Args:
            step: WorkflowStep object

        Returns:
            Dictionary representation of the workflow step
        """
        return {
            "step_id": step.step_id,
            "name": step.name,
            "main_func": step.main_func.__name__ if hasattr(step.main_func, '__name__') else str(step.main_func),
            "main_params": step.main_params,
            "pre_funcs": [f.__name__ if hasattr(f, '__name__') else str(f) for f in step.pre_funcs],
            "pre_params": step.pre_params,
            "post_funcs": [f.__name__ if hasattr(f, '__name__') else str(f) for f in step.post_funcs],
            "post_params": step.post_params,
            "max_retries": step.max_retries
        }

    def _setup_ome_writers(self,
                          snake_tiles: List[List[Dict]],
                          region_meta: Dict[str, Dict[str, Any]],
                          t: int,
                          exp_name: str,
                          dir_path: str,
                          m_file_name: str,
                          z_positions: List[float],
                          illumination_intensities: List[float],
                          isRGB: bool,
                          omero_connection_params: Optional[OMEROConnectionParams] = None,
                          shared_omero_key: Optional[str] = None,
                          n_times: int = 1,
                          illumination_kinds: Optional[List[str]] = None,
                          flat_fields: Optional[Dict[str, Any]] = None) -> List[OMEWriter]:
        """One OMEWriter per region (a well, a slide area, a single point).

        ``flat_fields`` (by light) correct the stitched image; see OMEWriter.
        """
        n_channels, channel_names = self.channel_layout(
            illumination_intensities, getattr(self.controller, "_illuminationSources", None), illumination_kinds)
        write_omero = omero_connection_params is not None and getattr(self.controller, "_ome_write_omero", False)
        file_writers = []
        for i, tiles in enumerate(snake_tiles):
            region_id = tiles[0]["region_id"]
            meta = region_meta.get(region_id, {})
            area_name = _sanitize_name(meta.get("areaName") or "")
            # Index prefix kept so index-based tooling still resolves the files.
            base = os.path.join(dir_path, f"{m_file_name}{i}_{t}_{exp_name}_{i}_{area_name}")
            grid_shape, grid_geometry = self.calculate_grid_parameters(tiles)
            # A config per writer: the writer edits it when the canvas is too large.
            writer_config = self.create_writer_config(
                write_tiff=self.controller._ome_write_tiff,
                write_zarr=self.controller._ome_write_zarr,
                write_stitched_tiff=self.controller._ome_write_stitched_tiff,
                write_tiff_single=False,
                write_individual_tiffs=self.controller._ome_write_individual_tiffs,
                write_omero=write_omero,
                pyramid=getattr(self.controller, "_ome_pyramid", False),
                min_period=0.1,
                # One writer per region per timepoint (the "_{t}_" in the file
                # name), so each holds a single timepoint. Allocating n_times
                # here filled one slot of n_times and multiplied the canvas size
                # by n_times, which also tripped the large-scan policy.
                n_time_points=1, n_z_planes=len(z_positions),
                z_step=(z_positions[-1] - z_positions[0]) / max(len(z_positions) - 1, 1),
                n_channels=n_channels, channel_names=channel_names,
            )
            file_writers.append(OMEWriter(
                file_paths=self.create_ome_file_paths(base, None),
                tile_shape=self.tile_shape(), grid_shape=grid_shape, grid_geometry=grid_geometry,
                config=writer_config, logger=self._logger, isRGB=isRGB,
                omero_connection_params=omero_connection_params, shared_omero_key=shared_omero_key,
                well_metadata=self.well_metadata(meta), image_name=area_name or None, region_id=region_id,
                tile_positions=[(tile["x"], tile["y"]) for tile in tiles],
                flat_fields=flat_fields,
            ))
        if t == 0:
            self.write_plate_sidecar(snake_tiles, region_meta, dir_path)
        return file_writers

    def _move_to_tile_step(self, name, step_id, m_point, focus_map_z):
        """The move to a tile: XY, or XY and the focus map's Z in one move.

        With a focus map every tile's Z changes by a few µm. Sent after the XY
        move it cost a blocking round trip of ~0.1 s per tile on the FRAME (20x,
        2026-11-28, 15 % of the tile time); moved together, Z travels during XY.
        """
        if focus_map_z is None:
            return WorkflowStep(
                name=name, step_id=step_id,
                main_func=self.controller.move_stage_xy,
                main_params={"posX": m_point["x"], "posY": m_point["y"], "relative": False},
            )
        settle_ms = getattr(self.controller, '_focus_map_settle_ms', 0)
        settle_s = settle_ms / 1000.0 if settle_ms > 0 else 0
        return WorkflowStep(
            name=f"{name}, Z {focus_map_z:.2f} µm", step_id=step_id,
            main_func=self.controller.move_stage_xyz,
            main_params={"posX": m_point["x"], "posY": m_point["y"], "posZ": focus_map_z},
            post_funcs=[self.controller.wait_time] if settle_s > 0 else None,
            post_params={"seconds": settle_s} if settle_s > 0 else None,
        )

    def _create_tile_workflow_steps(self,
                                  tiles: List[Dict],
                                  position_center_index: int,
                                  step_id: int,
                                  workflow_steps: List[WorkflowStep],
                                  z_positions: List[float],
                                  initial_z_position: float,
                                  illumination_sources: List[str],
                                  illumination_intensities: List[float],
                                  exposures: List[float],
                                  gains: List[float],
                                  t: int,
                                  is_auto_focus: bool,
                                  autofocus_min: float,
                                  autofocus_max: float,
                                  autofocus_step_size: float,
                                  autofocus_illumination_channel: str,
                                  autofocus_mode: str,
                                    autofocus_max_attempts: int,
                                    autofocus_target_focus_setpoint: float,
                                  n_times: int,
                                  t_pre_s: float = 0.09,
                                  t_post_s: float = 0.05,
                                  writer_offset: int = 0,
                                  keep_illumination_on: bool = False,
                                  autofocus_software_method: str = "scan",
                                  autofocus_hc_initial_step: float = 20.0,
                                  autofocus_hc_min_step: float = 1.0,
                                  autofocus_hc_step_reduction: float = 0.5,
                                  autofocus_hc_max_iterations: int = 50,
                                  illumination_kinds: Optional[List[str]] = None,
                                  illumination_params: Optional[Dict[str, Dict[str, Any]]] = None,
                                  autofocus_every_n_fovs: int = 1,
                                  autofocus_period_rounds: int = 1,
                                  autofocus_apply_global_offset: bool = True,
                                  burst: Optional[Dict[str, Any]] = None) -> int:
        """
        Create workflow steps for a single tile.

        Args:
            tiles: List of points in the tile
            position_center_index: Index of the tile
            step_id: Current step ID
            workflow_steps: List to append workflow steps to
            z_positions: List of Z positions
            illumination_sources: List of illumination source names
            illumination_intensities: List of illumination values
            exposures: List of exposure times
            gains: List of gain values
            t: Time index
            is_auto_focus: Whether autofocus is enabled
            autofocus_min: Minimum autofocus position
            autofocus_max: Maximum autofocus position
            autofocus_step_size: Autofocus step size
            autofocus_illumination_channel: Selected illumination channel for autofocus
            autofocus_mode: Autofocus mode ('hardware' or 'software')
            autofocus_max_attempts,
            autofocus_target_focus_setpoint,


        Returns:
            Updated step ID
        """
        # Get scan range information
        min_x, max_x, min_y, max_y, _, _ = self.compute_scan_ranges([tiles])
        m_pixel_size = self.controller.detectorPixelSize[-1] if hasattr(self.controller, 'detectorPixelSize') else 1.0

        # Name the region and the map it will use, so "which map was this run
        # on?" is answerable from the log alone.
        region_id = tiles[0]["region_id"] if tiles else "?"
        if getattr(self.controller, "_focus_map_active", False):
            region_map = self.controller.focus_map_manager.get(region_id)
            map_desc = (
                f"focus map [{region_id}] ({region_map.n_points} pts, "
                f"fitted={region_map.is_fitted})"
                if region_map is not None
                else "no focus map for this region — falling back to per-point Z"
            )
        else:
            map_desc = "focus map inactive"
        self._logger.info(
            f"Region [{region_id}]: {len(tiles)} position(s), {map_desc}"
        )

        # Iterate over positions in the tile
        for m_index, m_point in enumerate(tiles):
            try:
                name = f"Move to point {m_point['iterator']}"
            except Exception:
                name = f"Move to point {m_point['x']}, {m_point['y']}"

            # Per-point Z base: the point's own Z, else the initial Z captured
            # at experiment start. Z is homogeneous across a region, so a
            # present Z is always deliberate (including 0.0). The Tiling
            # "override per-group Z" toggle is applied on the frontend.
            point_z_origin = m_point.get("z")
            if point_z_origin is None:
                point_z_origin = initial_z_position

            # Focus map Z lookup for this tile's XY.
            # Gate on `_focus_map_active` (set per-experiment from
            # focusMap.enabled + apply_during_scan) so a map left over in the
            # manager from a PREVIOUS run is never silently re-applied to an
            # experiment that did not request focus mapping – e.g. after the
            # user cleared the focus map.  Also require fitted maps to exist.
            focus_map_z = None
            if getattr(self.controller, "_focus_map_active", False) and self.controller.focus_map_manager.get_all():
                # The region's own map, by the one identifier a region has.
                # Guessing the id (the old `or` chain) fell through to the
                # server-global "manual" map, which outlives the sample — the
                # out-of-focus scan. A missing key is a bug: let it raise.
                focus_map_group_id = m_point["region_id"]
                focus_map_z = self.controller.apply_focus_map_z(
                    x=m_point["x"], y=m_point["y"], group_id=focus_map_group_id
                )
                if focus_map_z is None and not getattr(self.controller, '_focus_map_fit_by_region', True):
                    # A single global surface was requested for the whole run.
                    focus_map_z = self.controller.apply_focus_map_z(
                        x=m_point["x"], y=m_point["y"], group_id="global"
                    )

            # -------------------------------------------------------------------
            # SINGLE SOURCE OF TRUTH for Z positions.
            # z_positions are PURE RELATIVE OFFSETS sent by the frontend (e.g.
            # [-10, -8, ..., 10] for a Z-stack, or [0.0] for single Z).
            # base_z is the absolute reference for this tile:
            #   1. focus_map_z  – interpolated surface (highest priority)
            #   2. point_z_origin – per-scan-area Z from the frontend
            #   3. initial_z_position – global Z measured at experiment start
            # effective_z_positions = [base_z + offset for offset in z_positions]
            # -------------------------------------------------------------------
            base_z = focus_map_z if focus_map_z is not None else point_z_origin
            effective_z_positions = [base_z + offset for offset in z_positions]

            # Move to the tile: XY, and the focus map's Z in the same move.
            workflow_steps.append(self._move_to_tile_step(name, step_id, m_point, focus_map_z))
            step_id += 1

            # Autofocus scheduling has two independent axes: every Nth round
            # (skipped rounds reuse the last offset) and every Nth FOV within
            # the round, counted across all regions.
            af_period = max(1, int(autofocus_period_rounds or 1))
            af_round_active = is_auto_focus and (t % af_period == 0)
            do_autofocus = af_round_active and (
                self._af_fov_count % max(1, int(autofocus_every_n_fovs)) == 0
            )
            self._af_fov_count += 1
            if do_autofocus:
                # When apply_global_offset is set, a post-func captures the
                # measured focus Z and stores (measured - base_z) as the shared
                # runtime offset that every capture Z-move adds on top of its
                # base Z (see controller.update_af_offset / move_stage_z). This
                # is what makes the autofocus result actually reach the images
                # instead of being overwritten by the next absolute Z-move.
                af_post_funcs = None
                af_post_params = None
                if autofocus_apply_global_offset:
                    af_post_funcs = [self.controller.update_af_offset]
                    af_post_params = {
                        "expected_z": base_z,
                        "apply_global_offset": True,
                        "region_id": region_id,
                    }
                workflow_steps.append(WorkflowStep(
                    name="Autofocus",
                    step_id=step_id,
                    main_func=self.controller.autofocus,
                    main_params={
                        "minZ": autofocus_min,
                        "maxZ": autofocus_max,
                        "stepSize": autofocus_step_size,
                        # autofocus() prefers af_range/af_resolution over
                        # minZ/maxZ/stepSize, and their defaults (±100 µm,
                        # 10 µm) used to win here. Same translation as
                        # ParameterValue.autofocus_kwargs().
                        "af_range": getattr(self, "_af_kwargs", {}).get("af_range")
                        or abs(autofocus_max - autofocus_min) / 2.0 or 100.0,
                        "af_resolution": getattr(self, "_af_kwargs", {}).get("af_resolution")
                        or autofocus_step_size or 10.0,
                        **{k: v for k, v in getattr(self, "_af_kwargs", {}).items()
                           if k in ("af_two_stage", "af_algorithm", "af_cropsize", "af_static_offset")},
                        "illuminationChannel": autofocus_illumination_channel,
                        "max_attempts": autofocus_max_attempts,
                        "target_focus_setpoint": autofocus_target_focus_setpoint,
                        "mode": autofocus_mode,
                        "af_software_method": autofocus_software_method,
                        "af_hc_initial_step": autofocus_hc_initial_step,
                        "af_hc_min_step": autofocus_hc_min_step,
                        "af_hc_step_reduction": autofocus_hc_step_reduction,
                        "af_hc_max_iterations": autofocus_hc_max_iterations,
                    },
                    post_funcs=af_post_funcs,
                    post_params=af_post_params,
                ))
                step_id += 1

            # Iterate over Z planes.
            # z_positions are pure relative offsets; effective_z_positions = base_z + offset.
            # For multi-plane Z-stacks, add a Z-move step for every plane.
            # For single Z (z_positions = [0.0]), add one Z-move to base_z so the
            # stage is always at the correct absolute Z before capture, even after
            # a prior tile's focus-map or autofocus moved it elsewhere.
            is_z_stack = len(effective_z_positions) > 1
            for index_z, i_z in enumerate(effective_z_positions):
                # Move Z for every plane in a Z-stack, or once for single-Z.
                # The settle wait is attached as a POST-func so it runs AFTER
                # the stage stops — damping vibration before exposure. This is
                # unconditional (independent of illumination mode), which fixes
                # the keepIlluminationOn case where the per-frame illumination
                # settle (its own post-wait below) is skipped and there would
                # otherwise be no post-move settle at all. af_region_id adds
                # THIS region's autofocus Z offset, so no neighbouring region's
                # offset can leak into it.
                if is_z_stack or index_z == 0:
                    workflow_steps.append(WorkflowStep(
                        name=f"Move to Z {'plane ' + str(index_z) if is_z_stack else 'base position'} ({i_z:.1f} µm)",
                        step_id=step_id,
                        main_func=self.controller.move_stage_z,
                        main_params={"posZ": i_z, "relative": False, "af_region_id": region_id},
                        post_funcs=[self.controller.wait_time],
                        post_params={"seconds": t_pre_s},
                    ))
                    step_id += 1

                # Iterate over illumination sources.
                # effective_channel_index walks the OME channel axis: each
                # active normal/ring source consumes one slot, an active DPC
                # source consumes four (one per direction). This must match
                # the n_channels computed in _setup_ome_writers, otherwise
                # DPC sub-frames overwrite each other in the Zarr store.
                effective_channel_index = 0
                _params = illumination_params or {}
                # Build local name→kind map for this loop.  Looking up by name
                # rather than parallel-index protects against any upstream
                # filtering that drops one array but not the other.
                _local_kind_by_name = {
                    n: k for n, k in zip(illumination_sources or [], illumination_kinds or [])
                }
                for illu_index, illu_source in enumerate(illumination_sources):
                    illu_intensity = illumination_intensities[illu_index] if illu_index < len(illumination_intensities) else 0
                    illu_kind = _local_kind_by_name.get(illu_source, "default")
                    if illu_intensity <= 0:
                        continue

                    # Apply per-channel Z offset for chromatic shift compensation.
                    # i_z is already the absolute Z position; add the channel offset on top.
                    if focus_map_z is not None:
                        channel_offset_z = 0.0
                        _fm_cfg = getattr(self.controller, '_focus_map_config', None)
                        if _fm_cfg and _fm_cfg.channel_offsets:
                            channel_offset_z = _fm_cfg.channel_offsets.get(illu_source, 0.0)
                        if channel_offset_z != 0.0:
                            adjusted_z = i_z + channel_offset_z
                            workflow_steps.append(WorkflowStep(
                                name=f"Channel Z offset ({illu_source}: {channel_offset_z:+.1f} µm)",
                                step_id=step_id,
                                main_func=self.controller.move_stage_z,
                                main_params={"posZ": adjusted_z, "relative": False, "af_region_id": region_id},
                                post_funcs=[self.controller.wait_time],
                                post_params={"seconds": t_pre_s},
                            ))
                            step_id += 1

                    # Per-channel exposure/gain (shared across DPC sub-frames).
                    exposure_time = exposures[illu_index] if illu_index < len(exposures) else exposures[0]
                    gain = gains[illu_index] if illu_index < len(gains) else gains[0]

                    writer_index = writer_offset + position_center_index

                    if illu_kind == "default":
                        # ---- Conventional laser/LED channel: legacy behaviour ----
                        # Turn on illumination - use tPre as settle time after activation.
                        # Skip per-frame toggle when keep_illumination_on; light is already on.
                        if not keep_illumination_on:
                            workflow_steps.append(WorkflowStep(
                                name="Turn on illumination",
                                step_id=step_id,
                                main_func=self.controller.set_laser_power,
                                main_params={"power": illu_intensity, "channel": illu_source},
                                post_funcs=[self.controller.wait_time],
                                post_params={"seconds": t_pre_s},
                            ))
                            step_id += 1

                        workflow_steps.append(WorkflowStep(
                            name="Acquire burst",
                            step_id=step_id,
                            main_func=self.controller.dummy_main_func,
                            main_params={},
                            pre_funcs=[self.controller.set_exposure_time_gain],
                            pre_params={"exposure_time": exposure_time, "gain": gain},
                            post_funcs=[self.controller.record_burst],
                            post_params={**burst, "channel": illu_source,
                                         "intensity": illu_intensity, "step_id": step_id},
                        ) if burst else WorkflowStep(
                            name="Acquire frame",
                            step_id=step_id,
                            main_func=self.controller.acquire_frame,
                            main_params={"channel": "Mono"},
                            post_funcs=[self.controller.save_frame_ome],
                            pre_funcs=[self.controller.set_exposure_time_gain],
                            pre_params={"exposure_time": exposure_time, "gain": gain},
                            post_params={
                                "posX": m_point["x"],
                                "posY": m_point["y"],
                                "posZ": i_z,
                                "iX": m_point["iX"],
                                "iY": m_point["iY"],
                                "pixel_size": m_pixel_size,
                                "minX": min_x, "minY": min_y, "maxX": max_x, "maxY": max_y,
                                "channel": illu_source,
                                "time_index": t,
                                "tile_index": m_index,
                                "position_center_index": writer_index,
                                "runningNumber": step_id,
                                "iterator": m_point.get("iterator", m_index),
                                "illuminationChannel": illu_source,
                                "illuminationValue": illu_intensity,
                                "z_index": index_z,
                                "channel_index": effective_channel_index,
                            },
                        ))
                        step_id += 1
                        effective_channel_index += 1

                        # Turn off illumination only if multiple sources (for switching between them).
                        if not keep_illumination_on:
                            workflow_steps.append(WorkflowStep(
                                name="Turn off illumination",
                                step_id=step_id,
                                main_func=self.controller.set_laser_power,
                                main_params={"power": 0, "channel": illu_source},
                            ))
                            step_id += 1

                    elif illu_kind == "ring":
                        # ---- LED-matrix ring channel: one frame at given radius ----
                        ring_params = _params.get(illu_source, {}) or {}
                        radius = int(ring_params.get("radius", 8))
                        r_int = int(ring_params.get("intensityR", illu_intensity))
                        g_int = int(ring_params.get("intensityG", illu_intensity))
                        b_int = int(ring_params.get("intensityB", illu_intensity))
                        ring_channel_name = ring_params.get("channelName") or "Ring"

                        workflow_steps.append(WorkflowStep(
                            name=f"LED matrix ring r={radius}",
                            step_id=step_id,
                            main_func=self.controller.set_led_matrix_pattern,
                            main_params={
                                "kind": "ring",
                                "radius": radius,
                                "intensity_r": r_int,
                                "intensity_g": g_int,
                                "intensity_b": b_int,
                                "settle_s": t_pre_s,
                            },
                        ))
                        step_id += 1

                        workflow_steps.append(WorkflowStep(
                            name=f"Acquire frame ({ring_channel_name})",
                            step_id=step_id,
                            main_func=self.controller.acquire_frame,
                            main_params={"channel": "Mono"},
                            post_funcs=[self.controller.save_frame_ome],
                            pre_funcs=[self.controller.set_exposure_time_gain],
                            pre_params={"exposure_time": exposure_time, "gain": gain},
                            post_params={
                                "posX": m_point["x"],
                                "posY": m_point["y"],
                                "posZ": i_z,
                                "iX": m_point["iX"],
                                "iY": m_point["iY"],
                                "pixel_size": m_pixel_size,
                                "minX": min_x, "minY": min_y, "maxX": max_x, "maxY": max_y,
                                "channel": ring_channel_name,
                                "time_index": t,
                                "tile_index": m_index,
                                "position_center_index": writer_index,
                                "runningNumber": step_id,
                                "iterator": m_point.get("iterator", m_index),
                                "illuminationChannel": ring_channel_name,
                                "illuminationValue": max(r_int, g_int, b_int),
                                "illuminationPattern": "ring",
                                "illuminationRadius": radius,
                                "illuminationRGB": (r_int, g_int, b_int),
                                "z_index": index_z,
                                "channel_index": effective_channel_index,
                            },
                        ))
                        step_id += 1
                        effective_channel_index += 1

                        # Always turn the LED matrix off after the snap so the
                        # next step starts dark.  No "keep_illumination_on" for
                        # synthetic channels — patterns must switch per frame.
                        workflow_steps.append(WorkflowStep(
                            name="LED matrix off",
                            step_id=step_id,
                            main_func=self.controller.set_led_matrix_pattern,
                            main_params={"kind": "off"},
                        ))
                        step_id += 1

                    elif illu_kind == "dpc":
                        # ---- LED-matrix DPC channel: 4 frames, one per direction ----
                        dpc_params = _params.get(illu_source, {}) or {}
                        # DPC's documented gotcha: lower RGB values beat with
                        # the rolling shutter, so default to full 255 across
                        # whichever colour the user picked.
                        r_int = int(dpc_params.get("intensityR", 0))
                        g_int = int(dpc_params.get("intensityG", illu_intensity))
                        b_int = int(dpc_params.get("intensityB", 0))

                        for direction in DPC_SUB_DIRS:
                            sub_channel_name = f"DPC_{direction}"

                            workflow_steps.append(WorkflowStep(
                                name=f"LED matrix halves: {direction}",
                                step_id=step_id,
                                main_func=self.controller.set_led_matrix_pattern,
                                main_params={
                                    "kind": "halves",
                                    "direction": direction,
                                    "intensity_r": r_int,
                                    "intensity_g": g_int,
                                    "intensity_b": b_int,
                                    "settle_s": t_pre_s,
                                },
                            ))
                            step_id += 1

                            workflow_steps.append(WorkflowStep(
                                name=f"Acquire frame ({sub_channel_name})",
                                step_id=step_id,
                                main_func=self.controller.acquire_frame,
                                main_params={"channel": "Mono"},
                                post_funcs=[self.controller.save_frame_ome],
                                pre_funcs=[self.controller.set_exposure_time_gain],
                                pre_params={"exposure_time": exposure_time, "gain": gain},
                                post_params={
                                    "posX": m_point["x"],
                                    "posY": m_point["y"],
                                    "posZ": i_z,
                                    "iX": m_point["iX"],
                                    "iY": m_point["iY"],
                                    "pixel_size": m_pixel_size,
                                    "minX": min_x, "minY": min_y, "maxX": max_x, "maxY": max_y,
                                    "channel": sub_channel_name,
                                    "time_index": t,
                                    "tile_index": m_index,
                                    "position_center_index": writer_index,
                                    "runningNumber": step_id,
                                    "iterator": m_point.get("iterator", m_index),
                                    "illuminationChannel": sub_channel_name,
                                    "illuminationValue": max(r_int, g_int, b_int),
                                    "illuminationPattern": "dpc",
                                    "illuminationDirection": direction,
                                    "illuminationRGB": (r_int, g_int, b_int),
                                    "z_index": index_z,
                                    "channel_index": effective_channel_index,
                                },
                            ))
                            step_id += 1
                            effective_channel_index += 1

                        workflow_steps.append(WorkflowStep(
                            name="LED matrix off",
                            step_id=step_id,
                            main_func=self.controller.set_led_matrix_pattern,
                            main_params={"kind": "off"},
                        ))
                        step_id += 1

                    else:
                        # Unknown kind — log + skip rather than fail the whole run.
                        self._logger.warning(
                            f"Unknown illumination kind '{illu_kind}' for source "
                            f"'{illu_source}'; skipping this channel."
                        )

            # After a Z-stack, return to base_z so the next tile starts from a
            # known Z reference (important for timelapse repeatability).
            if is_z_stack:
                workflow_steps.append(WorkflowStep(
                    name=f"Return to base Z after Z-stack ({base_z:.1f} µm)",
                    step_id=step_id,
                    main_func=self.controller.move_stage_z,
                    main_params={"posZ": base_z, "relative": False},
                    pre_funcs=[self.controller.wait_time],
                    pre_params={"seconds": t_pre_s},
                ))
                step_id += 1



        # Hand this area's writer to the background writer: it exports the
        # stitched image once the area's queued frames are written, while the
        # next area is imaged. Each timepoint has its own writers, addressed in
        # the flat list via writer_offset.
        if burst:
            return step_id
        actual_writer_index = writer_offset + position_center_index
        workflow_steps.append(WorkflowStep(
            name=f"Queue area {position_center_index} for the stitched-image writer (timepoint {t})",
            step_id=step_id,
            main_func=self.controller.dummy_main_func,
            main_params={},
            post_funcs=[self.controller.schedule_tile_ome_writer],
            post_params={"tile_index": actual_writer_index},
        ))
        step_id += 1

        return step_id

    def _add_finalization_steps(self,
                              workflow_steps: List[WorkflowStep],
                              step_id: int,
                              snake_tiles: List[List[Dict]], # TODO: not needed
                              illumination_sources: List[str],
                              illumination_intensities: List[float],
                              t_period: float,
                              t: int, n_times: int,
                              writer_offset: int = 0,
                              keep_illumination_on: bool = False,
                              illumination_kinds: Optional[List[str]] = None,
                              turn_off_between_timepoints: bool = True) -> int:
        """
        Add finalization workflow steps.

        Args:
            workflow_steps: List to append workflow steps to
            step_id: Current step ID
            snake_tiles: List of tiles (for context)
            illumination_sources: List of illumination source names
            illumination_intensities: List of illumination values
            t_period: Time period to wait
            t: Current time point index

        Returns:
            Updated step ID
        """
        # The areas' stitched images are written in the background (see
        # _create_tile_workflow_steps); the run waits for them in its very last
        # step, after the light is off and the stage is back.
        is_last_timepoint = (t == n_times - 1)

        # Turn off all illuminations.
        # When keep_illumination_on is active, the light normally stays on
        # between timepoints for speed and is only turned off on the very last
        # timepoint. For timelapse we also turn it off between rounds (during
        # the tPeriod wait) when turn_off_between_timepoints is set, so the
        # sample is not continuously exposed. This is safe because
        # execute_experiment re-emits the "Turn on illumination (continuous)"
        # step at the start of every timepoint, re-enabling it next round.
        should_turn_off = (
            (not keep_illumination_on)
            or is_last_timepoint
            or turn_off_between_timepoints
        )
        if should_turn_off:
            # Name-based kind lookup (parallel-array indexing was historically
            # brittle here when passthrough mode collapsed illumination_sources).
            _local_kind_by_name = {
                n: k for n, k in zip(illumination_sources or [], illumination_kinds or [])
            }
            _has_synthetic = False
            for illu_index, illu_source in enumerate(illumination_sources):
                illu_intensity = illumination_intensities[illu_index] if illu_index < len(illumination_intensities) else 0
                illu_kind = _local_kind_by_name.get(illu_source, "default")
                if illu_intensity <= 0:
                    continue

                if illu_kind == "default":
                    workflow_steps.append(WorkflowStep(
                        name="Turn off illumination",
                        step_id=step_id,
                        main_func=self.controller.set_laser_power,
                        main_params={"power": 0, "channel": illu_source},
                    ))
                    step_id += 1
                else:
                    # ring / dpc share the LED matrix; one off-call covers all.
                    _has_synthetic = True

            if _has_synthetic:
                workflow_steps.append(WorkflowStep(
                    name="LED matrix off (finalization)",
                    step_id=step_id,
                    main_func=self.controller.set_led_matrix_pattern,
                    main_params={"kind": "off"},
                ))
                step_id += 1

        # Wait for the next timepoint. Not after the last one: there is no next
        # round, and waiting would hold the run open for one extra period.
        if n_times > 1 and not is_last_timepoint:
            workflow_steps.append(WorkflowStep(
                name=f"Calculate and wait for proper time period (timepoint {t})",
                step_id=step_id,
                main_func=self.controller.dummy_main_func,
                main_params={},
                pre_funcs=[self.controller.wait_for_next_timepoint],
                pre_params={"timepoint": t, "t_period": t_period}
            ))
            step_id += 1

        # On the very last timepoint, optionally return the stage to the
        # pre-scan XYZ position.  Gated on the "Return to origin" Tiling toggle
        # (default off → the stage stays at the last acquired tile).  When on,
        # restore the full XYZ (including Z) the microscope was at before the
        # scan started.
        if is_last_timepoint and getattr(self.controller, "_return_to_origin", False):
            workflow_steps.append(WorkflowStep(
                name="Return to initial XYZ position",
                step_id=step_id,
                main_func=self.controller.return_to_initial_position,
                main_params={"include_z_position": True},
            ))
            step_id += 1

        # No last step that waits for the stitched images: every area was handed
        # to the background writer above, and the run's cleanup thread finalizes
        # what is left (ExperimentController._run_normal_mode). The run ends when
        # imaging ends; the writer goes on, and the next run may start (a 20x scan
        # of 315 fields waited 233 s for its OME-TIFF on the SD card, 2026-12-22).
        return step_id
