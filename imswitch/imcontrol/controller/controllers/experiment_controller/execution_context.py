"""
Runtime execution context for the wellplate experiment dispatch.

``ExecutionContext`` collects the values that ``startWellplateExperiment``
computes once at the start of a run (snake tiles, Z offsets, resolved
illumination lists, output paths, initial stage position, …) and passes
them as a single object to :class:`ExperimentNormalMode` /
:class:`ExperimentPerformanceMode`, instead of a 30-keyword call site.

The original keyword-argument interface of ``execute_experiment`` is
preserved – callers may still pass kwargs directly – but the ``Experiment``
pydantic model is the source of truth for everything that lives on
``mExperiment.parameterValue``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .models import Experiment


@dataclass
class ExecutionContext:
    """Runtime values needed by ``execute_experiment``.

    Anything that can be derived from ``self.experiment.parameterValue``
    is intentionally **not** duplicated here – the execution-mode classes
    read directly from the model so the contract stays single-source.
    """

    experiment: Experiment

    # Acquisition plan
    snake_tiles: List[List[Dict[str, Any]]]
    z_positions: List[float]                  # relative offsets (µm) from each tile's base Z

    # Resolved illumination/exposure/gain lists (lengths match each other).
    # These may be mutated by passthrough-mode handling on the controller,
    # so they are stored here after that resolution step.
    illumination_sources: List[str]
    illumination_intensities: List[float]
    exposures: List[float]
    gains: List[float]

    # Output destination
    exp_name: str
    dir_path: str
    file_name: str

    # Stage position captured once at run start
    initial_xyz: Dict[str, float]             # {"X": …, "Y": …, "Z": …}

    # Behavior toggles resolved before dispatch
    keep_illumination_on: bool
    is_rgb: bool

    # Per-iteration time index (mutated inside the time-lapse loop).
    timepoint_index: int = 0

    # Per-source "kind" tag (parallel to illumination_sources).  Drives
    # workflow branching: "default" → normal laser path; "ring" → LED-matrix
    # ring snap; "dpc" → 4-direction half-illumination expansion.  Empty list
    # is treated as all-default for backward compatibility.
    illumination_kinds: List[str] = field(default_factory=list)
    # Kind-specific params keyed by channel name (e.g. radius, RGB).
    illumination_params: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    # Per-region metadata (well / labware / condition / area name+type), keyed
    # by region_id. Carried once per region — see build_scan_regions.
    region_meta: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    # Flat-field references by light (FlatFieldMixin._prepareRunFlatFields),
    # applied to the stitched image, and what the protocol says about them.
    flat_fields: Dict[str, Any] = field(default_factory=dict)
    flat_field_info: Dict[str, Any] = field(default_factory=dict)
    # No light set in the experiment: the operator lit the sample by hand,
    # and the run must not switch any light (the sentinel power is 1).
    illumination_passthrough: bool = False
    # scan_plan.burst_limits: one gapless recording instead of time points.
    burst: Optional[Dict[str, Any]] = None

    @property
    def initial_z_position(self) -> float:
        return self.initial_xyz.get("Z", 0.0)

    @property
    def n_times(self) -> int:
        return 1 if self.burst else self.experiment.parameterValue.numberOfImages

    @property
    def t_period(self) -> float:
        return self.experiment.parameterValue.timeLapsePeriod

    # ------------------------------------------------------------------
    # Translation helpers
    # ------------------------------------------------------------------
    def to_kwargs(self) -> Dict[str, Any]:
        """Flatten the context to the legacy kwargs ``execute_experiment`` understands.

        Kept so the existing kwargs-driven body of the execution-mode
        classes does not need to be rewritten in lock-step with the
        controller refactor.  All values come from either ``self`` or the
        ``ParameterValue`` on the wrapped experiment – there is no
        independent state.
        """
        p = self.experiment.parameterValue
        return {
            "snake_tiles": self.snake_tiles,
            "region_meta": self.region_meta,
            "flat_fields": self.flat_fields,
            "flat_field_info": self.flat_field_info,
            "illumination_intensities": self.illumination_intensities,
            "illumination_sources": self.illumination_sources,
            "illumination_kinds": self.illumination_kinds,
            "illumination_params": self.illumination_params,
            "z_positions": self.z_positions,
            "initial_z_position": self.initial_z_position,
            "exposures": self.exposures,
            "gains": self.gains,
            "exp_name": self.exp_name,
            "dir_path": self.dir_path,
            "m_file_name": self.file_name,
            "t": self.timepoint_index,
            "n_times": self.n_times,
            "burst": self.burst,
            "is_auto_focus": p.autoFocus,
            "autofocus_min": p.autoFocusMin,
            "autofocus_max": p.autoFocusMax,
            "autofocus_step_size": p.autoFocusStepSize,
            # the panel's search with its plane cap and two-stage (one place: autofocus_kwargs)
            "autofocus_kwargs": p.autofocus_kwargs(),
            "autofocus_illumination_channel": p.autoFocusIlluminationChannel or "",
            "autofocus_mode": p.autoFocusMode,
            "autofocus_software_method": p.autoFocusSoftwareMethod,
            "autofocus_hc_initial_step": p.autoFocusHillClimbingInitialStep,
            "autofocus_hc_min_step": p.autoFocusHillClimbingMinStep,
            "autofocus_hc_step_reduction": p.autoFocusHillClimbingStepReduction,
            "autofocus_hc_max_iterations": p.autoFocusHillClimbingMaxIterations,
            "autofocus_target_focus_setpoint": p.autofocus_target_focus_setpoint,
            "autofocus_max_attempts": p.autofocus_max_attempts,
            "autofocus_every_n_fovs": p.autoFocusEveryNFovs,
            "autofocus_period_rounds": p.autoFocusPeriodRounds,
            "autofocus_apply_global_offset": p.autoFocusApplyGlobalOffset,
            "t_period": self.t_period,
            "isRGB": self.is_rgb,
            "t_pre_s": p.performance_t_pre_s,
            "t_post_s": p.performance_t_post_s,
            "keep_illumination_on": self.keep_illumination_on,
            "illumination_passthrough": self.illumination_passthrough,
            "turn_off_between_timepoints": p.turnOffIlluminationBetweenTimepoints,
        }

    def performance_experiment_params(self) -> Dict[str, Any]:
        """Build the legacy ``experiment_params`` dict for performance mode."""
        return {
            "mExperiment": self.experiment,
            "tPeriod": self.t_period,
            "nTimes": self.n_times,
            # The run's one and only output folder, created by
            # startWellplateExperiment. Performance mode used to mint a second
            # one of its own (with its own timestamp, so they never collided —
            # they just both existed).
            "dirPath": self.dir_path,
            "mFileName": self.file_name,
            "region_meta": self.region_meta,
            "exposures": self.exposures,
            "z_positions": self.z_positions,
            # Aligned with illumination_intensities: needed to map each
            # intensity onto its laser's firmware channel_index by name.
            "illumination_sources": self.illumination_sources,
        }


__all__ = ["ExecutionContext"]
