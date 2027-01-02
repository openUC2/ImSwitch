"""
Pydantic data models for the ExperimentController.

These models define the JSON contract used by the React frontend (see
``frontend/src/backendapi/apiExperimentController*.js``) and are exported
back from :mod:`ExperimentController` for backwards compatibility with
``from imswitch.imcontrol.controller.controllers.ExperimentController
import Experiment`` style imports.
"""

from datetime import datetime
from typing import Any, ClassVar, Dict, List, Literal, Optional, Tuple, Union

from pydantic import BaseModel, Field

# Pydantic v1/v2 compatibility for field-level validators.
try:  # pragma: no cover - exercised by version of pydantic installed
    from pydantic import field_validator  # pydantic >= 2
    _PYDANTIC_V2 = True
except ImportError:  # pragma: no cover
    from pydantic import validator as _v1_validator  # pydantic 1.x
    _PYDANTIC_V2 = False

    def field_validator(*fields, mode: str = "after"):  # type: ignore[no-redef]
        """Minimal shim mapping v2 ``field_validator`` to v1 ``validator``."""
        return _v1_validator(*fields, pre=(mode == "before"), allow_reuse=True)


# ---------------------------------------------------------------------------
# Literal aliases for fields that previously accepted any string.  Pydantic
# rejects unknown values with a 422 at the API boundary, giving the React
# client a clear error instead of silent misbehavior downstream.
# ---------------------------------------------------------------------------
KeepIlluminationMode = Literal["auto", "on", "off"]
AutoFocusMode = Literal["software", "hardware"]
AutoFocusSoftwareMethod = Literal["scan", "hillClimbing"]
# Autofocus scheduling scope within a (qualifying) timelapse round:
# - "everyPosition"     : run autofocus at every XY tile (per-position focus).
# - "firstPositionOnly" : run autofocus once, at the first tile of the round,
#                         and apply the measured focus as a global Z offset to
#                         all positions of that round (assumes drift is global,
#                         e.g. thermal — cheaper and less photobleaching).
TriggerMode = Literal["hardware", "software"]
FocusFitMethod = Literal["spline", "rbf", "constant"]
FocusAlgorithm = Literal["LAPE", "GLVA", "JPEG"]
ScanPattern = Literal["raster", "snake"]
# Channel "kind" tag carried alongside the channel name in illuSources.
# - "default" : conventional laser/LED illumination (existing behaviour).
# - "ring"    : LED-matrix synthetic channel — a single frame illuminated
#               by a ring of LEDs at a given radius with RGB intensities.
# - "dpc"     : LED-matrix synthetic channel — at each XY position the
#               workflow captures four frames (top/bottom/left/right half
#               illumination) saved as four DPC_<dir> channels.
IlluminationKind = Literal["default", "ring", "dpc"]


# ---------------------------------------------------------------------------
# Focus map request models
# ---------------------------------------------------------------------------
class FocusMapFromPointsRequest(BaseModel):
    """Request body for ``computeFocusMapFromPoints`` endpoint."""
    points: List[Dict[str, float]]
    group_id: str = "manual"
    group_name: str = "Manual Points"
    method: FocusFitMethod = "rbf"
    smoothing_factor: float = 0.1
    z_offset: float = 0.0
    clamp_enabled: bool = False
    z_min: float = 0.0
    z_max: float = 0.0


# ---------------------------------------------------------------------------
# Point / scan-area models
# ---------------------------------------------------------------------------
class PlatePlacementRequest(BaseModel):
    """Wells measured on the stage, to place a plate type (setPlatePlacement). Stage µm."""
    load_name: str
    wells: Dict[str, List[float]] = Field(
        default_factory=dict, description="Well centres the stage was centred over: {'A1': [x, y]}")
    rim_well: Optional[str] = Field(
        None, description="Well whose rim the rim_points lie on (its centre is fitted)")
    rim_points: List[List[float]] = Field(
        default_factory=list, description="Three stage positions on that well's rim, [[x, y], ...]")


class NeighborPoint(BaseModel):
    x: float
    y: float
    z: Optional[float] = None
    iX: int
    iY: int


class Point(BaseModel):
    id: Optional[str] = None  # Allow string IDs from frontend
    name: str
    x: float
    y: float
    z: Optional[float] = None  # Per-point Z origin for Z-stacking/autofocus
    iX: int = 0
    iY: int = 0
    neighborPointList: List[NeighborPoint] = Field(default_factory=list)
    wellId: Optional[str] = None
    areaType: Optional[str] = None  # well, free_scan, etc.
    # Opentrons-style labware identification (all optional for back-compat)
    wellRow: Optional[str] = None
    wellColumn: Optional[int] = None
    labwareLoadName: Optional[str] = None
    conditionLabel: Optional[str] = None  # free-text per-well condition tag


class ScanPosition(BaseModel):
    """Single position in a scan area."""
    index: int
    x: float
    y: float
    z: Optional[float] = None  # Per-position Z origin
    iX: int
    iY: int


class ScanBounds(BaseModel):
    """Bounding box for a scan area."""
    minX: float
    maxX: float
    minY: float
    maxY: float
    width: float
    height: float


class CenterPosition(BaseModel):
    """Center position of a scan area."""
    x: float
    y: float
    z: Optional[float] = None


class ScanArea(BaseModel):
    """Pre-calculated scan area with ordered positions."""
    areaId: str
    areaName: str
    areaType: str = "free_scan"
    wellId: Optional[str] = None
    # Opentrons-style labware identification (all optional for back-compat)
    wellRow: Optional[str] = None
    wellColumn: Optional[int] = None
    labwareLoadName: Optional[str] = None
    conditionLabel: Optional[str] = None
    centerPosition: CenterPosition
    bounds: ScanBounds
    scanPattern: ScanPattern = "raster"
    positions: List[ScanPosition]


class ScanMetadata(BaseModel):
    """Metadata for the entire scan."""
    totalPositions: int
    fovX: float
    fovY: float
    overlapWidth: float = 0.0
    overlapHeight: float = 0.0
    scanPattern: ScanPattern = "raster"


# ---------------------------------------------------------------------------
# Synthetic (LED-matrix) illumination channels
# ---------------------------------------------------------------------------
SyntheticKind = Literal["ring", "dpc"]


class SyntheticChannel(BaseModel):
    """A synthetic LED-matrix illumination channel (ring or DPC).

    These are kept in a **separate list** from the conventional ``illumination``
    sources, both in the hardware-capabilities response
    (:class:`ExperimentWorkflowParams`) and in the experiment request
    (:class:`ParameterValue`).  Their "intensity" is the per-colour byte triple
    (R/G/B, 0..255) rather than a single scalar, so mixing them into
    ``illuIntensities`` previously required an RGB→intensity promotion hack.
    Carrying them separately removes that ambiguity entirely – the workflow
    builder merges them into its internal arrays in one well-defined place.
    """
    name: str
    kind: SyntheticKind
    enabled: bool = False
    intensityR: int = 0
    intensityG: int = 0
    intensityB: int = 0
    radius: Optional[int] = None      # ring only (LED units)
    exposure: Optional[float] = None  # optional per-channel camera exposure (ms)
    gain: Optional[float] = None      # optional per-channel camera gain

    @property
    def rgb_max(self) -> int:
        """Max of the R/G/B bytes – used as the >0 active-channel gate."""
        return max(int(self.intensityR or 0), int(self.intensityG or 0), int(self.intensityB or 0))


# ---------------------------------------------------------------------------
# Parameter / experiment models
# ---------------------------------------------------------------------------
class ParameterValue(BaseModel):
    illumination: Union[List[str], str] = None
    illuIntensities: Union[List[Optional[int]], Optional[int]] = None
    timeLapsePeriod: float
    numberOfImages: int
    autoFocus: bool
    autoFocusMin: float
    autoFocusMax: float
    autoFocusStepSize: float
    # What the Z / Focus panel shows and edits (±range around the start Z, step).
    # When sent they define the search; autoFocusMin/Max/StepSize remain for
    # clients that do not send them. The panel's values never reached a run:
    # a browser with Min/Max 0 and StepSize 0.1 focused in 2000 planes.
    autoFocusRange: Optional[float] = None
    autoFocusResolution: Optional[float] = None
    autoFocusIlluminationChannel: str = ""
    autoFocusMode: AutoFocusMode = "software"
    autoFocusSoftwareMethod: AutoFocusSoftwareMethod = "scan"
    autoFocusHillClimbingInitialStep: float = 20.0
    autoFocusHillClimbingMinStep: float = 1.0
    autoFocusHillClimbingStepReduction: float = 0.5
    autoFocusHillClimbingMaxIterations: int = 50
    # Sent by the Z / Focus panel and silently dropped before 2026-12-22, so its
    # "Two-Stage Focus", algorithm, crop and offset never reached a run. Two-stage:
    # the coarse sweep, then one 10x finer around its peak; what a 20x/0.75 needs
    # (depth of field ~1 µm) over a slide that tilts tens of µm between focus points.
    autoFocusTwoStage: bool = False
    autoFocusAlgorithm: str = "LAPE"
    autoFocusCropsize: int = 2048
    autoFocusStaticOffset: float = 0.0
    autofocus_target_focus_setpoint: Optional[float] = None
    autofocus_max_attempts: int = 2
    # --- Autofocus scheduling --------------------------------------------
    autoFocusEveryNFovs: int = Field(
        1,
        ge=1,
        description="Run autofocus every Nth field of view within a round "
                    "(1 = every FOV). Replaces the old everyPosition / "
                    "firstPositionOnly pair, which were just N=1 and "
                    "N=all-FOVs written as an enum.",
    )
    autoFocusPeriodRounds: int = Field(
        1,
        ge=1,
        description="Run autofocus only every Nth timelapse round/timepoint "
                    "(1 = every round). Skipped rounds reuse the last offset.",
    )
    autoFocusApplyGlobalOffset: bool = Field(
        True,
        description="When True the autofocus result updates a shared Z offset "
                    "that all capture Z-moves add on top of their base Z, so "
                    "the measured focus is actually applied to acquisitions "
                    "(instead of being overwritten by the next absolute move).",
    )
    zStack: bool
    zStackMin: float
    zStackMax: float
    zStackStepSize: Union[List[float], float] = 1.0
    # "range": evenly spaced planes from zStackMin/zStackMax/zStackStepSize
    # (via np.arange). "individual": use the explicit zStackOffsets list
    # instead (hand-picked, non-uniform Z planes from the frontend's
    # Individual Slices / Table tabs).
    zStackMode: Literal["range", "individual"] = "range"
    zStackOffsets: List[float] = Field(default_factory=list)
    # Per channel; a None entry keeps the camera's current value.
    exposureTimes: Union[List[Optional[float]], float] = None
    gains: Union[List[Optional[float]], float] = None
    # XY stage speed of the scan in the stage's own units (UC2/ESP32: firmware
    # steps/s, 80000 = 25 mm/s at 0.3125 µm/step); 0 = the instrument's
    # experiment.scanSpeedXY from the setup (20000 when it has none).
    speed: float = 0.0
    z_speed: float = 5000.0
    # Stage acceleration (steps/s²) for the scan. <= 0 → keep the controller
    # defaults. XY is applied to move_stage_xy, Z to move_stage_z.
    acceleration: float = Field(
        1000000.0, description="XY stage acceleration for the scan (steps/s²)."
    )
    z_acceleration: float = Field(
        1000000.0, description="Z stage acceleration for the scan (steps/s²)."
    )
    # Tiling behaviour toggle (Wellplate "Tiling" tab): after the scan finishes,
    # move the stage back to the XYZ it was at before the scan started. Default
    # off (the stage stays at the last acquired tile).
    # (The "override per-group Z with current Z" toggle is applied entirely on
    # the frontend — it rewrites each position's Z before sending — so it is not
    # part of this backend contract.)
    returnToOrigin: bool = Field(
        False,
        description="Move the stage back to the pre-scan XYZ position when the scan ends.",
    )
    performanceMode: bool = False
    performanceTriggerMode: TriggerMode = Field(
        "hardware",
        description="Trigger mode: 'hardware' (external TTL) or 'software' (callback-based)",
    )
    performanceStrobe: bool = Field(
        False,
        description="With performanceMode: the stage travels through each line without a stop, and a flash "
                    "takes each picture (the strobe settings of the stage map). One light.",
    )
    performanceTPreMs: float = Field(90.0, description="Pre-exposure settle time in milliseconds")
    performanceTPostMs: float = Field(50.0, description="Post-exposure/acquisition time in milliseconds")
    # Period 0 at one position, one plane and one channel is a burst: every frame
    # the camera delivers, at its full rate, in one file (model/io/burst.py).
    burstStop: Literal["frames", "duration", "manual"] = Field(
        "frames",
        description="When a burst ends: after numberOfImages frames, after burstDurationS, or "
                    "only with stopExperiment. The last two are refused when the run is no burst.")
    burstDurationS: float = Field(10.0, gt=0, description="Length of a 'duration' burst (s).")
    ome_write_tiff: bool = Field(False, description="Whether to write OME-TIFF files")
    ome_write_zarr: bool = Field(True, description="Whether to write OME-Zarr files")
    ome_write_stitched_tiff: bool = Field(False, description="Whether to write stitched OME-TIFF files")
    ome_write_individual_tiffs: bool = Field(False, description="Whether to write individual TIFF files per frame")
    ome_write_ashlar_stitch: bool = Field(False, description="Whether to run Ashlar stitching after acquisition")
    ome_pyramid: bool = Field(
        False,
        description="Build the resolution pyramid (2x, 4x, 8x levels) of the stitched canvas when "
                    "the run ends. Off saves that step on large scans; viewers then read full "
                    "resolution only.")
    flatField: bool = Field(
        False,
        description="Divide the stitched image (OME-Zarr canvas, stitched OME-TIFF, OMERO) by a "
                    "flat-field reference of blank glass, per light; individual tiles stay raw. "
                    "The reference used is copied into the run folder.")
    flatFieldX: Optional[float] = Field(
        None, description="Blank glass (stage µm) where a fresh reference of the first light is "
                          "taken at the start of the run; None: the stored reference of this "
                          "objective (captureFlatField).")
    flatFieldY: Optional[float] = Field(None, description="See flatFieldX.")
    flatFieldFrames: int = Field(9, description="Fields averaged for the reference (a grid).")
    flatFieldSpacingUm: float = Field(150.0, description="Spacing of the reference fields (µm).")
    ashlar_pixel_size: float = Field(1.0, description="Pixel size for Ashlar stitching (µm/px)")
    ashlar_maximum_shift: float = Field(50.0, description="Maximum shift for Ashlar tile alignment (µm)")
    ashlar_align_channel: int = Field(0, description="Channel index used for Ashlar tile alignment")
    ome_write_single_tiff: bool = Field(
        False,
        description="Whether to write a single OME-TIFF (auto-enabled for single-tile scans)",
    )
    keepIlluminationOn: KeepIlluminationMode = Field(
        "auto",
        description="Illumination mode: 'auto' (single channel stays on), 'on' (always on), 'off' (per-frame toggle)",
    )
    turnOffIlluminationBetweenTimepoints: bool = Field(
        True,
        description="Turn illumination off during the wait between timelapse "
                    "rounds even when keepIlluminationOn keeps it on within a "
                    "round. Prevents continuous sample exposure during tPeriod.",
    )
    busPowerDarkness: bool = Field(
        False,
        description="Cut the CAN-bus power (complete darkness) around every "
                    "exposure. For low-light/luminescence imaging where even "
                    "indicator LEDs must be off during the exposure.",
    )
    busPowerSettleTime: float = Field(
        2.0,
        description="Seconds to wait after cutting and after restoring CAN-bus "
                    "power when busPowerDarkness is enabled.",
    )
    # Synthetic LED-matrix channels (ring/DPC), kept SEPARATE from the
    # conventional `illumination` list above.  This is the single source of
    # truth for ring/DPC acquisition – the backend merges enabled entries into
    # its internal workflow arrays, so there is no RGB→intensity promotion and
    # no risk of a synthetic channel being mistaken for a real laser.
    syntheticChannels: List[SyntheticChannel] = Field(
        default_factory=list,
        description="Synthetic LED-matrix channels (ring/DPC) for this experiment.",
    )

    # ------------------------------------------------------------------
    # Validators – run once at the API boundary so the controller can
    # treat list-typed fields as guaranteed lists.
    # ------------------------------------------------------------------
    @field_validator(
        "illumination", "illuIntensities", "gains", "exposureTimes",
        mode="before",
    )
    @classmethod
    def _coerce_to_list(cls, v):
        if v is None:
            return v
        return v if isinstance(v, list) else [v]

    # ------------------------------------------------------------------
    # Convenience properties – move trivial computations off the
    # controller so callers read intent instead of re-deriving it.
    # ------------------------------------------------------------------
    @property
    def performance_t_pre_s(self) -> float:
        """Pre-exposure settle time in seconds."""
        return self.performanceTPreMs / 1000.0

    @property
    def performance_t_post_s(self) -> float:
        """Post-exposure settle time in seconds."""
        return self.performanceTPostMs / 1000.0

    @property
    def passthrough_illumination(self) -> bool:
        """True when no illumination intensities are configured.

        In passthrough mode, the acquisition loop runs without changing the
        device's current illumination/exposure/gain settings.
        """
        return not any(self.illuIntensities or [])

    @property
    def n_active_channels(self) -> int:
        """Number of illumination channels with intensity > 0."""
        return sum(1 for v in (self.illuIntensities or []) if v and v > 0)

    # A software autofocus sweep never takes more planes than this.
    MAX_AUTOFOCUS_PLANES: ClassVar[int] = 101

    def _autofocus_search(self) -> Tuple[float, float]:
        """(±range, step) in µm: the panel's when given, else Min/Max/StepSize.

        The step grows when the sweep would need more than MAX_AUTOFOCUS_PLANES.
        """
        if self.autoFocusRange is not None and self.autoFocusRange > 0:
            af_range = float(self.autoFocusRange)
            af_resolution = float(self.autoFocusResolution or 10.0)
        else:
            af_range = abs(self.autoFocusMax - self.autoFocusMin) / 2.0 or 100.0
            af_resolution = self.autoFocusStepSize or 10.0
        af_resolution = max(af_resolution, 2.0 * af_range / (self.MAX_AUTOFOCUS_PLANES - 1))
        return af_range, af_resolution

    def autofocus_kwargs(self) -> Dict[str, Any]:
        """The autofocus settings, as ExperimentController.autofocus() takes them.

        This is the ONE place the app defines them. The focus map used to carry
        its own parallel copy (FocusMapConfig.af_*) with its own UI, so which
        settings reached the hardware depended on whether a run went through the
        focus-map phase or the per-point autofocus step.
        """
        af_range, af_resolution = self._autofocus_search()
        return {
            "mode": self.autoFocusMode,
            "af_range": af_range,
            "af_resolution": af_resolution,
            "illuminationChannel": self.autoFocusIlluminationChannel or "",
            "max_attempts": self.autofocus_max_attempts,
            "target_focus_setpoint": self.autofocus_target_focus_setpoint,
            "af_software_method": self.autoFocusSoftwareMethod,
            "af_two_stage": self.autoFocusTwoStage,
            "af_algorithm": self.autoFocusAlgorithm,
            "af_cropsize": self.autoFocusCropsize,
            "af_static_offset": self.autoFocusStaticOffset,
            "af_hc_initial_step": self.autoFocusHillClimbingInitialStep,
            "af_hc_min_step": self.autoFocusHillClimbingMinStep,
            "af_hc_step_reduction": self.autoFocusHillClimbingStepReduction,
            "af_hc_max_iterations": self.autoFocusHillClimbingMaxIterations,
        }

    def resolve_keep_illumination_on(self) -> bool:
        """Resolve the auto/on/off setting to a concrete bool."""
        if self.keepIlluminationOn == "on":
            return True
        if self.keepIlluminationOn == "off":
            return False
        # "auto" → keep on iff exactly one active channel
        return self.n_active_channels == 1


class FocusMapConfig(BaseModel):
    """Configuration for optional focus mapping (Z surface estimation over XY)."""
    enabled: bool = Field(False, description="Enable focus mapping before acquisition")

    # Grid generation
    rows: int = Field(3, description="Number of grid rows for focus measurement")
    cols: int = Field(3, description="Number of grid columns for focus measurement")
    add_margin: bool = Field(False, description="Shrink grid inward to avoid edge effects")

    # Fit strategy
    fit_by_region: bool = Field(True, description="Fit per well / scan region (True) or global (False)")
    use_manual_map: bool = Field(False, description="Reuse a pre-existing manual/global map for all groups via interpolation instead of measuring per group")
    method: FocusFitMethod = Field("spline", description="Fit method: spline, rbf, or constant")
    smoothing_factor: float = Field(0.1, description="Smoothing factor for surface fit")

    # Runtime behavior
    apply_during_scan: bool = Field(True, description="Move Z per XY using focus map during acquisition")
    z_offset: float = Field(0.0, description="Global Z offset applied to interpolated values")
    clamp_enabled: bool = Field(False, description="Clamp interpolated Z to min/max range")
    z_min: float = Field(0.0, description="Minimum allowed Z value when clamping")
    z_max: float = Field(0.0, description="Maximum allowed Z value when clamping")

    # Autofocus integration
    autofocus_profile: Optional[str] = Field(None, description="Reference to AF controller preset")
    settle_ms: int = Field(0, description="Extra settle time in ms after Z move")
    store_debug_artifacts: bool = Field(True, description="Store focus points + fit stats as JSON")
    channel_offsets: Optional[Dict[str, float]] = Field(default=None, description="Per-illumination-channel Z offset (µm)")

    # Autofocus settings deliberately do NOT live here as fields of their own.
    # This carries the SAME ParameterValue the rest of the experiment uses, so
    # the two cannot drift; a focus map is autofocus at N positions, not a
    # different instrument. Omitted => the model defaults.
    autofocus: Optional["ParameterValue"] = Field(
        default=None,
        description="Autofocus settings for the mapping pass "
                    "(the experiment's own ParameterValue).",
    )

    # Scan areas – passed from the frontend so that computeFocusMap knows the
    # correct XY bounds even when no experiment has been started yet.
    scan_areas: Optional[List[Dict[str, Any]]] = Field(
        default=None,
        description="List of scan area dicts with areaId, areaName, bounds (minX/maxX/minY/maxY)",
    )

    # Manually-placed focus points. When present (and use_manual_map), the backend
    # drives to each XY and autofocuses to measure Z (instead of a grid), then
    # fits the "manual" map. Each item is {x, y} (z is measured); a provided
    # numeric z is used as-is and autofocus is skipped for that point.
    points: Optional[List[Dict[str, Any]]] = Field(
        default=None,
        description="Manual focus points [{x, y, z?}]; Z is autofocus-measured when missing/null",
    )

    # Explicit automatic-grid measurement positions, curated in the frontend
    # preview (the user can delete planned grid points before the scan). A
    # group uses the entries whose group_id matches (or is missing) instead of
    # generating its own rows×cols grid; groups without any matching entry
    # fall back to grid generation.
    grid_points: Optional[List[Dict[str, Any]]] = Field(
        default=None,
        description="Curated grid positions [{x, y, group_id?}] replacing the generated focus grid per group",
    )

    # Where a region's autofocus searches start, when it is known: slides in one
    # holder sit at different heights (the slide scanner's focus per slide).
    start_z: Optional[Dict[str, float]] = Field(
        default=None,
        description="Z (µm) the searches of a region start from, by its group_id; "
                    "the others start from the current Z",
    )


class Experiment(BaseModel):
    name: str
    parameterValue: ParameterValue
    pointList: List[Point] = Field(default_factory=list)

    # Pre-calculated scan data from frontend
    scanAreas: Optional[List[ScanArea]] = None
    scanMetadata: Optional[ScanMetadata] = None

    # Focus mapping configuration (disabled by default)
    focusMap: Optional[FocusMapConfig] = Field(default=None, description="Optional focus mapping configuration")

    timepoints: int = Field(1, description="Number of timepoints for time-lapse")

    def to_configuration(self) -> dict:
        """Convert this Experiment into a dict structure for downstream consumers."""
        return {
            "experiment": {
                "MicroscopeState": {
                    "timepoints": self.timepoints,
                },
            },
        }


# ---------------------------------------------------------------------------
# MDA-related models for useq-schema integration
# ---------------------------------------------------------------------------
class MDAChannelConfig(BaseModel):
    """Configuration for an MDA channel."""
    name: str = Field(..., description="Channel name/identifier")
    exposure: Optional[float] = Field(100.0, description="Exposure time in milliseconds")
    power: Optional[float] = Field(100.0, description="Laser/illumination power")


class MDASequenceRequest(BaseModel):
    """Request to start an MDA experiment using useq-schema."""
    channels: List[MDAChannelConfig] = Field(..., description="List of channel configurations")
    z_range: Optional[float] = Field(None, description="Total Z range to scan (µm)")
    z_step: Optional[float] = Field(None, description="Z step size (µm)")
    time_points: int = Field(1, description="Number of time points")
    time_interval: float = Field(1.0, description="Interval between time points (seconds)")
    save_directory: Optional[str] = Field(None, description="Directory to save data")
    experiment_name: str = Field("MDA_Experiment", description="Name of the experiment")


class MDASequenceInfo(BaseModel):
    """Information about an MDA sequence."""
    total_events: int
    channels: List[str]
    z_positions: List[float]
    time_points: List[int]
    axis_order: tuple
    estimated_duration_minutes: float


class ExperimentWorkflowParams(BaseModel):
    """Parameters describing the controller's hardware capabilities."""

    # Illumination parameters
    illuSources: List[str] = Field(default_factory=list, description="List of illumination sources")
    illuSourceMinIntensities: List[float] = Field(default_factory=list, description="Minimum intensities for each source")
    illuSourceMaxIntensities: List[float] = Field(default_factory=list, description="Maximum intensities for each source")
    illuIntensities: List[float] = Field(default_factory=list, description="Intensities for each source")
    # Per-source "kind" tag, parallel to illuSources.  Frontend uses this to
    # render kind-specific controls (radius + RGB for "ring", RGB-only for
    # "dpc", default exposure/gain/intensity for "default").  Empty list →
    # all sources are treated as "default" for backward compatibility.
    illuSourceKinds: List[str] = Field(
        default_factory=list,
        description="Per-source kind tag (parallel to illuSources): always 'default' now that synthetic channels live in `syntheticChannels`.",
    )
    # Synthetic LED-matrix channels available on this hardware (ring/DPC),
    # advertised separately from the conventional illuSources so the frontend
    # renders them from their own list rather than disentangling kinds.
    syntheticChannels: List[SyntheticChannel] = Field(
        default_factory=list,
        description="Available synthetic LED-matrix channels (ring/DPC) with their default RGB/radius.",
    )

    # Camera parameters
    exposureTimes: List[float] = Field(default_factory=list, description="Exposure times for each source")
    gains: List[float] = Field(default_factory=list, description="gains settings for each source")

    # Feature toggles
    isDPCpossible: bool = Field(False, description="Whether DPC is possible")
    isDarkfieldpossible: bool = Field(False, description="Whether darkfield is possible")

    # timelapse parameters
    timeLapsePeriodMin: float = Field(0, description="Minimum time for a timelapse series")
    timeLapsePeriodMax: float = Field(100000000, description="Maximum time for a timelapse series in seconds")
    numberOfImagesMin: int = Field(0, description="Minimum number of images for a timelapse series")
    numberOfImagesMax: int = Field(0, description="Maximum number of images for a timelapse series")
    autofocusMinFocusPosition: float = Field(-10000, description="Minimum autofocus position")
    autofocusMaxFocusPosition: float = Field(10000, description="Maximum autofocus position")
    autofocusStepSizeMin: float = Field(1, description="Minimum autofocus step size")
    autofocusStepSizeMax: float = Field(1000, description="Maximum autofocus step size")
    zStackMinFocusPosition: float = Field(0, description="Minimum Z-stack position")
    zStackMaxFocusPosition: float = Field(10000, description="Maximum Z-stack position")
    zStackStepSizeMin: float = Field(1, description="Minimum Z-stack step size")
    zStackStepSizeMax: float = Field(1000, description="Maximum Z-stack step size")
    performanceMode: bool = Field(
        False,
        description=(
            "Whether to use performance mode for the experiment - executing the scan "
            "on the C++ hardware directly rather than on the Python side."
        ),
    )
    pixel_size_um: float = Field(
        1.0,
        description="Calibrated pixel size (µm/px) of the primary acquisition detector.",
    )
    scanSpeedXY: float = Field(
        20000.0,
        description="The instrument's XY scan speed (setup experiment.scanSpeedXY), in the "
                    "stage's speed units; what a run uses when its speed is 0.",
    )
    # Optional LED-matrix hardware metadata used by the Wellplate designer to
    # clamp slider ranges (max ring radius depends on the physical matrix
    # size).  Absent / None when no LED matrix is configured.  Shape:
    #   {"nLedsX": int, "nLedsY": int, "maxRingRadius": int}
    ledMatrixInfo: Optional[Dict[str, int]] = Field(
        default=None,
        description="LED matrix dimensions + derived limits (e.g. maxRingRadius).",
    )


# ---------------------------------------------------------------------------
# Endpoint response models
# ---------------------------------------------------------------------------
class StartExperimentResponse(BaseModel):
    """Typed response for ``startWellplateExperiment``.

    Kept compatible with the historical raw-dict shape of
    ``{"status": "running", "mode": ...}`` while adding optional fields
    that the React client can ignore.
    """
    status: Literal["running", "queued", "rejected"] = "running"
    mode: Literal["normal", "performance"] = "normal"
    started_at: Optional[datetime] = None


__all__ = [
    # Literal aliases
    "KeepIlluminationMode",
    "AutoFocusMode",
    "AutoFocusSoftwareMethod",
    "TriggerMode",
    "FocusFitMethod",
    "FocusAlgorithm",
    "ScanPattern",
    "IlluminationKind",
    # Models
    "FocusMapFromPointsRequest",
    "NeighborPoint",
    "Point",
    "ScanPosition",
    "ScanBounds",
    "CenterPosition",
    "ScanArea",
    "ScanMetadata",
    "SyntheticKind",
    "SyntheticChannel",
    "ParameterValue",
    "FocusMapConfig",
    "Experiment",
    "MDAChannelConfig",
    "MDASequenceRequest",
    "MDASequenceInfo",
    "ExperimentWorkflowParams",
    "StartExperimentResponse",
]
