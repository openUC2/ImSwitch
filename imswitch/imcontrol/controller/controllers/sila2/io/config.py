"""The SiLA policy of a setup: the ``sila2.*`` keys, checked once at start.

``load_policy`` refuses an invalid value with a ``ConfigError`` that names the key, so the
server does not start with a policy nobody meant. Values that depend on the stage (real or
virtual) are resolved here: ``requireHoming`` and friends default to true on a real stage.
"""
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

MIB = 1024 * 1024


class ConfigError(ValueError):
    """An invalid sila2 setup value; the message starts with the key."""


@dataclass
class SilaPolicy:
    z_toward_sample: str = "positive"            # "positive" | "negative"
    focus_ceiling_z: Optional[float] = None      # µm, device frame
    focus_margin: float = 100.0
    max_relative_z: float = 100.0
    max_z_offset: float = 200.0
    max_autofocus_range: float = 200.0
    safe_z: Optional[float] = None               # µm, device frame
    max_objective_focus_difference: float = 3000.0
    require_homing: bool = False
    require_travel_limits: bool = False
    require_pixel_size_calibration: bool = False
    require_collision_protection: bool = False
    require_plate_for_imaging: bool = False
    fallback_travel: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    max_intensity_percent: Dict[str, float] = field(default_factory=dict)
    max_light_on_seconds: float = 600.0
    max_positions: int = 10000
    max_images_per_run: int = 20000
    max_binary_bytes: int = 128 * MIB
    max_pending_binary_bytes: int = 256 * MIB
    max_export_part_bytes: int = 32 * MIB
    prepared_lifetime: float = 600.0
    preview_rate: float = 2.0
    evictable_hours: float = 24.0
    run_retention: int = 500
    publish_http_url: bool = False
    execution_lifetime: float = 180000.0
    virtual_stage: bool = True
    direction_measured: bool = False      # zTowardSample came from the setup or a calibration
    guard_overridden: bool = False        # sila2 sets zTowardSample / focusCeilingZ itself

    def sync_guard(self, stage) -> None:
        """Take the stage's focus guard (FRAME calibration) unless the sila2 block overrides
        it. Called at start and whenever the stage reports a change."""
        if self.guard_overridden or stage is None or not hasattr(stage, "zTowardSign"):
            return
        self.z_toward_sample = "positive" if stage.zTowardSign > 0 else "negative"
        self.direction_measured = bool(getattr(stage, "zTowardSampleKnown", False))
        ceiling = getattr(stage, "focusCeilingZ", None)
        self.focus_ceiling_z = None if ceiling is None else float(ceiling)

    @property
    def toward_sign(self) -> int:
        """+1 when +Z moves the objective toward the sample."""
        return 1 if self.z_toward_sample == "positive" else -1

    def intensity_cap(self, source: str) -> float:
        return float(self.max_intensity_percent.get(source, 100.0))

    def is_toward_sample(self, z_from: float, z_to: float) -> bool:
        return (z_to - z_from) * self.toward_sign > 0

    def beyond(self, z: float, bound: float) -> bool:
        """True when z lies past bound in the direction toward the sample."""
        return (z - bound) * self.toward_sign > 0


def _num(info, key, default, lo=None, hi=None, kind=float, optional=False):
    value = getattr(info, key, default) if info is not None else default
    if value is None:
        if optional:
            return None
        value = default
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"sila2.{key}: expected a number, got {value!r}")
    value = kind(value)
    if value != value or value in (float("inf"), float("-inf")):
        raise ConfigError(f"sila2.{key}: {value} is not a finite number")
    if lo is not None and value < lo:
        raise ConfigError(f"sila2.{key}: {value} is below {lo}")
    if hi is not None and value > hi:
        raise ConfigError(f"sila2.{key}: {value} is above {hi}")
    return value


def _flag(info, key, default):
    value = getattr(info, key, None) if info is not None else None
    if value is None:
        return default
    if not isinstance(value, bool):
        raise ConfigError(f"sila2.{key}: expected true or false, got {value!r}")
    return value


def _fallback(info) -> Dict[str, Tuple[float, float]]:
    raw = getattr(info, "fallbackTravel", None) or {}
    if not isinstance(raw, dict):
        raise ConfigError("sila2.fallbackTravel: expected {axis: [min, max]}")
    out = {}
    for axis, span in raw.items():
        if axis not in ("X", "Y", "Z"):
            raise ConfigError(f"sila2.fallbackTravel: unknown axis {axis!r}")
        try:
            lo, hi = float(span[0]), float(span[1])
        except (TypeError, ValueError, IndexError):
            raise ConfigError(f"sila2.fallbackTravel.{axis}: expected [min, max]") from None
        if not lo < hi:
            raise ConfigError(f"sila2.fallbackTravel.{axis}: min {lo} is not below max {hi}")
        out[axis] = (lo, hi)
    return out


def _caps(info) -> Dict[str, float]:
    raw = getattr(info, "maxIntensityPercent", None) or {}
    if not isinstance(raw, dict):
        raise ConfigError("sila2.maxIntensityPercent: expected {source: percent}")
    out = {}
    for source, cap in raw.items():
        if isinstance(cap, bool) or not isinstance(cap, (int, float)) or not 0 < cap <= 100:
            raise ConfigError(f"sila2.maxIntensityPercent.{source}: expected 0 < % <= 100, "
                              f"got {cap!r}")
        out[str(source)] = float(cap)
    return out


def load_policy(info, stage_properties: Optional[dict] = None,
                virtual_stage: bool = True) -> SilaPolicy:
    """The policy of a setup's sila2 block (SiLA2Info or None) and its stage's
    managerProperties (safePositionZHoming; zTowardSample and focusCeilingZ as the FRAME
    calibration measured them, which sila2 may override). Raises ConfigError naming the bad
    key."""
    props = stage_properties or {}
    own = getattr(info, "zTowardSample", None) if info is not None else None
    if own is not None and own not in ("positive", "negative"):
        raise ConfigError(f"sila2.zTowardSample: expected 'positive' or 'negative', "
                          f"got {own!r}")
    stage_dir = props.get("zTowardSample")
    direction = own or (stage_dir if stage_dir in ("positive", "negative") else "positive")
    own_ceiling = _num(info, "focusCeilingZ", None, optional=True)
    stage_ceiling = props.get("focusCeilingZ")
    ceiling = own_ceiling if own_ceiling is not None else (
        float(stage_ceiling) if isinstance(stage_ceiling, (int, float))
        and not isinstance(stage_ceiling, bool) else None)
    real = not virtual_stage
    safe = _num(info, "safeZ", None, optional=True)
    if safe is None and stage_properties:
        homing_safe = stage_properties.get("safePositionZHoming")
        if isinstance(homing_safe, (int, float)) and not isinstance(homing_safe, bool):
            safe = float(homing_safe)
    policy = SilaPolicy(
        z_toward_sample=direction,
        focus_ceiling_z=ceiling,
        focus_margin=_num(info, "focusMargin", 100.0, lo=0),
        max_relative_z=_num(info, "maxRelativeZ", 100.0, lo=0.001, hi=10000),
        max_z_offset=_num(info, "maxZOffset", 200.0, lo=0, hi=10000),
        max_autofocus_range=_num(info, "maxAutofocusRange", 200.0, lo=0.001, hi=10000),
        safe_z=safe,
        max_objective_focus_difference=_num(info, "maxObjectiveFocusDifference", 3000.0, lo=0),
        require_homing=_flag(info, "requireHoming", real),
        require_travel_limits=_flag(info, "requireTravelLimits", real),
        require_pixel_size_calibration=_flag(info, "requirePixelSizeCalibration", real),
        require_collision_protection=_flag(info, "requireCollisionProtection", False),
        require_plate_for_imaging=_flag(info, "requirePlateForImaging", False),
        fallback_travel=_fallback(info),
        max_intensity_percent=_caps(info),
        max_light_on_seconds=_num(info, "maxLightOnSeconds", 600.0, lo=1, hi=86400),
        max_positions=_num(info, "maxPositions", 10000, lo=1, hi=1_000_000, kind=int),
        max_images_per_run=_num(info, "maxImagesPerRun", 20000, lo=1, hi=10_000_000, kind=int),
        max_binary_bytes=_num(info, "maxBinaryBytes", 128 * MIB, lo=MIB, hi=4096 * MIB, kind=int),
        max_pending_binary_bytes=_num(info, "maxPendingBinaryBytes", 256 * MIB, lo=MIB,
                                      hi=16384 * MIB, kind=int),
        max_export_part_bytes=_num(info, "maxExportPartBytes", 32 * MIB, lo=MIB, hi=1024 * MIB,
                                   kind=int),
        prepared_lifetime=_num(info, "preparedLifetime", 600.0, lo=10, hi=86400),
        preview_rate=_num(info, "previewRate", 2.0, lo=0, hi=100),
        evictable_hours=_num(info, "evictableHours", 24.0, lo=0, hi=24 * 365),
        run_retention=_num(info, "runRetention", 500, lo=1, hi=1_000_000, kind=int),
        publish_http_url=_flag(info, "publishHttpUrl", False),
        execution_lifetime=_num(info, "executionLifetime", 180000.0, lo=3600, hi=10 * 86400),
        virtual_stage=virtual_stage,
        direction_measured=own is not None or stage_dir in ("positive", "negative"),
        guard_overridden=own is not None or own_ceiling is not None,
    )
    if policy.max_pending_binary_bytes < policy.max_binary_bytes:
        raise ConfigError("sila2.maxPendingBinaryBytes: must be at least sila2.maxBinaryBytes")
    return policy
