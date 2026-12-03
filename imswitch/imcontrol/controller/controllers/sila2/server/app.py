"""Assemble the SiLA server of ImSwitch: startup values, features, lock, constraint refresh."""
import importlib
from typing import Dict, List, Optional

from ..io.frames import WIDE
from .loader import CUSTOM, STANDARD, ConstraintRegistry, StartupValues, load_feature
from .lock import LockControllerImpl, install_lock_metadata

IMPLS = {
    "DeviceInformationProvider": ("core", "DeviceInformationProviderImpl"),
    "InstrumentController": ("core", "InstrumentControllerImpl"),
    "SimulationController": ("core", "SimulationControllerImpl"),
    "CancelController": ("core", "CancelControllerImpl"),
    "StageController": ("stage", "StageControllerImpl"),
    "ObjectiveController": ("objective", "ObjectiveControllerImpl"),
    "CameraController": ("camera", "CameraControllerImpl"),
    "IlluminationController": ("illumination", "IlluminationControllerImpl"),
    "AutofocusController": ("autofocus", "AutofocusControllerImpl"),
    "PlateController": ("plates", "PlateControllerImpl"),
    "TeachingService": ("plates", "TeachingServiceImpl"),
    "HandoverController": ("handover", "HandoverControllerImpl"),
    "LabwareTransferSiteController": ("handover", "LabwareTransferSiteControllerImpl"),
    "ImagingController": ("imaging", "ImagingControllerImpl"),
    "RunDataController": ("rundata", "RunDataControllerImpl"),
    "JobController": ("jobs", "JobControllerImpl"),
}
ORDER = CUSTOM + ("SimulationController", "CancelController", "LabwareTransferSiteController",
                  "LockController")   # LockController last (IMPLEMENTATION.md step 8.7)


def _labware(master):
    exp = master.getController("Experiment")
    manager = getattr(exp, "labware_manager", None) if exp is not None else None
    if manager is None:
        return [], None
    return [s["load_name"] for s in manager.list_summaries()], manager


def _labware_extent(manager, names) -> tuple:
    """(half of the largest well pitch or well size, (largest footprint x, y)) in µm."""
    half, fx, fy = 0.0, 0.0, 0.0
    for name in names:
        try:
            lab = manager.get(name)
        except Exception:
            continue
        fx, fy = max(fx, lab.dimensions.x), max(fy, lab.dimensions.y)
        xs = sorted({w.x for w in lab.wells.values()})
        ys = sorted({w.y for w in lab.wells.values()})
        pitch = max([b - a for a, b in zip(xs, xs[1:])] + [b - a for a, b in zip(ys, ys[1:])]
                    + [0.0])
        size = max([max(2 * (w.geometry.radius or 0), w.geometry.width or 0,
                        w.geometry.height or 0) for w in lab.wells.values()] + [0.0])
        half = max(half, pitch / 2, size / 2)
    return (half or 40000.0), ((fx or 160000.0), (fy or 85480.0))


def startup_values(ctx) -> StartupValues:
    micro, policy = ctx.micro, ctx.policy
    travel = {}
    for axis in "XYZ":
        b = micro.stage.bounds(axis) if micro.stage.has_stage() else None
        travel[axis] = tuple(b) if b is not None else (-WIDE, WIDE)
    z = micro.stage.z_target_bounds() if micro.stage.has_stage() else None
    if z is not None:
        travel["Z"] = tuple(z)
    ranges = micro.camera.ranges()
    micro.camera.max_edge = int(ranges["max_edge"])
    labware, manager = _labware(ctx.master)
    half, footprint = _labware_extent(manager, labware) if manager else (40000.0,
                                                                         (160000.0, 85480.0))
    sources = micro.light.names()
    keys = micro.objective.keys() if micro.objective.available() else []
    return StartupValues(
        travel=travel, max_relative_z=policy.max_relative_z, max_z_offset=policy.max_z_offset,
        max_autofocus_range=policy.max_autofocus_range,
        detectors=micro.camera.names() or ["none"], sources=sources or ["none"],
        labware=labware or ["none"], objective_keys=keys or ["1"],
        exposure=ranges["exposure"], gain=ranges["gain"], binnings=ranges["binnings"],
        max_intensity=max([policy.intensity_cap(s) for s in sources] + [1.0]),
        max_light_on_seconds=policy.max_light_on_seconds, max_edge=int(ranges["max_edge"]),
        half_well=half, footprint=footprint, max_positions=policy.max_positions,
        max_images=policy.max_images_per_run, run_retention=policy.run_retention,
        max_export_part=policy.max_export_part_bytes)


def _impl_class(identifier: str):
    if identifier == "LockController":
        return LockControllerImpl
    module, cls = IMPLS[identifier]
    return getattr(importlib.import_module(f".features.{module}", __package__), cls)


def build_features(ctx, only: Optional[List[str]] = None) -> Dict[str, object]:
    """Parse, bind and return {identifier: framework feature}; LockController last."""
    ctx.registry = ConstraintRegistry()
    ctx.startup = startup_values(ctx)
    if ctx.runs is None and ctx.data_dir:
        from ..io.acquisition import Engine
        from ..io.runs import RunIndex
        ctx.runs = RunIndex(ctx.data_dir, ctx.policy)
        ctx.engine = Engine(ctx.micro, ctx.runs, ctx.policy, logger=ctx.logger)
    if ctx.runs is not None and getattr(ctx, "prepared", None) is None:
        from ..io.prepared import PreparedStore
        ctx.prepared = PreparedStore(ctx.runs.root, ctx.policy.prepared_lifetime)
    features, impls = {}, {}
    for identifier in ORDER:
        if only is not None and identifier not in only and identifier != "LockController":
            continue
        feature = load_feature(identifier, ctx.startup, ctx.registry,
                               ctx.policy.execution_lifetime)
        impl = _impl_class(identifier)(ctx)
        impl.bind(feature)
        features[identifier], impls[identifier] = feature, impl
    affects = [features[i].commands[c].fully_qualified_identifier
               for i, impl in impls.items() for c in impl.LOCKED if c in features[i].commands]
    install_lock_metadata(features["LockController"], ctx.lock, [str(a) for a in affects])
    ctx.features, ctx.impls = features, impls
    return features


def refresh_travel_constraints(ctx, timeout: float = 600.0) -> bool:
    """After a travel calibration (DP3): wait until no SiLA command holds the motion
    reservation, replace the bounds of every registered copy in place, bump
    ConstraintRevision. The validators use the live limits meanwhile."""
    token = ctx.motion.wait_idle("constraint refresh", timeout=timeout)
    if token is None:
        return False
    try:
        old = ctx.startup
        new = startup_values(ctx)
        for axis in "XY":
            lo, hi = new.travel[axis]
            ctx.registry.set_bounds(f"travel.{axis}", lo, hi)
            ctx.registry.set_bounds(f"span.{axis}", -(hi - lo), hi - lo)
        ctx.registry.set_bounds("travel.Z", *new.travel["Z"])
        ctx.startup = new
        if old is None or old.travel != new.travel:
            ctx.constraint_revision += 1
        return True
    finally:
        ctx.motion.release(token)


__all__ = ["build_features", "refresh_travel_constraints", "startup_values", "STANDARD"]
