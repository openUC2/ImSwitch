"""Live checks shared by the features that move (DP4, "Checks in validators only").

They raise io refusals; the binder turns them into each command's defined errors. All
positions are device frame µm.
"""
from typing import Optional

from ...io import activity
from ...io.errors import (CollisionNotArmed, FocusGuardMissing, FocusSafety, LimitReached,
                          NotHomed, TravelLimitsMissing)


def labware_load_name(ctx) -> str:
    """Load name of the labware on the stage (from the last hand-over), "" when unknown."""
    lab = ctx.handover.labware or {}
    names = lab.get("LoadName") or []
    return names[0] if names else ""


def reference_focus(ctx) -> Optional[float]:
    """The taught plate focus of the labware on the stage for the objective in the beam,
    else the stored focus of that objective; None when neither is taught."""
    objective = ctx.micro.objective
    index = objective.current()
    if index is None:
        return None
    load_name = labware_load_name(ctx)
    plate = ctx.plates.plate_focus().get(load_name, {}) if load_name else {}
    if str(index + 1) in plate:
        return float(plate[str(index + 1)])
    return objective.stored_focus(index)


def require_homed(ctx) -> None:
    if ctx.policy.require_homing and not ctx.micro.stage.is_homed():
        raise NotHomed("The stage was not homed since ImSwitch started; call Home.")


def require_limits(ctx, axes) -> None:
    if not ctx.policy.require_travel_limits:
        return
    limits = ctx.micro.stage.travel_limits()
    missing = [ax for ax in axes if ax not in limits]
    if missing:
        raise TravelLimitsMissing(f"No enabled travel limit for {', '.join(missing)}.")


def check_xy(ctx, x: float, y: float) -> None:
    stage = ctx.micro.stage
    for axis, value in (("X", x), ("Y", y)):
        b = stage.bounds(axis)
        if b is not None and not b[0] <= value <= b[1]:
            raise LimitReached(f"{axis} {value:.1f} µm is outside the travel range "
                               f"[{b[0]:.1f}, {b[1]:.1f}] µm (device frame).")


def check_z(ctx, z_to: float, z_from: Optional[float] = None) -> None:
    """A Z target: travel range and Z limit; toward the sample also the collision sensor and the
    reference focus plus the margin."""
    p, stage = ctx.policy, ctx.micro.stage
    z_from = stage.position()["Z"] if z_from is None else z_from
    bounds = stage.z_target_bounds()
    if bounds is not None and not bounds[0] - 1e-6 <= z_to <= bounds[1] + 1e-6:
        raise LimitReached(f"Z {z_to:.1f} µm is outside [{bounds[0]:.1f}, {bounds[1]:.1f}] µm "
                           "(travel range and Z limit, device frame).")
    if not p.is_toward_sample(z_from, z_to):
        return
    if not p.virtual_stage and stage.z_limit() is None:
        raise FocusGuardMissing("There is no Z limit, so Z motion toward the sample is refused: store the "
                                "focus of the objectives and switch the lens protection on (Objective page).")
    if p.require_collision_protection and not activity.collision_armed(ctx.master):
        raise CollisionNotArmed("Arm the collision sensor first.")
    ref = reference_focus(ctx)
    if ref is None:
        raise FocusSafety("The objective in the beam has no stored focus, so no Z move toward "
                          "the sample is allowed. Teach it with TeachObjectiveFocus.")
    limit = ref + p.toward_sign * p.focus_margin
    if p.beyond(z_to, limit):
        raise FocusSafety(f"Z {z_to:.1f} µm lies beyond the reference focus {ref:.1f} µm plus "
                          f"the margin {p.focus_margin:.0f} µm.")


def round_position(pos) -> dict:
    return {ax: round(float(pos[ax]), 1) for ax in ("X", "Y", "Z")}
