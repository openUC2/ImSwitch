"""ObjectiveController: Z-safe objective change (DP16, D3; review M10)."""
from ...io import frames
from ...io.errors import ObjectiveFailed, Refused
from ..binding import FeatureImpl, command, from_epoch, prop, validator
from . import safety


class ObjectiveControllerImpl(FeatureImpl):
    IDENTIFIER = "ObjectiveController"
    LOCKED = ("MoveToObjective",)

    def _target(self, key: str) -> int:
        return frames.objective_index(key, self.micro.objective.names())

    @validator("MoveToObjective")
    def _check(self, p):
        safety.require_homed(self.ctx)
        try:
            target = self._target(p["Objective"])
        except ValueError as e:
            raise self.invalid("MoveToObjective", "Objective", str(e)) from None
        if not p["FocusCorrection"]:
            return
        obj = self.micro.objective
        current = obj.current()
        taught = obj.taught
        if current is None or current not in taught or target not in taught:
            raise Refused("Teach the focus of both objectives with TeachObjectiveFocus in this "
                          "session first.", code="ObjectiveFocusNotTaught")
        if taught[current][1] != taught[target][1]:
            raise Refused("The two foci were taught on different plates.",
                          code="ObjectiveFocusNotTaught")
        z_now, z_new = obj.stored_focus(current), obj.stored_focus(target)
        if z_now is None or z_new is None:
            raise Refused("No stored focus.", code="ObjectiveFocusNotTaught")
        if abs(z_new - z_now) > self.policy.max_objective_focus_difference:
            raise Refused(f"The stored foci differ by {abs(z_new - z_now):.0f} µm, more than "
                          f"{self.policy.max_objective_focus_difference:.0f} µm.",
                          code="FocusDifferenceTooLarge")
        safety.check_z(self.ctx, z_new, self.micro.stage.safe_z())

    @command("MoveToObjective", motion=True)
    async def move(self, p, run):
        target = self._target(p["Objective"])
        obj, stage = self.micro.objective, self.micro.stage
        run.update(0.05)
        report = await self.io(self.micro.light.all_off)
        failed = [r for r in report if not r["Off"]]
        if failed:
            raise ObjectiveFailed(f"Light did not switch off: {failed[0]['Message']}")
        await self.io(stage.retract)
        run.update(0.3)
        await self.io(obj.move, target)
        corrected = False
        if p["FocusCorrection"]:
            run.update(0.8)
            await self.io(stage.move_z, obj.stored_focus(target))
            corrected = True
        pos = await self.io(stage.position)
        return {"Slot": target + 1, "Objective": obj.keys()[target][:128],
                "FocusCorrected": corrected, "Position": safety.round_position(pos)}

    @prop("Objectives", period=1.0)
    def objectives(self):
        obj = self.micro.objective
        if not obj.available():
            return []
        st = obj.status()
        names, keys = obj.names(), obj.keys()
        mags = st.get("availableObjectiveMagnifications") or []
        nas = st.get("availableObjectiveNAs") or []
        out = []
        for i, name in enumerate(names):
            mag = float(mags[i]) if i < len(mags) and mags[i] else 1.0
            na = float(nas[i]) if i < len(nas) and nas[i] else 0.1
            px, focus = obj.pixel_size(i), obj.stored_focus(i)
            taught = obj.taught.get(i)
            out.append({"Slot": i + 1, "Name": str(name)[:128], "Key": keys[i][:128],
                        "Magnification": mag if mag > 0 else 1.0,
                        "NumericalAperture": min(1.7, na if na > 0 else 0.1),
                        "Immersion": frames.immersion(na),
                        "PixelSize": [px] if px else [],
                        "StoredFocus": [round(focus, 3)] if focus is not None else [],
                        "FocusTaughtAt": [from_epoch(taught[0])] if taught else []})
        return out

    @prop("CurrentObjective", period=0.5)
    def current(self):
        obj = self.micro.objective
        if not obj.available():
            return {"Slot": [], "State": "unknown"}
        index = obj.current()
        return {"Slot": [index + 1] if index is not None else [],
                "State": "moving" if obj.moving() else "in position"}

    @prop("TurretPosition", period=0.5)
    def turret(self):
        a = self.micro.stage.turret() if self.micro.stage.has_stage() else None
        return [] if a is None else [round(a, 3)]
