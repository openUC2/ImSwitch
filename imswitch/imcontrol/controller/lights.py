"""Switch a light on for one piece of work and put it back as it was.

The prescan (StageMapController) and the find-sample sweep
(AutofocusController) light the sample with the run's first channel and
leave the operator's lights as they found them. Lights go through
LaserController when there is one, so the UI follows the change.
"""
import time
from typing import Dict, Optional


def set_light(master, name: str, value=None, enabled=None):
    """Set a light's value and/or switch it, through LaserController when there is one."""
    get_controller = getattr(master, "getController", None)
    ctrl = get_controller("Laser") if get_controller is not None else None
    laser = master.lasersManager[name]
    if value is not None:
        if ctrl is not None:
            ctrl.valueChanged(name, value)
        else:
            laser.setValue(value)
    if enabled is not None:
        if ctrl is not None:
            ctrl.toggleLaser(name, enabled)
        else:
            laser.setEnabled(enabled)


def light_on(master, light: Optional[Dict], logger=None, label: str = "") -> Optional[Dict]:
    """Switch ``light`` on; returns its state before (None: nothing was touched).

    ``light`` is ``{"name", "intensity"}``: a light of the lasers manager and
    its value (0 or less keeps the light's own value). Without a name the
    lights stay as the operator left them.
    """
    prefix = f"{label}: " if label else ""
    name = (light or {}).get("name") or ""
    if not name:
        return None
    try:
        laser = master.lasersManager[name]
    except Exception:
        if logger is not None:
            logger.warning(f"{prefix}no light {name!r}; the lights stay as they are")
        return None
    before = {"name": name, "value": getattr(laser, "power", None),
              "enabled": bool(getattr(laser, "enabled", False))}
    value = float((light or {}).get("intensity") or 0.0)
    if value <= 0:
        value = float(before["value"] or 0.0)
    if value <= 0:
        if logger is not None:
            logger.warning(f"{prefix}{name} has no intensity; it stays off")
        return None
    try:
        set_light(master, name, value=value, enabled=True)
        time.sleep(0.05)  # LED settle before the first frame
        if logger is not None:
            logger.info(f"{prefix}{name} on at {value:g}")
    except Exception as e:
        if logger is not None:
            logger.warning(f"{prefix}could not switch {name} on: {e}")
    return before


def light_back(master, before: Optional[Dict], logger=None, label: str = ""):
    """Put a light back as ``light_on`` found it (off again if it was off)."""
    if not before:
        return
    try:
        if before["enabled"]:
            set_light(master, before["name"], value=before["value"], enabled=True)
        else:
            set_light(master, before["name"], enabled=False)
            if before["value"] is not None:
                set_light(master, before["name"], value=before["value"])
    except Exception as e:
        if logger is not None:
            prefix = f"{label}: " if label else ""
            logger.warning(f"{prefix}could not restore {before['name']}: {e}")
