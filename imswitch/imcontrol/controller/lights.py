"""Switch a light on for one piece of work and put it back as it was.

The prescan (StageMapController) and the find-sample sweep
(AutofocusController) light the sample with the run's first channel and
leave the operator's lights as they found them. Lights go through
LaserController when there is one, so the UI follows the change.

The overview camera (SlideScannerController) wants its own light and no other:
``only_light``, for laser and LED channels and for LED matrices.
"""
import threading
import time
from contextlib import contextmanager
from functools import partial
from typing import Dict, List, Optional

# One only_light at a time, or the second one would take the first one's light for the user's.
_only = threading.Lock()


class LightError(RuntimeError):
    """The light that was asked for did not switch on."""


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


def _matrix(master, name: str):
    """The LED matrix of this name, None when it is no LED matrix."""
    return dict(getattr(master, "LEDMatrixsManager", None) or ()).get(name)


def light_names(master) -> List[str]:
    """The laser and LED channels, without those that drive a pump or a valve, and the LED
    matrices."""
    used = {getattr(device, "laserName", None) for group in ("pumpsManager", "valvesManager")
            for _, device in (getattr(master, group, None) or ())}
    return [n for n in master.lasersManager.getAllDeviceNames() if n not in used] + \
        list(dict(getattr(master, "LEDMatrixsManager", None) or ()))


def light_range(master, name: str) -> tuple:
    """(min, max) of a light's value."""
    light = _matrix(master, name) or master.lasersManager[name]
    return getattr(light, "valueRangeMin", 0), getattr(light, "valueRangeMax", 100)


def _is_on(master, name: str) -> bool:
    """Whether a light is on, as far as ImSwitch knows; an LED matrix it knows nothing about
    counts as on."""
    matrix = _matrix(master, name)
    if matrix is not None:
        return matrix.rgb != (0, 0, 0)
    return bool(getattr(master.lasersManager[name], "enabled", False))


def _putter_back(master, name: str, logger):
    """A function that puts the light back as it is now."""
    matrix = _matrix(master, name)
    if matrix is not None:
        return partial(matrix.setState, matrix.getState())
    laser = master.lasersManager[name]
    return partial(light_back, master, {"name": name, "value": getattr(laser, "power", None),
                                        "enabled": _is_on(master, name)}, logger)


def _switch(master, name: str, value: float):
    """Any light on at ``value`` (an LED matrix in white), or off at 0."""
    matrix = _matrix(master, name)
    if matrix is not None:
        matrix.setValue(value)
    else:
        set_light(master, name, value=value or None, enabled=value > 0)


def _attempt(logger, what: str, function, *args):
    try:
        function(*args)
    except Exception as e:
        logger.warning(f"Could not {what}: {e}")


@contextmanager
def only_light(master, name: str, value: float, logger):
    """Light ``name`` on at ``value`` (an LED matrix in white, 0 to 255) and every other light
    off for the time of the ``with`` block, then all as before. An LED matrix that ImSwitch has
    not switched yet counts as on and stays off. Raises LightError when ``name`` is unknown or
    does not switch on: the pictures would be dark."""
    if name not in light_names(master):
        raise LightError(f"No light {name!r} in this setup.")
    with _only:
        others = [n for n in light_names(master) if n != name and _is_on(master, n)]
        back = {n: _putter_back(master, n, logger) for n in [name, *others]}
        try:
            try:
                _switch(master, name, value)
            except Exception as e:
                raise LightError(f"The light did not switch on. {e}")
            for n in others:
                _attempt(logger, f"switch {n} off", _switch, master, n, 0)
            time.sleep(0.05)  # LED settle before the first frame
            yield
        finally:
            for n, put_back in back.items():
                _attempt(logger, f"put {n} back as it was", put_back)
