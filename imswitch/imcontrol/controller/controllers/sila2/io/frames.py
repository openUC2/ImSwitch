"""Coordinate frames, plate offsets and objective keys (pure functions).

SiLA coordinates are in the device frame: what the motors count, without the stage offset.
ImSwitch's user frame (what its UI shows, and the frame of the stored plate placements and
objective foci) is device - offset. A plate offset from a SiLA client is in the UniteLabs
labware frame: X toward higher column numbers, Y toward the back of the plate (row A), from
the A1 centre. ImSwitch's plate frame has rows along +Y, so Y flips once, here.
"""
import math
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

AXES = ("X", "Y", "Z")
NO_NAME = "no name"
WIDE = 1_000_000.0   # µm: bounds of an axis without limits (validators refuse on a real stage)


def device_to_user(position: Mapping[str, float], offset: Mapping[str, float]) -> Dict[str, float]:
    return {ax: float(v) - float(offset.get(ax, 0.0) or 0.0) for ax, v in position.items()}


def user_to_device(position: Mapping[str, float], offset: Mapping[str, float]) -> Dict[str, float]:
    return {ax: float(v) + float(offset.get(ax, 0.0) or 0.0) for ax, v in position.items()}


def _rotate(v: Tuple[float, float], angle_deg: float) -> Tuple[float, float]:
    a = math.radians(angle_deg)
    c, s = math.cos(a), math.sin(a)
    return (c * v[0] - s * v[1], s * v[0] + c * v[1])


def plate_offset_to_user(offset_xy: Tuple[float, float], a1_user: Tuple[float, float],
                         angle_deg: float) -> Tuple[float, float]:
    """User-frame stage µm of a point given as an offset from A1 in the UniteLabs labware frame
    (Y toward row A). The ImSwitch plate frame has rows along +Y: flip Y, then rotate by the
    placement angle (which includes the plate-map rotation) and add the placement's A1."""
    r = _rotate((float(offset_xy[0]), -float(offset_xy[1])), angle_deg)
    return (a1_user[0] + r[0], a1_user[1] + r[1])


def plate_offset_to_device(offset_xy, a1_user, angle_deg, offset: Mapping[str, float]):
    x, y = plate_offset_to_user(offset_xy, a1_user, angle_deg)
    d = user_to_device({"X": x, "Y": y}, offset)
    return d["X"], d["Y"]


def objective_keys(names: Sequence[str]) -> List[str]:
    """The SiLA value of each objective slot (D3): the slot names when every slot has a unique
    name that is not empty and not "No Name", else "1" to "N"."""
    cleaned = [str(n or "").strip() for n in names]
    unique = len({n.casefold() for n in cleaned}) == len(cleaned)
    if cleaned and unique and all(n and n.casefold() != NO_NAME for n in cleaned):
        return cleaned
    return [str(i + 1) for i in range(len(cleaned))]


def objective_index(key: str, names: Sequence[str]) -> int:
    """ImSwitch's 0-based slot index of a SiLA objective key; ValueError when unknown."""
    keys = objective_keys(names)
    if key not in keys:
        raise ValueError(f"No objective {key!r}; this microscope has {', '.join(keys)}")
    return keys.index(key)


def finite(values: Iterable[float]) -> bool:
    return all(isinstance(v, (int, float)) and math.isfinite(v) for v in values)


def immersion(na: float) -> str:
    """The usual immersion of an objective with this NA (SiLA wire values)."""
    if not na:
        return "unknown"
    return "oil" if na >= 1.25 else "water" if na >= 0.95 else "air"
