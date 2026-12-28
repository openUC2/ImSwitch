"""Setup files from before December 2026: one list per value of an objective.

They become one record per objective (SetupInfo.ObjectiveInfo.slots) when they are read; only that
form is written.
"""

_LISTS = {      # the list of old -> the field of the record (stage_limits.Objective)
    "objectiveNames": "name", "magnifications": "magnification", "NAs": "NA", "immersions": "immersion",
    "objectivePositions": "turretA", "zPositions": "focusZ", "xyOffsets": "xyOffset",
    "workingDistances": "workingDistanceMm", "noseDiameters": "noseDiameterMm",
    "exposures": "exposureMs", "gains": "gain",
}


def isOldSetup(setup: dict) -> bool:
    return any(key in (setup.get("objective") or {}) for key in _LISTS)


def convertSetup(setup: dict) -> dict:
    """Brings a setup as read from its file into today's form (in place) and returns it."""
    if not isOldSetup(setup):
        return setup
    objective = setup["objective"]
    lists = {name: objective.pop(old, None) or [] for old, name in _LISTS.items()}
    slots = [{name: values[k] for name, values in lists.items() if k < len(values) and values[k] is not None}
             for k in range(max(map(len, lists.values())))]
    for lens in slots:
        if not lens.get("focusZ"):          # 0 stood for "never stored"
            lens.pop("focusZ", None)
    guard = objective.pop("guard", None) or {}
    objective.update(slots=slots, holder=guard.get("holder"))
    if "turretClearanceUm" in guard:
        objective["retractUm"] = guard["turretClearanceUm"]
    return setup
