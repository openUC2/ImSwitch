"""Setup files from before December 2026: one list per value of an objective, and the calibrations of
the cameras in a block of their own.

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
    return any(key in (setup.get("objective") or {}) for key in _LISTS) \
        or "affineCalibrations" in (setup.get("PixelCalibration") or {})


def convertSetup(setup: dict) -> dict:
    """Brings a setup as read from its file into today's form (in place) and returns it."""
    if isOldSetup(setup):
        objective = setup.get("objective") or {}
        if any(key in objective for key in _LISTS):
            _convertLists(objective)
        _convertCalibrations(setup, objective)
    return setup


def _convertLists(objective: dict):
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


def _convertCalibrations(setup: dict, objective: dict):
    """{"<camera>::<slot>": {affine_matrix, metrics, …}} -> ``cameras`` of that slot's record; the
    camera's entries without a slot -> PixelCalibration.cameras. A camera without a measured affine
    keeps the pixel size from the list of these."""
    slots, others = objective.get("slots", []), {}
    old = (setup.get("PixelCalibration") or {}).get("affineCalibrations") or {}
    overview = (setup.get("experiment") or {}).get("overviewCameraName") or "ObservationCamera"
    for key, entry in old.items():
        camera, _, slot = key.partition("::")
        matrix = (entry or {}).get("affine_matrix")
        if not matrix or camera.isdigit():      # very old entries name no camera: nothing ever read them
            continue
        if slot.isdigit() and int(slot) < len(slots) and camera != overview:
            slots[int(slot)].setdefault("cameras", {})[camera] = matrix
        else:
            others[camera] = matrix
    setup["PixelCalibration"] = {"cameras": others}
    main = next(iter(setup.get("detectors") or {}), None)
    for lens, size in zip(slots, objective.pop("pixelsizes", None) or []):
        if main and size:
            lens.setdefault("cameras", {}).setdefault(main, size)
