"""Setup files from before December 2026: one list per value of an objective, the calibrations of the
cameras in a block of their own, and a Z limit of the stage and one of the SiLA server.

The lists and calibrations become one record per objective (SetupInfo.ObjectiveInfo.slots) when they
are read; the Z limit is worked out from these records. Only that form is written.
"""

_LISTS = {      # the list of old -> the field of the record (stage_limits.Objective)
    "objectiveNames": "name", "magnifications": "magnification", "NAs": "NA", "immersions": "immersion",
    "objectivePositions": "turretA", "zPositions": "focusZ", "xyOffsets": "xyOffset",
    "workingDistances": "workingDistanceMm", "noseDiameters": "noseDiameterMm",
    "exposures": "exposureMs", "gains": "gain",
}


def isOldSetup(setup: dict) -> bool:
    return _hasLists(setup) or any("focusCeilingZ" in block for block in _zBlocks(setup))


def _hasLists(setup: dict) -> bool:
    return any(key in (setup.get("objective") or {}) for key in _LISTS) \
        or "affineCalibrations" in (setup.get("PixelCalibration") or {})


def _zBlocks(setup: dict) -> list:
    """The parts of a setup that held a Z limit: the sila2 block, then the properties of every stage."""
    stages = (setup.get("positioners") or {}).values()
    return [setup.get("sila2") or {}] + [stage["managerProperties"] for stage in stages if "managerProperties" in stage]


def convertSetup(setup: dict) -> dict:
    """Brings a setup as read from its file into today's form (in place) and returns it."""
    if _hasLists(setup):
        objective = setup.get("objective") or {}
        if any(key in objective for key in _LISTS):
            _convertLists(objective)
        _convertCalibrations(setup, objective)
    sila2, *stages = _zBlocks(setup)
    direction = sila2.pop("zTowardSample", None)
    if direction and stages:            # it used to count instead of the stage's own
        stages[0]["zTowardSample"] = direction
    for block in (sila2, *stages):
        block.pop("focusCeilingZ", None)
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
            if entry.get("timestamp"):
                slots[int(slot)].setdefault("calibrated", {})[camera] = entry["timestamp"]
        else:
            others[camera] = matrix
    setup["PixelCalibration"] = {"cameras": others}
    main = next(iter(setup.get("detectors") or {}), None)
    for lens, size in zip(slots, objective.pop("pixelsizes", None) or []):
        if main and size:
            lens.setdefault("cameras", {}).setdefault(main, size)
