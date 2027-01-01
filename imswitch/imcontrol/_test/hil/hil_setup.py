"""The setup file at a glance: the parameters that differ between microscopes, as small tables.

Input is the setup file as a dict. ``tables`` and ``others`` return plain text to print.
They show what the file says and judge nothing. "-" means that the file does not have the field.
The report shows nothing else of the file: it also holds passwords, and everyone can download the
report of a CI run. So only fields named here are shown, never a whole section.
To show one more parameter, add its column name to the head of a table and its value to the row.
Only the standard library is needed here, so the tables can also be shown outside the PDF.

What the fields mean: docs/SETUP_JSON_SCHEMA_REFERENCE.md. managerProperties are not explained
there, but in the manager that reads them, e.g. ESP32StageManager.py.
"""


def show(value):
    """A value of the setup file as short text: 0.12159539241750045 is "0.1216"."""
    if value is None or value == "":
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (list, tuple)):
        return ", ".join(map(show, value)) or "-"
    if isinstance(value, float):
        digits = 1 if abs(value) >= 10 else 4
        return f"{value + 0.0:.{digits}f}".rstrip("0").rstrip(".")  # + 0.0 turns -0.0 into 0.0
    return str(value)


def yes_no(value):
    """Some switches are 1 and 0 in the file, others true and false."""
    return None if value is None else bool(value)


def minute(timestamp):
    """2026-11-26T19:59:54 as "2026-11-26 19:59"."""
    return timestamp and str(timestamp)[:16].replace("T", " ")


def devices(setup, section):
    """(name, its fields, its managerProperties) of every device in a section, e.g. "lasers"."""
    for name, device in (setup.get(section) or {}).items():
        yield name, device, device.get("managerProperties") or {}


def motors(setup):
    """Three tables per stage, with one row per axis: how it moves, how it homes, where it may go.

    The names in the file end with the axis, e.g. stepsizeX.
    """
    for name, stage, properties in devices(setup, "positioners"):
        offsets = stage.get("stageOffsets") or {}
        moves, homes, places = [], [], []
        for axis in stage.get("axes") or []:
            moves.append([
                axis, properties.get(f"stepsize{axis}"),
                properties.get(f"speed{axis}", properties.get(f"initialSpeed{axis}")),
                properties.get(f"backlash{axis}"),
                yes_no(properties.get(f"joystickInverted{axis}"))])
            homes.append([
                axis, yes_no(properties.get(f"home{axis}enabled")),
                yes_no(properties.get(f"homeOnStart{axis}")),
                properties.get(f"homeDirection{axis}"),
                properties.get(f"homeEndstoppolarity{axis}"), properties.get(f"homeSpeed{axis}"),
                properties.get(f"homeEndposRelease{axis}")])
            places.append([
                axis, offsets.get(f"stageOffsetPosition{axis}"),
                properties.get(f"transportPosition{axis}"),
                properties.get(f"sampleLoadingPosition{axis}"), properties.get(f"min{axis}"),
                properties.get(f"max{axis}"), yes_no(properties.get(f"limit{axis}enabled")),
                yes_no(properties.get(f"hardLimitsEnabled{axis}"))])
        yield f"Motors of {name}", [
            "Axis", "Step size (µm/step)", "Speed (steps/s)", "Backlash (steps)",
            "Joystick inverted"], moves
        yield f"Homing of {name} (endstop polarity 1: HIGH when pressed)", [
            "Axis", "Homing enabled", "Home when ImSwitch starts", "Home direction",
            "Endstop polarity", "Home speed (steps/s)", "Release after homing"], homes
        yield f"Motor positions of {name} (= position in ImSwitch + stage offset)", [
            "Axis", "Stage offset (µm)", "Transport (µm)", "Sample loading (µm)",
            "Travel from (µm)", "Travel to (µm)", "Travel limit enabled",
            "Endstop stops motor"], places


def objectives(setup):
    """One row per slot. The setup holds one list per parameter, with one value per slot."""
    objective = setup.get("objective") or {}
    fields = {"Name": "objectiveNames", "Magnification": "magnifications", "NA": "NAs",
              "Turret position (µm)": "objectivePositions", "Focus Z (µm)": "zPositions",
              "X, Y offset (µm)": "xyOffsets", "Exposure (ms)": "exposures", "Gain": "gains"}
    lists = [objective.get(field) or [] for field in fields.values()]
    yield "Objectives", ["Slot (from 0)", *fields], [
        [slot, *(values[slot] if slot < len(values) else None for values in lists)]
        for slot in range(max(map(len, lists)))]


def pixel_sizes(setup):
    """One row per calibration. Its key is "<camera>::<objective slot>", or only the camera.

    ImSwitch takes the pixel size from here; ``objective.pixelsizes`` is outdated.
    """
    calibrations = (setup.get("PixelCalibration") or {}).get("affineCalibrations") or {}
    rows = []
    for key, calibration in sorted(calibrations.items()):
        camera, _, slot = key.partition("::")
        metrics = calibration.get("metrics") or {}
        rows.append([camera, slot, metrics.get("scale_x_um_per_pixel"),
                     metrics.get("scale_y_um_per_pixel"), metrics.get("rotation_deg"),
                     minute(calibration.get("timestamp"))])
    yield "Pixel size (negative: the image is flipped on this axis)", [
        "Camera", "Objective slot", "X (µm/pixel)", "Y (µm/pixel)", "Rotation (°)",
        "Calibrated on"], rows


def cameras(setup):
    """The start values are in a block named after the camera's driver, e.g. "hikcam"."""
    rows = []
    for name, camera, properties in devices(setup, "detectors"):
        start = {field: value for block in properties.values() if isinstance(block, dict)
                 for field, value in block.items()}
        rows.append([name, camera.get("managerName"), properties.get("cameraListIndex"),
                     yes_no(properties.get("isRGB")), camera.get("forAcquisition"),
                     start.get("exposure"), start.get("gain"), start.get("blacklevel")])
    yield "Cameras", ["Name", "Driver", "Camera index", "Colour", "For acquisition",
                      "Exposure at start (ms)", "Gain at start", "Black level"], rows


def lights(setup):
    yield "Lights", ["Name", "Driver", "Channel", "Wavelength (nm)", "Highest value", "LEDs in X",
                     "LEDs in Y"], [
        [name, light.get("managerName"), properties.get("channel_index"), light.get("wavelength"),
         light.get("valueRangeMax"), properties.get("Nx"), properties.get("Ny")]
        for section in ("lasers", "LEDs", "LEDMatrixs")
        for name, light, properties in devices(setup, section)]


def focus_lock(setup):
    lock = setup.get("focusLock")
    fields = {"Camera": "camera", "Stage": "positioner", "Laser": "laserName",
              "Laser value": "laserValue", "Kp": "piKp", "Ki": "piKi",
              "Updates per second": "updateFreq"}
    yield "Focus lock", list(fields), [[lock.get(field) for field in fields.values()]] if lock else []


def connections(setup):
    yield "Connections", ["Name", "Driver", "Port", "Baud rate"], [
        [name, device.get("managerName"),
         properties.get("serialport") or properties.get("port") or properties.get("channel"),
         properties.get("baudrate")]
        for name, device, properties in devices(setup, "rs232devices")]


def tables(setup):
    """[(title, column names, rows)], all of them text. What the setup does not have is left out."""
    return [(title, head, [[show(value) for value in row] for row in rows])
            for part in (motors, objectives, pixel_sizes, cameras, lights, focus_lock, connections)
            for title, head, rows in part(setup) if rows]


def others(setup):
    """[(label, value)] of what is no table: a single value, or a list of names."""
    calibration = (setup.get("frameCalibration") or {}).get("result") or {}
    instrument = setup.get("instrument") or {}
    objective = setup.get("objective") or {}
    experiment = setup.get("experiment") or {}
    overviews = (setup.get("overviewRegistration") or {}).values()
    pairs = [("Serial number", instrument.get("serialNumber"))]
    for name, _, properties in devices(setup, "positioners"):
        pairs += [(f"{name}: Z towards the sample", properties.get("zTowardSample")),
                  (f"{name}: Z limit towards the sample (µm)", properties.get("focusCeilingZ"))]
    pairs += [("Turret: home when ImSwitch starts", objective.get("calibrateOnStart")),
              ("Turret: home direction", objective.get("homeDirection")),
              ("Turret: endstop polarity", objective.get("homePolarity")),
              ("Turret: speed (steps/s)", objective.get("moveSpeed")),
              ("XY scan speed (stage units)", experiment.get("scanSpeedXY")),
              ("Measured plates", list(experiment.get("platePlacements") or {})),
              ("Overview camera registered", [
                  f"{overview.get('layoutName')} ({minute(overview.get('createdAt'))})"
                  for overview in overviews]),
              ("FRAME calibration", minute(calibration.get("timestamp"))),
              ("Calibration target", calibration.get("target")),
              ("Active widgets", setup.get("availableWidgets"))]
    return [(label, show(value)) for label, value in pairs]
