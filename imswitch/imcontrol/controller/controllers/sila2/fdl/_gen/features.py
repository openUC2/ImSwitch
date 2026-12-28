"""FINAL ImSwitch SiLA 2 interface (design board decision): feature definitions.

Run `python3 build.py` in this folder. It writes the com.openuc2 files to the parent folder, copies the
org.silastandard files from sila_base and validates all files.

Example values for startup constraints come from FIXTURE (a FRAME setup snapshot, device frame). A running
server writes the values of its own setup. Every startup constraint carries an XML comment with its source.
"""
from fdl import (UM, NM, MS, S, PCT, DEG, MW, B, R, L, C, ST, E, Opt, Enum, Literal, Real, Int, Bin,
                 Cmd, Prop, TypeDef, Err, feature)

# --------------------------------------------------------------------------------------------- fixture
FIXTURE = dict(
    x=(0, 118000), y=(0, 82000), z=(-5000, 12000),   # setup min<ax>/max<ax>, device frame
    max_rel_z=100, max_z_offset=200, max_af_range=200,
    detectors=["WidefieldCamera"], exposure=(0.03, 2000), gain=(0, 23.9),
    sources=["LED", "LED Matrix Ring", "LED Matrix DPC"], max_intensity=100, max_on_s=600,
    slots=[1, 2], objective_keys=["1", "2"], max_edge=4096,
    labware=["corning_384_wellplate_112ul_flat", "greiner_96_wellplate_650ul_uclear",
             "corning_96_wellplate_360ul_flat", "dep_chip_8x6_uc2", "ibidi_8well_chambered_coverslip",
             "corning_6_wellplate_16.8ml_flat", "corning_24_wellplate_3.4ml_flat",
             "corning_12_wellplate_6.9ml_flat", "ibidi_8well_muslide_high", "corning_48_wellplate_1.6ml_flat",
             "ropod_2slides_uc2", "slide_4x_histosample_heidstar"],
    footprint=(160000, 85480), half_well=40000,
    max_positions=10000, max_images=20000, max_channels=8,
    max_binary=134217728, max_export_part=33554432, run_retention=500, binnings=[1, 2, 4],
)
F = FIXTURE
SINGLE = ("Execution mode SINGLE, with the server-wide motion reservation: a second motion command from any "
          "feature, also a repeat of this command, gets InstrumentBusy at initiation. A cancel through "
          "CancelController ends the execution with an undefined error on CDK 0.18; call Stop, StopRun or StopAll "
          "for a defined outcome. The reservation stays held until the hardware stands still.")
OUT_DEPTH = ("OutputBitDepth", "Output Bit Depth", "Bits per sample of the returned image. 16: the raw camera "
             "values, unchanged. 8: the raw values scaled linearly from the camera range (0 to 2^BitDepth - 1) to "
             "0 to 255, for display or small transfers. OME-XML records the type and the scaling.")
OUT_EDGE = ("MaximalEdgeLength", "Maximal Edge Length", "Longest side of the returned image in pixels. A larger image "
            "is reduced by the mean of n x n pixel blocks, with n the smallest integer that fits the image in this "
            "length. The OME-XML pixel size is multiplied by n. The upper bound returns every camera frame at full "
            "size.")


def out_params():
    """D4: the commands that return pixels take the bit depth and the maximum size, with constraints."""
    return [E(*OUT_DEPTH, Int(Set=[8, 16])),
            E(*OUT_EDGE, Int(MinimalInclusive=64, MaximalInclusive=F["max_edge"],
                             _dyn="longest edge of the largest acquisition camera frame (detector shape)"))]


SINGLE_NOMOTION = ("Execution mode SINGLE; a second call while one runs gets InstrumentBusy at initiation.")
LOCKED = "Protected by the workcell lock."
UNLOCKED = "Not protected by the workcell lock: any client can call it."

# --------------------------------------------------------------------------------------------- errors
ERRORS = {
    "InstrumentBusy": ("Instrument Busy", "Another operation uses the microscope: a SiLA command (also a running "
                       "execution of this same command), a job, an experiment, or an operation from the ImSwitch "
                       "user interface or HTTP API. The server refuses the command at initiation, before anything "
                       "moves. The message lists the busy reasons. Wait until "
                       "InstrumentController.BusyReasons is empty, or call StopAll."),
    "HandoverInProgress": ("Handover In Progress", "A labware hand-over is open, or the hand-over needs recovery. "
                           "Between PrepareForInput or PrepareForOutput and LabwareDelivered or LabwareRemoved, no "
                           "command can move the stage or switch light on. Complete the hand-over. After ResetHandover, "
                           "call Home first."),
    "NotHomed": ("Not Homed", "The stage was not homed since ImSwitch started, and the setup requires homing "
                 "(sila2.requireHoming, default true on a real stage). Device-frame coordinates have a defined zero "
                 "only after homing. Call StageController.Home."),
    "TravelLimitsNotSet": ("Travel Limits Not Set", "The setup has no enabled travel limit for an axis of this move, "
                           "and sila2.requireTravelLimits is true (default on a real stage). Run the FRAME travel "
                           "calibration or set the limits in the setup. An operator must fix this."),
    "StageLimitReached": ("Stage Limit Reached", "ImSwitch refused the move at execution because the target is "
                          "outside the current travel limits or past FocusCeiling. This can happen when the limits "
                          "changed after the command started. The message gives the reason. Read TravelLimits, "
                          "FocusCeiling and InstrumentController.ConstraintRevision of this server."),
    "FocusSafetyLimit": ("Focus Safety Limit", "The Z target is beyond the reference focus plus sila2.focusMargin "
                         "toward the sample. The reference is the taught plate focus for the objective in the beam, "
                         "else the stored focus of the objective. Teach the focus again or use a smaller Z offset."),
    "FocusGuardNotSet": ("Focus Guard Not Set", "This real stage has no Z limit (StageController.FocusCeiling is "
                         "empty): no focus of an objective is stored, the Z direction toward the sample is not known, "
                         "or the lens protection is off. Z motion toward the sample is refused. Z motion away from "
                         "the sample (RetractFocus) is allowed. An operator must store the focus of the objectives."),
    "CollisionProtectionNotArmed": ("Collision Protection Not Armed", "The setup requires an armed collision sensor "
                                    "(sila2.requireCollisionProtection) for Z motion toward the sample, and the "
                                    "sensor is not armed."),
    "CollisionDetected": ("Collision Detected", "The collision sensor tripped during the command. The axes stopped. "
                          "Stop the workflow, keep the labware in place and notify an operator."),
    "MotionFailed": ("Motion Failed", "ImSwitch or the firmware refused or did not complete the move. The message "
                     "gives the ImSwitch reason."),
    "CommandStopped": ("Command Stopped", "Stop or StopAll stopped the command before it completed. The axes stand "
                       "still. Read Position before a relative move."),
    "HomingFailed": ("Homing Failed", "An axis did not reach its endstop, or frame homing reported an error. The "
                     "message gives the axis and the ImSwitch reason."),
    "StopIncomplete": ("Stop Incomplete", "The hardware did not confirm the stop within the wait time. The message "
                       "names the parts that did not confirm. Treat the instrument as not safe and notify an operator."),
    "ObjectiveChangeFailed": ("Objective Change Failed", "The turret did not reach the slot, or ImSwitch reported an "
                              "error for the objective move. The message gives the ImSwitch reason."),
    "ObjectiveFocusNotTaught": ("Objective Focus Not Taught", "A focus correction needs a stored focus for the current "
                                "and for the target objective, taught on the same plate in this ImSwitch session. "
                                "Teach both foci with TeachingService.TeachObjectiveFocus, or set FocusCorrection "
                                "to false."),
    "FocusDifferenceTooLarge": ("Focus Difference Too Large", "The difference of the stored foci of the 2 objectives "
                                "is larger than sila2.maxObjectiveFocusDifference. A stale difference can drive the "
                                "objective into the sample. Teach both foci again on the same spot."),
    "CameraNotReady": ("Camera Not Ready", "The camera is a placeholder (the real camera did not open) or its stream "
                       "stalled. Images would be fake or missing. Restart ImSwitch or check the camera."),
    "IlluminationFault": ("Illumination Fault", "A light source did not confirm the requested state. The message "
                          "names the source and the ImSwitch reason."),
    "AutofocusFailed": ("Autofocus Failed", "The focus sweep found no valid sharpness peak. Z is back at the start "
                        "position. Retry with a larger range or another channel, or skip the sample."),
    "NoSampleFound": ("No Sample Found", "The sample search found no clear focus peak in the search window. Z is "
                      "back at the start position."),
    "PlateNotPlaced": ("Plate Not Placed", "The labware has no taught placement on the stage. Teach it with "
                       "TeachingService.TeachPlatePlacement."),
    "PlateFocusNotTaught": ("Plate Focus Not Taught", "The labware has no taught focus for the objective in the beam. "
                            "Teach it with TeachingService.TeachPlateFocus, or use another Z reference."),
    "PlacementOutOfTolerance": ("Placement Out Of Tolerance", "The measured points do not fit the labware "
                                "definition: the measured well spacing differs by more than 5 % from the nominal "
                                "pitch. Measure the wells again."),
    "PixelSizeNotCalibrated": ("Pixel Size Not Calibrated", "The objective in the beam has no calibrated pixel size. "
                               "ImageWells always needs it; the other imaging commands need it when "
                               "sila2.requirePixelSizeCalibration is true (default on a real stage), because a wrong "
                               "pixel size silently corrupts stitching and measurements. Calibrate the objective."),
    "NoLabwareOnStage": ("No Labware On Stage", "The setup requires a plate for imaging (sila2.requirePlateForImaging) "
                         "and no labware came through a hand-over."),
    "AcquisitionFailed": ("Acquisition Failed", "The run ended with an error. The images written before the error "
                          "stay readable. The message starts with the RunId. Read the run with "
                          "RunDataController.GetRun."),
    "AcquisitionStopped": ("Acquisition Stopped", "StopRun or StopAll stopped the run. The files are closed and the "
                           "images written so far stay readable. The message starts with the RunId."),
    "StorageFull": ("Storage Full", "The data folder has not enough free space for the run. Delete runs or change "
                    "the data folder."),
    "DuplicateRequest": ("Duplicate Request", "A run with the same ClientRequestId is running. The message gives its "
                         "RunId. Follow it with RunDataController.ActiveRun. A run with the same ClientRequestId that "
                         "has ended is not an error: the command returns that run in its terminal state."),
    "DeadlineExceeded": ("Deadline Exceeded", "The run or job took longer than MaximumDuration. The server stopped "
                         "the hardware, switched the light off and closed the files. The message starts with the RunId."),
    "LoadingPositionNotTaught": ("Loading Position Not Taught", "No loading position is taught. Teach it with "
                                 "TeachingService.TeachLoadingPosition."),
    "UnknownRun": ("Unknown Run", "No run with this RunId exists on the instrument."),
    "ImageNotAvailable": ("Image Not Available", "The run has no image with this index, or the image is not written "
                          "yet. Read ImagesStored of the run."),
    "NoEndedRun": ("No Ended Run", "No run has ended on the instrument yet. RunDataController.LastEndedRun is empty."),
    "RunEvicted": ("Run Evicted", "The run had Retention Evictable and the server deleted its images after "
                   "RetainedUntil. The run summary stays readable with GetRun; its images do not."),
    "PreparedExpired": ("Prepared Expired", "The prepared export or stitched image is unknown or expired "
                        "(sila2.preparedLifetime, default 600 s after preparation). Call the Prepare command again."),
    "RunStillRunning": ("Run Still Running", "The command needs a run that has ended. Wait until the run state is "
                        "not Running."),
    "RunNotDeletable": ("Run Not Deletable", "Only runs that a SiLA client started can be deleted over SiLA."),
    "ResultTooLarge": ("Result Too Large", "The result would be larger than sila2.maxBinaryBytes. The server checks "
                       "the size before it reads pixels. Fetch single images, a higher pyramid level or export parts."),
    "TransferBacklogFull": ("Transfer Backlog Full", "The binaries that clients did not download yet exceed "
                            "sila2.maxPendingBinaryBytes. Retryable: download or delete pending binaries, or wait "
                            "until they expire (60 s), then call again."),
    "DownloadTimedOut": ("Download Timed Out", "The client did not download a binary within its lifetime. The server "
                         "deleted it and ended the command. The message gives the offset to continue with."),
    "UnknownJob": ("Unknown Job", "No saved job with this name exists. Read JobController.Jobs."),
    "JobInvalid": ("Job Invalid", "The job or its parameters failed the ImSwitch job validation. The message lists "
                   "the findings."),
    "StepsNotAcknowledged": ("Steps Not Acknowledged", "The job has ask-first steps (homing, objective change, pumps, "
                             "valves, serial commands, scripts) that AcknowledgedSteps does not list. The message "
                             "names them."),
    "JobFailed": ("Job Failed", "The job ended with an error. The message starts with the RunId and gives the step."),
    "JobAborted": ("Job Aborted", "AbortJob or StopAll ended the job. The message starts with the RunId."),
    "NoQuestionPending": ("No Question Pending", "No job waits for an answer."),
    "NoJobRunning": ("No Job Running", "No job runs or is paused."),
    "StateChanged": ("State Changed", "The hand-over state is not the expected state. Read HandoverState and retry."),
}


def errs(*names):
    for n in names:
        assert n in ERRORS, n
    return list(names)


MOTION = ["InstrumentBusy", "HandoverInProgress", "NotHomed", "TravelLimitsNotSet", "StageLimitReached",
          "MotionFailed", "CommandStopped"]
ZTOWARD = ["FocusSafetyLimit", "FocusGuardNotSet", "CollisionProtectionNotArmed", "CollisionDetected"]


def build(ident, display, desc, items, category):
    """Add the definitions of every error that a command or property uses."""
    used = []
    for it in items:
        e = it[8] if it[0] == "Command" else (it[6] if it[0] == "Property" else ())
        for n in e:
            if n not in used:
                used.append(n)
    items = list(items) + [Err(n, *ERRORS[n]) for n in used]
    return feature(ident, display, desc, items, category=category)


# --------------------------------------------------------------------------------------------- shared shapes
def lim(lo, hi, src, unit=UM):
    return Real(unit, MinimalInclusive=lo, MaximalInclusive=hi, _dyn=src)


def axis_x():
    return lim(F["x"][0], F["x"][1], "setup minX/maxX, device frame, when limitXenabled; else sila2.fallbackTravel")


def axis_y():
    return lim(F["y"][0], F["y"][1], "setup minY/maxY, device frame, when limitYenabled; else sila2.fallbackTravel")


def axis_z_target():
    return lim(F["z"][0], F["z"][1], "setup minZ/maxZ, device frame, when limitZenabled; else sila2.fallbackTravel")


def stage_position_def():
    return TypeDef("StagePosition", "Stage Position",
                   "A read-back stage position in the device frame of ImSwitch: motor position times step size, with "
                   "the zero defined by homing. It does not change when an operator changes the stage offset. "
                   "StageController.ZTowardSample gives the Z direction toward the sample (positive on a FRAME "
                   "stand). The objective turret is not part of this type: ObjectiveController.TurretPosition "
                   "reports it.",
                   ST(E("X", "X", "Position along X.", Real(UM)),
                      E("Y", "Y", "Position along Y.", Real(UM)),
                      E("Z", "Z", "Focus position.", Real(UM))))


def channel_settings_def():
    return TypeDef("ChannelSettings", "Channel Settings",
                   "One image channel: the light source, its intensity, and the camera settings for the exposure. "
                   "The light is on only during the exposure of this channel. The server builds this type at start "
                   "with the names and ranges of the running setup.",
                   ST(E("Illumination", "Illumination", "Light source of the channel. LED-matrix channels are sources "
                        "too. Laser channels that drive pumps or valves are not light sources.",
                        C(B("String"), Set=F["sources"],
                          _dyn="lasers (without pump/valve channels) + LEDs + LED-matrix channels of getHardwareParameters")),
                      E("Intensity", "Intensity", "Intensity in percent of the native range of the source "
                        "(valueRangeMin to valueRangeMax). A validator refuses a value above the IntensityCap of "
                        "the source.", Real(PCT, MinimalExclusive=0, MaximalInclusive=F["max_intensity"],
                                            _dyn="highest IntensityCap over all sources (sila2.maxIntensityPercent)")),
                      E("ExposureTime", "Exposure Time", "Exposure time of the camera. The constraint is the union "
                        "over all acquisition cameras; a validator checks the range of the selected camera.",
                        lim(F["exposure"][0], F["exposure"][1], "union of exposure valueMin/valueMax over acquisition cameras", MS)),
                      E("Gain", "Gain", "Camera gain in the native scale of the camera driver. "
                        "CameraController.Detectors gives the scale and the range per camera.",
                        Real(None, MinimalInclusive=F["gain"][0], MaximalInclusive=F["gain"][1],
                             _dyn="union of gain valueMin/valueMax over acquisition cameras"))))


def channel_record_def():
    return TypeDef("ChannelRecord", "Channel Record",
                   "The channel settings that the server used for one image. Output type: it has no setup-dependent "
                   "constraint, so a run from an earlier setup always serializes.",
                   ST(E("Illumination", "Illumination", "Name of the light source.", C(B("String"), MaximalLength=128)),
                      E("Intensity", "Intensity", "Intensity in percent of the native range of the source.",
                        Real(PCT, MinimalInclusive=0, MaximalInclusive=100)),
                      E("NativeIntensity", "Native Intensity", "The value that ImSwitch sent to the source (a DAC or "
                        "PWM count, or a driver value). It has no unit; IlluminationSource.NativeScale says what it "
                        "means.", B("Real")),
                      E("ExposureTime", "Exposure Time", "Exposure time.", Real(MS, MinimalInclusive=0)),
                      E("Gain", "Gain", "Camera gain in the native scale of the camera.", B("Real")),
                      E("ExcitationWavelength", "Excitation Wavelength", "Center wavelength of the source. Empty for "
                        "white light or when the setup does not declare it.", Opt(Real(NM, MinimalExclusive=0)))))


RUN_ID = C(B("String"), Pattern="[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}")
CLIENT_REQ = C(B("String"), Pattern="[A-Za-z0-9._:\\-]{0,64}")
LABEL = C(B("String"), MaximalLength=64)
WELL = C(B("String"), Pattern="[A-Z]{1,2}([1-9]|[1-4][0-9])")
IMAGE_INDEX = Int(MinimalInclusive=0, MaximalInclusive=F["max_images"] - 1, _dyn="sila2.maxImagesPerRun - 1")
RUN_STATES = ["Running", "Paused", "Stopping", "Completed", "Failed", "Stopped", "Interrupted", "Unknown"]
RUN_KINDS = ["Snapshot", "Positions", "PlatePositions", "Wells", "Job", "Experiment", "Unknown"]
ORIGINS = ["SiLA", "HTTP", "UI", "Job", "Unknown"]


def image_record_def():
    return TypeDef("ImageRecord", "Image Record",
                   "Metadata of one stored image (one plane of one channel at one position). The image itself is in "
                   "the run on the instrument; RunDataController.FetchImage returns it as OME-TIFF.",
                   ST(E("RunId", "Run ID", "The run that holds the image.", RUN_ID),
                      E("ImageIndex", "Image Index", "Index of the image in the run, from 0, without gaps, in the "
                        "order of acquisition.", Int(MinimalInclusive=0)),
                      E("PositionIndex", "Position Index", "Index of the position in the request, from 0.",
                        Int(MinimalInclusive=0)),
                      E("Label", "Label", "The label of the position from the request. Empty when the client gave none.",
                        LABEL),
                      E("Well", "Well", "Well name for a plate run. Empty list for a stage-frame run.", Opt(WELL)),
                      E("Field", "Field", "Field of the well grid as column and row index from 0. Empty list when the "
                        "run has no field grid.",
                        Opt(ST(E("Column", "Column", "Field column index.", Int(MinimalInclusive=0)),
                               E("Row", "Row", "Field row index.", Int(MinimalInclusive=0))))),
                      E("ChannelIndex", "Channel Index", "Index of the channel in the request, from 0.",
                        Int(MinimalInclusive=0, MaximalInclusive=7)),
                      E("ZIndex", "Z Index", "Index of the plane in the Z stack, from 0. 0 without a Z stack.",
                        Int(MinimalInclusive=0)),
                      E("Channel", "Channel", "Channel settings of the exposure.", R("ChannelRecord")),
                      E("Position", "Position", "Stage position at the exposure, read back, device frame.",
                        R("StagePosition")),
                      E("FocusOutcome", "Focus Outcome", "Result of the autofocus at this position.",
                        Enum(["NotRun", "Succeeded", "Failed", "Unknown"])),
                      E("Width", "Width", "Image width in pixels.", Int(MinimalInclusive=1)),
                      E("Height", "Height", "Image height in pixels.", Int(MinimalInclusive=1)),
                      E("BitDepth", "Bit Depth", "Significant bits per pixel of the raw frame.",
                        Int(MinimalInclusive=1, MaximalInclusive=32)),
                      E("SamplesPerPixel", "Samples Per Pixel", "1 for a monochrome image, 3 for an RGB image of a "
                        "color camera. An RGB image is one channel with interleaved samples.", Int(Set=[1, 3])),
                      E("Binning", "Binning", "Camera binning at the exposure, the same in X and Y.",
                        Int(MinimalInclusive=1)),
                      E("PixelSize", "Pixel Size", "Pixel size in the sample plane: calibrated pixel size of the "
                        "objective in the beam at the exposure, times Binning. Empty when the objective has no "
                        "calibrated pixel size.", Opt(Real(UM, MinimalExclusive=0))),
                      E("DisplayMinimum", "Display Minimum", "Lower end of the display window of the JPEG preview: "
                        "the 0.1 percentile of the raw pixel values. The OME-Zarr store has the same window. No unit.",
                        B("Real")),
                      E("DisplayMaximum", "Display Maximum", "Upper end of the display window: the 99.9 percentile "
                        "of the raw pixel values. No unit.", B("Real")),
                      E("Objective", "Objective", "Turret slot of the objective in the beam. Empty when unknown.",
                        Opt(Int(MinimalInclusive=1))),
                      E("AcquiredAt", "Acquired At", "Time of the exposure.", B("Timestamp"))))


def labware_reference_def():
    return TypeDef("LabwareReference", "Labware Reference",
                   "The labware that a run used.",
                   ST(E("LoadName", "Load Name", "Labware definition (load name) of ImSwitch that the run used. "
                        "Empty for a stage-frame run without a plate.", C(B("String"), MaximalLength=128)),
                      E("LabwareType", "Labware Type", "Labware type that the scheduler gave in PrepareForInput. "
                        "Empty when the labware did not come through a SiLA hand-over.",
                        C(B("String"), MaximalLength=256)),
                      E("LabwareUniqueId", "Labware Unique ID", "Labware identifier that the scheduler gave in "
                        "PrepareForInput, for example a barcode. Empty when not known.",
                        C(B("String"), MaximalLength=256))))


def run_summary_def():
    return TypeDef("RunSummary", "Run Summary",
                   "State and counts of one run. Every acquisition and every job that takes images makes a run. "
                   "The run is stored on the instrument as OME-Zarr below the data folder and is identified by its "
                   "RunId only. No element is a file system path.",
                   ST(E("RunId", "Run ID", "Server-generated identifier of the run (UUID version 4).", RUN_ID),
                      E("RunSequence", "Run Sequence", "Server counter of runs, persisted in the run index. A larger "
                        "value is a newer run. Run lists and LastEndedRun use it for ordering, because the Raspberry "
                        "Pi clock can jump at the first time synchronization after boot.", Int(MinimalInclusive=1)),
                      E("ClientRequestId", "Client Request ID", "The ClientRequestId of the request. Empty when the "
                        "client gave none.", CLIENT_REQ),
                      E("Label", "Label", "The RunLabel of the request. Empty when the client gave none.", LABEL),
                      E("Kind", "Kind", "The command or source that made the run.", Enum(RUN_KINDS)),
                      E("Origin", "Origin", "The interface that started the run.", Enum(ORIGINS)),
                      E("State", "State", "Run state. Completed means that all images are written and all files "
                        "are closed. Interrupted means that ImSwitch stopped while the run was active.",
                        Enum(RUN_STATES)),
                      E("StartedAt", "Started At", "Start time.", B("Timestamp")),
                      E("EndedAt", "Ended At", "End time. Empty while the run is active.", Opt(B("Timestamp"))),
                      E("PositionsTotal", "Positions Total", "Number of positions in the request.",
                        Int(MinimalInclusive=0)),
                      E("PositionsDone", "Positions Done", "Number of positions with all images written.",
                        Int(MinimalInclusive=0)),
                      E("ImagesExpected", "Images Expected", "Number of images that the request asks for.",
                        Int(MinimalInclusive=0)),
                      E("ImagesStored", "Images Stored", "Number of images written so far. Image indices 0 to "
                        "ImagesStored - 1 can be fetched.", Int(MinimalInclusive=0)),
                      E("Labware", "Labware", "Labware of the run. Empty for a run without labware.",
                        Opt(R("LabwareReference"))),
                      E("Objective", "Objective", "Turret slot of the objective. Empty when unknown.",
                        Opt(Int(MinimalInclusive=1))),
                      E("PixelSize", "Pixel Size", "Calibrated pixel size. Empty when not calibrated.",
                        Opt(Real(UM, MinimalExclusive=0))),
                      E("PerImageAccess", "Per Image Access", "True when the run has an image index, so that "
                        "ListImages, FetchImage and FetchImages work. Runs of jobs and of the ImSwitch user interface "
                        "can have false; then PrepareExport and FetchExportPart are the only access.", B("Boolean")),
                      E("Retention", "Retention", "Keep: the run stays until a client deletes it. Evictable: the "
                        "server may delete the images after RetainedUntil.", Enum(["Keep", "Evictable", "Unknown"])),
                      E("RetainedUntil", "Retained Until", "Earliest time at which the server may delete the images "
                        "of an Evictable run. Empty for Keep.", Opt(B("Timestamp"))),
                      E("Orientation", "Orientation", "Image orientation relative to the stage axes, from the sign of "
                        "the calibrated pixel scale of the objective. A client that stitches or overlays tiles needs "
                        "it. Empty when the objective has no affine calibration.",
                        Opt(ST(E("FlipX", "Flip X", "True when image columns run against stage X.", B("Boolean")),
                               E("FlipY", "Flip Y", "True when image rows run against stage Y.", B("Boolean"))))),
                      E("DataUrl", "Data URL", "HTTP URL of the run folder on the ImSwitch server, for clients in "
                        "the instrument network. Empty list unless the setup sets sila2.publishHttpUrl. The ImSwitch "
                        "HTTP server has no authentication; the SiLA fetch commands are the supported path.",
                        Opt(C(B("String"), Pattern="https?://\\S+/imswitch/data/\\S+"))),
                      E("Errors", "Errors", "Errors and warnings of the run, in order.",
                        L(ST(E("Code", "Code", "Error code.", Enum(["AcquisitionFailed", "AutofocusFailed",
                                                                 "PositionSkipped", "CameraNotReady",
                                                                 "StorageFull", "Stopped", "Cancelled",
                                                                 "DeadlineExceeded", "Interrupted", "Other"])),
                             E("Message", "Message", "Text for operators.", C(B("String"), MaximalLength=2048)))))))


def busy_errs(*extra):
    return errs("InstrumentBusy", "HandoverInProgress", *extra)


# ============================================================================ StageController
def stage():
    retract = E("RetractFocus", "Retract Focus", "True moves Z to SafeFocusPosition before the XY move and leaves "
                "it there. Use it for long moves over the rim of a plate.", B("Boolean"))
    pos_resp = E("Position", "Position", "Stage position after the move.", R("StagePosition"))
    items = [
        Prop("Position", "Position", "Current stage position, device frame. The server sends a value when an axis "
             "moved by 0.1 µm or more, at most 10 times per second, from one shared publisher for all subscribers.",
             True, R("StagePosition")),
        Prop("StageOffset", "Stage Offset", "Stage offset of the ImSwitch user frame, for information: user frame = "
             "device frame - offset. The ImSwitch user interface shows the user frame. SiLA uses the device frame, "
             "so an offset change moves no SiLA coordinate and changes no constraint.", True,
             ST(E("X", "X", "Offset along X.", Real(UM)), E("Y", "Y", "Offset along Y.", Real(UM)),
                E("Z", "Z", "Offset along Z.", Real(UM)))),
        Prop("TravelLimits", "Travel Limits", "Current travel limits per axis, device frame. Only axes with enabled "
             "limits are listed. The same values are the MinimalInclusive and MaximalInclusive constraints of the "
             "move parameters. After a travel calibration the server replaces these constraints in place, when no "
             "motion command holds the motion reservation, and increments InstrumentController.ConstraintRevision. "
             "Until then the live validators already use the new values.", True,
             L(R("TravelLimit"))),
        Prop("ZTowardSample", "Z Toward Sample", "Z direction that moves the objective toward the sample "
             "(stage property zTowardSample; positive on a FRAME stand). Changes only with the setup or a FRAME "
             "calibration.", False,
             Enum(["Positive", "Negative", "Unknown"])),
        Prop("FocusCeiling", "Focus Ceiling", "Z that no command passes toward the sample at the present place, "
             "device frame. ImSwitch works it out from the stored focus and the working distance of the objectives "
             "on the turret, the height and tilt of the sample and its holder, and enforces it for every interface. "
             "It changes with the position and with the objective in the beam. Empty list when there is none; then Z "
             "motion toward the sample on a real stage raises FocusGuardNotSet.", False, Opt(Real(UM))),
        Prop("FocusMargin", "Focus Margin", "Largest distance beyond the reference focus toward the sample "
             "(sila2.focusMargin).", False, Real(UM, MinimalInclusive=0)),
        Prop("ReferenceFocus", "Reference Focus", "The focus that the Z validators use now: the taught plate focus "
             "of the labware on the stage for the objective in the beam, else the stored focus of that objective. "
             "Empty list when neither is taught. Changes with an objective change or a teaching command.", True,
             Opt(Real(UM))),
        Prop("SafeFocusPosition", "Safe Focus Position", "Z position away from the sample for retracts, objective "
             "changes and hand-overs, device frame: where ImSwitch takes the objectives back to before the turret "
             "turns, else the end of the Z travel away from the sample. It changes with the height of the sample.",
             False, Real(UM)),
        Prop("MaximumRelativeZ", "Maximum Relative Z", "Largest MoveFocusBy distance (sila2.maxRelativeZ).", False,
             Real(UM, MinimalExclusive=0)),
        Prop("HomingState", "Homing State", "Homing state since ImSwitch started. The server tracks it from the "
             "result of Home, not from the ImSwitch flag that is set when a homing starts.", True,
             Enum(["NotHomed", "Homing", "Homed", "Failed", "Unknown"])),
        Cmd("MoveTo", "Move To", f"Move the stage to an absolute X and Y position, device frame. Z does not move, "
            f"unless RetractFocus is true. {SINGLE} {LOCKED}", True,
            params=[E("X", "X", "Target along X.", axis_x()), E("Y", "Y", "Target along Y.", axis_y()), retract],
            responses=[pos_resp], errors=errs(*MOTION, "CollisionDetected")),
        Cmd("MoveBy", "Move By", f"Move the stage by a distance in X and Y. A validator adds the distance to the "
            f"current position (read under the motion lock) and refuses a target outside the travel limits. "
            f"{SINGLE} {LOCKED}", True,
            params=[E("X", "X", "Distance along X.",
                      lim(-(F['x'][1] - F['x'][0]), F['x'][1] - F['x'][0], "+/- travel span of X (max - min)")),
                    E("Y", "Y", "Distance along Y.",
                      lim(-(F['y'][1] - F['y'][0]), F['y'][1] - F['y'][0], "+/- travel span of Y (max - min)"))],
            responses=[pos_resp], errors=errs(*MOTION, "CollisionDetected")),
        Cmd("MoveFocusTo", "Move Focus To", f"Move Z to an absolute position, device frame. The constraint is the Z "
            f"travel range. A validator refuses a target past FocusCeiling, a target beyond the reference focus "
            f"plus sila2.focusMargin toward the sample, and a target toward the sample from the current Z when the "
            f"objective has no stored focus. Moves away from the sample need only the travel limits. "
            f"{SINGLE} {LOCKED}", True,
            params=[E("Z", "Z", "Target focus position.", axis_z_target())],
            responses=[pos_resp], errors=errs(*MOTION, *ZTOWARD)),
        Cmd("MoveFocusBy", "Move Focus By", f"Move Z by a distance. A validator checks current Z + distance "
            f"against the travel limits, FocusCeiling and the reference focus. {SINGLE} {LOCKED}", True,
            params=[E("Z", "Z", "Distance along Z. Positive moves toward the sample on a stand with "
                      "ZTowardSample positive.",
                      lim(-F["max_rel_z"], F["max_rel_z"], "+/- sila2.maxRelativeZ (default 100 µm)"))],
            responses=[pos_resp], errors=errs(*MOTION, *ZTOWARD)),
        Cmd("RetractFocus", "Retract Focus", f"Move Z away from the sample to SafeFocusPosition. Allowed also when "
            f"the focus guard is not set and during hand-over recovery. {SINGLE} {LOCKED}", True,
            responses=[pos_resp], errors=errs("InstrumentBusy", "MotionFailed", "CommandStopped")),
        Cmd("Home", "Home", f"Home the given axes at their endstops. When X or Y homes, Z first moves away from the "
            f"sample: to SafeFocusPosition when Z is homed, else by homing Z. Home ends the RecoveryRequired state of "
            f"a hand-over. {SINGLE} {LOCKED}", True,
            params=[E("Axes", "Axes", "Axes to home.",
                      C(L(Literal(["X", "Y", "Z"])), MinimalElementCount=1, MaximalElementCount=3))],
            responses=[pos_resp], errors=errs("InstrumentBusy", "HomingFailed", "CommandStopped", "CollisionDetected")),
        Cmd("Stop", "Stop", f"Stop all axes at once. Running motion commands end with CommandStopped. Returns after "
            f"the axes stand still. Idempotent: safe to call at any time, also when nothing moves and during a "
            f"hand-over. {UNLOCKED}", False,
            responses=[E("WasMoving", "Was Moving", "True when an axis was moving.", B("Boolean"))],
            errors=errs("StopIncomplete")),
        stage_position_def(),
        TypeDef("TravelLimit", "Travel Limit", "Travel range of one axis, device frame.",
                ST(E("Axis", "Axis", "Axis.", Literal(["X", "Y", "Z"])),
                   E("Minimum", "Minimum", "Smallest allowed position.", Real(UM)),
                   E("Maximum", "Maximum", "Largest allowed position.", Real(UM)))),
    ]
    return build("StageController", "Stage Controller",
                 "XY stage and focus drive of the microscope: position, travel limits, Z safety, moves, homing and "
                 "stop. All coordinates are in the device frame of ImSwitch. Move parameters carry the travel limits "
                 "as MinimalInclusive and MaximalInclusive constraints that the server sets at start from the setup "
                 "and replaces in place after a travel calibration. Every command that moves runs as an observable "
                 "command with a server-wide motion reservation, so a second motion command from any feature gets "
                 "InstrumentBusy at initiation. Z has its own commands; MoveTo and MoveBy never move Z toward the "
                 "sample.", items, "microscopy.stage")


# ============================================================================ ObjectiveController
def objective():
    items = [
        Prop("Objectives", "Objectives", "The objectives of the turret with their optics and stored focus. "
             "Observable, because teaching the focus or a calibration changes the values.", True, L(R("Objective"))),
        Prop("CurrentObjective", "Current Objective", "The objective in the beam and the turret state.", True,
             ST(E("Slot", "Slot", "Turret slot in the beam. Empty while the turret moves or when unknown.",
                  Opt(Int(MinimalInclusive=1))),
                E("State", "State", "Turret state.", Enum(["InPosition", "Moving", "Unknown"])))),
        Prop("TurretPosition", "Turret Position", "Raw position of the turret axis (ImSwitch axis A), read back, for "
             "a digital twin. Clients act on slots, not on this value. Empty list on a stand without an A axis. "
             "The unit is to be verified on the FRAME (stepsizeA); until then the value is the ImSwitch A position.",
             True, Opt(Real(UM))),
        Cmd("MoveToObjective", "Move To Objective", f"Change the objective. The server switches the light off, "
            f"moves Z to the safe focus position, turns the turret, and then, with FocusCorrection, moves Z to the "
            f"stored focus of the new objective from the safe side. Without FocusCorrection, Z stays at the safe "
            f"position. The camera exposure and gain of the objective are set on arrival. {SINGLE} {LOCKED}", True,
            params=[E("Objective", "Objective", "The objective to move into the beam. When every slot has a unique "
                      "name in objective.objectiveNames (not empty, not \"No Name\"), the value is that name. "
                      "Otherwise it is the slot number as text, from 1. Objectives[].Key gives the value per slot. "
                      "One tested server function maps it to the ImSwitch objective index "
                      "(docs/OBJECTIVE_INDEXING_CONVENTION.md).",
                      C(B("String"), Set=F["objective_keys"],
                        _dyn="objective.objectiveNames when all are unique and named, else \"1\" to \"N\"")),
                    E("FocusCorrection", "Focus Correction", "True moves Z to the stored focus of the new objective. "
                      "Needs a stored focus for both objectives from the same plate in this session, and a "
                      "difference not larger than sila2.maxObjectiveFocusDifference.", B("Boolean"))],
            responses=[E("Slot", "Slot", "Slot in the beam after the change.", Int(MinimalInclusive=1)),
                       E("Objective", "Objective", "Key of the objective in the beam (Objectives[].Key).",
                         C(B("String"), MaximalLength=128)),
                       E("FocusCorrected", "Focus Corrected", "True when Z moved to the stored focus.", B("Boolean")),
                       E("Position", "Position", "Stage position after the change.", R("StagePosition"))],
            errors=errs("InstrumentBusy", "HandoverInProgress", "NotHomed", "ObjectiveChangeFailed",
                        "ObjectiveFocusNotTaught", "FocusDifferenceTooLarge", "FocusSafetyLimit", "CommandStopped",
                        "CollisionDetected")),
        stage_position_def(),
        TypeDef("Objective", "Objective", "One objective slot of the turret.",
                ST(E("Slot", "Slot", "Turret slot, from 1.", Int(MinimalInclusive=1)),
                   E("Name", "Name", "Objective name from the setup.", C(B("String"), MaximalLength=128)),
                   E("Key", "Key", "The value that MoveToObjective takes for this slot: the name when every slot "
                     "has a unique name, else the slot number as text.", C(B("String"), MaximalLength=128)),
                   E("Magnification", "Magnification", "Nominal magnification.", Real(None, MinimalExclusive=0)),
                   E("NumericalAperture", "Numerical Aperture", "Numerical aperture.",
                     Real(None, MinimalExclusive=0, MaximalInclusive=1.7)),
                   E("Immersion", "Immersion", "Immersion medium.", Enum(["Air", "Water", "Oil", "Glycerol",
                                                                         "Silicone", "Unknown"])),
                   E("PixelSize", "Pixel Size", "Calibrated pixel size in the sample plane. Empty when not "
                     "calibrated.", Opt(Real(UM, MinimalExclusive=0))),
                   E("StoredFocus", "Stored Focus", "Stored focus Z, device frame. Empty when not taught.",
                     Opt(Real(UM))),
                   E("FocusTaughtAt", "Focus Taught At", "Time of the focus teaching. Empty when not taught.",
                     Opt(B("Timestamp"))))),
    ]
    return build("ObjectiveController", "Objective Controller",
                 "Objective turret: objectives with numerical aperture and pixel size, the objective in the beam, and "
                 "a Z-safe objective change. Clients select an objective by name when the setup names every slot, else by "
                 "slot number from 1, as on the turret and in the ImSwitch API.",
                 items, "microscopy.objective")


# ============================================================================ CameraController
def camera():
    det = E("Detector", "Detector", "Acquisition camera. The focus-lock camera is not in the set.",
            C(B("String"), Set=F["detectors"], _dyn="detectorsManager names with forAcquisition true"))
    items = [
        Prop("Detectors", "Detectors", "The acquisition cameras of the setup with their ranges.", False,
             L(R("DetectorInfo"))),
        Prop("DetectorSettings", "Detector Settings", "Current exposure time, gain and binning per camera. An "
             "objective change can change them.", True,
             L(ST(E("Detector", "Detector", "Camera name.", C(B("String"), MaximalLength=128)),
                  E("ExposureTime", "Exposure Time", "Exposure time.", Real(MS, MinimalInclusive=0)),
                  E("Gain", "Gain", "Gain in the native scale of the camera.", B("Real")),
                  E("Binning", "Binning", "Binning, the same in X and Y.", Int(MinimalInclusive=1))))),
        Prop("CameraHealth", "Camera Health", "Health per camera. Placeholder: the real camera did not open and a "
             "simulated camera stands in. Stalled: the stream delivers no new frames.", True,
             L(ST(E("Detector", "Detector", "Camera name.", C(B("String"), MaximalLength=128)),
                  E("State", "State", "Camera state.", Enum(["Ready", "Placeholder", "Stalled", "Unknown"]))))),
        Cmd("SetExposureTime", "Set Exposure Time", f"Set the exposure time of a camera. The constraint is the union "
            f"over all cameras; a validator checks the range of the selected camera. {LOCKED}", False,
            params=[det, E("ExposureTime", "Exposure Time", "Exposure time.",
                           lim(F["exposure"][0], F["exposure"][1], "union of exposure valueMin/valueMax", MS))],
            errors=busy_errs("CameraNotReady")),
        Cmd("SetGain", "Set Gain", f"Set the gain of a camera, in the native scale of the camera. A validator checks "
            f"the range of the selected camera. {LOCKED}", False,
            params=[det, E("Gain", "Gain", "Gain.", Real(None, MinimalInclusive=F["gain"][0],
                                                         MaximalInclusive=F["gain"][1],
                                                         _dyn="union of gain valueMin/valueMax"))],
            errors=busy_errs("CameraNotReady")),
        Cmd("SetBinning", "Set Binning", f"Set the binning of a camera. The constraint is the union of the binnings "
            f"of all cameras; a validator checks the binnings of the selected camera. Image records report the "
            f"pixel size times the binning. {LOCKED}", False,
            params=[det, E("Binning", "Binning", "Binning, the same in X and Y.",
                           Int(Set=F["binnings"], _dyn="union of getDetectorSupportedBinnings over acquisition cameras"))],
            errors=busy_errs("CameraNotReady")),
        Cmd("SnapPreview", "Snap Preview", f"Take one frame with the current light and camera settings and return "
            f"an 8-bit JPEG for display. Nothing moves, nothing is stored, and the image has no run ID; use "
            f"ImagingController.AcquireImage for data. Observable, because the exposure can be long (up to 60 s); "
            f"the JPEG is at most 2 MiB, so it always travels inline and has no transfer lifetime. {LOCKED}",
            True,
            params=[det, E("MaximalEdgeLength", "Maximal Edge Length", "Longest side of the preview in pixels.",
                           Int(Set=[256, 512, 1024]))],
            responses=[E("Preview", "Preview", "8-bit JPEG, contrast stretched (0.1 to 99.9 percentile).",
                         C(B("Binary"), ContentType=("image", "jpeg"), MaximalLength=2097152))],
            errors=errs("InstrumentBusy", "CameraNotReady")),
        TypeDef("DetectorInfo", "Detector Info", "Description of one acquisition camera.",
                ST(E("Name", "Name", "Camera name.", C(B("String"), MaximalLength=128)),
                   E("SensorWidth", "Sensor Width", "Sensor width in pixels.", Int(MinimalInclusive=1)),
                   E("SensorHeight", "Sensor Height", "Sensor height in pixels.", Int(MinimalInclusive=1)),
                   E("BitDepth", "Bit Depth", "Bits of the raw frames.", Int(MinimalInclusive=1, MaximalInclusive=32)),
                   E("IsColor", "Is Color", "True for a color camera.", B("Boolean")),
                   E("ExposureMinimum", "Exposure Minimum", "Shortest exposure of this camera.",
                     Real(MS, MinimalInclusive=0)),
                   E("ExposureMaximum", "Exposure Maximum", "Longest exposure of this camera.",
                     Real(MS, MinimalInclusive=0)),
                   E("GainMinimum", "Gain Minimum", "Smallest gain of this camera.", B("Real")),
                   E("GainMaximum", "Gain Maximum", "Largest gain of this camera.", B("Real")),
                   E("SupportedBinnings", "Supported Binnings", "Binnings that this camera supports.",
                     L(Int(MinimalInclusive=1))),
                   E("GainScale", "Gain Scale", "What the gain value means for this camera. Gain has no SiLA unit, "
                     "because the drivers use different scales.", Enum(["Decibel", "Linear", "Native", "Unknown"])))),
    ]
    return build("CameraController", "Camera Controller",
                 "Acquisition cameras: description, exposure time, gain, health and a display preview.",
                 items, "microscopy.camera")


# ============================================================================ IlluminationController
def illumination():
    src = C(B("String"), Set=F["sources"],
            _dyn="lasers (without pump/valve channels) + LEDs + LED-matrix channels of getHardwareParameters")
    items = [
        Prop("IlluminationSources", "Illumination Sources", "The light sources of the setup.", False,
             L(R("IlluminationSource"))),
        Prop("IlluminationState", "Illumination State", "Current state of each light source.", True,
             L(ST(E("Source", "Source", "Source name.", C(B("String"), MaximalLength=128)),
                  E("On", "On", "True when the source is on.", B("Boolean")),
                  E("Intensity", "Intensity", "Intensity in percent of the native range.",
                    Real(PCT, MinimalInclusive=0, MaximalInclusive=100)),
                  E("OffAt", "Off At", "Time of the automatic switch-off from SetIllumination. Empty when the "
                    "source is off or an acquisition controls it.", Opt(B("Timestamp")))))),
        Cmd("SetIllumination", "Set Illumination", f"Switch a light source on at an intensity, for at most "
            f"MaximumOnTime. The server switches it off at that time, also when the client is gone. Acquisition "
            f"commands switch their own light and do not need this command. {LOCKED}", False,
            params=[E("Source", "Source", "Light source.", src),
                    E("Intensity", "Intensity", "Intensity in percent of the native range of the source. A validator "
                      "refuses a value above the IntensityCap of the source.",
                      Real(PCT, MinimalExclusive=0, MaximalInclusive=F["max_intensity"],
                           _dyn="highest IntensityCap over all sources")),
                    E("MaximumOnTime", "Maximum On Time", "Time after which the server switches the source off.",
                      Real(S, MinimalExclusive=0, MaximalInclusive=F["max_on_s"], _dyn="sila2.maxLightOnSeconds"))],
            responses=[E("OffAt", "Off At", "Time of the automatic switch-off.", B("Timestamp"))],
            errors=busy_errs("IlluminationFault")),
        Cmd("SwitchOff", "Switch Off", f"Switch one light source off. {UNLOCKED}", False,
            params=[E("Source", "Source", "Light source.", src)],
            errors=errs("IlluminationFault")),
        Cmd("SwitchOffAll", "Switch Off All", f"Switch off all lasers, LEDs and LED-matrix channels through their "
            f"ImSwitch controllers. One failed source does not stop the others. Never refused, also during a "
            f"hand-over. {UNLOCKED}", False,
            responses=[E("Report", "Report", "One entry per source.",
                         L(ST(E("Source", "Source", "Source name.", C(B("String"), MaximalLength=128)),
                              E("Off", "Off", "True when the source confirmed off.", B("Boolean")),
                              E("Message", "Message", "Reason when Off is false, else empty.",
                                C(B("String"), MaximalLength=1024)))))]),
        TypeDef("IlluminationSource", "Illumination Source", "One light source.",
                ST(E("Name", "Name", "Source name.", C(B("String"), MaximalLength=128)),
                   E("Kind", "Kind", "Kind of source.", Enum(["Laser", "LED", "LEDMatrixRing", "LEDMatrixDPC",
                                                              "LEDMatrixOther", "Unknown"])),
                   E("Wavelength", "Wavelength", "Center wavelength. Empty for white light or when not known.",
                     Opt(Real(NM, MinimalExclusive=0))),
                   E("MaximumPower", "Maximum Power", "Optical power at 100 %, when the setup declares it "
                     "(lasers.<name>.maxPowerMw). Empty otherwise.", Opt(Real(MW, MinimalExclusive=0))),
                   E("IntensityCap", "Intensity Cap", "Highest intensity that SiLA accepts for this source "
                     "(sila2.maxIntensityPercent).", Real(PCT, MinimalExclusive=0, MaximalInclusive=100)),
                   E("NativeScale", "Native Scale", "What ImageRecord.Channel.NativeIntensity means for this "
                     "source.", Enum(["DacCount", "PwmCount", "Milliwatt", "DriverValue", "Unknown"])))),
    ]
    return build("IlluminationController", "Illumination Controller",
                 "Light sources: lasers, LEDs and LED-matrix channels (ring, DPC). Intensity is a percentage of the "
                 "native range of each source, so one constraint fits all sources. Light switched by this feature "
                 "has an automatic switch-off.", items, "microscopy.illumination")


# ============================================================================ AutofocusController
def autofocus():
    det = E("Detector", "Detector", "Camera for the focus metric.",
            C(B("String"), Set=F["detectors"], _dyn="detectorsManager names with forAcquisition true"))
    ch = E("Channel", "Channel", "Light and camera settings during the sweep.", R("ChannelSettings"))
    result = E("Result", "Result", "Found focus.", R("AutofocusResult"))
    inter = E("Measurement", "Measurement", "Focus metric of one plane, sent while the sweep runs.",
              ST(E("Z", "Z", "Z of the plane, device frame.", Real(UM)),
                 E("Metric", "Metric", "Focus metric, larger is sharper. No unit.", B("Real"))))
    e = errs("InstrumentBusy", "HandoverInProgress", "NotHomed", "CameraNotReady", "StageLimitReached",
             "CommandStopped", *ZTOWARD)
    items = [
        Cmd("Autofocus", "Autofocus", f"Sweep Z around the current Z, measure the focus metric per plane and move "
            f"to the sharpest plane. The sweep covers current Z +/- Range/2. A validator refuses a sweep outside the "
            f"travel limits or beyond the reference focus plus sila2.focusMargin, a Step larger than Range, and more "
            f"than 400 planes. The light is off at the end. {SINGLE} {LOCKED}", True,
            params=[det, ch,
                    E("Range", "Range", "Full width of the sweep, centered on the current Z.",
                      Real(UM, MinimalExclusive=0, MaximalInclusive=F["max_af_range"],
                           _dyn="sila2.maxAutofocusRange (default 200 µm)")),
                    E("Step", "Step", "Distance between planes.", Real(UM, MinimalInclusive=0.1, MaximalInclusive=50))],
            responses=[result], intermediates=[inter], errors=e + errs("AutofocusFailed")),
        Cmd("FindSample", "Find Sample", f"Search a sample whose focus is unknown: a coarse Z search from the "
            f"reference focus, then a fine pass at the sharpest peaks. The reference is the taught plate focus for "
            f"the objective in the beam, else the stored objective focus, else the current Z. The window is relative "
            f"to that reference and is clipped to the travel limits and FocusCeiling. Without a clear peak, Z "
            f"returns to the start. {SINGLE} {LOCKED}", True,
            params=[det, ch,
                    E("TowardSample", "Toward Sample", "Search distance from the reference toward the sample.",
                      Real(UM, MinimalInclusive=0, MaximalInclusive=1000)),
                    E("AwayFromSample", "Away From Sample", "Search distance from the reference away from the "
                      "sample.", Real(UM, MinimalInclusive=0, MaximalInclusive=1500)),
                    E("Step", "Step", "Coarse step.", Real(UM, MinimalInclusive=2, MaximalInclusive=50))],
            responses=[result], intermediates=[inter], errors=e + errs("NoSampleFound")),
        channel_settings_def(),
        TypeDef("AutofocusResult", "Autofocus Result", "Result of a focus search.",
                ST(E("FocusPosition", "Focus Position", "Z of the sharpest plane, device frame. Z is there now.",
                     Real(UM)),
                   E("Metric", "Metric", "Focus metric at the focus position. No unit.", B("Real")),
                   E("PlanesMeasured", "Planes Measured", "Number of planes measured.", Int(MinimalInclusive=1)))),
    ]
    return build("AutofocusController", "Autofocus Controller",
                 "Software autofocus around the current Z and a sample search for an unknown focus. Every Z target "
                 "passes the Z safety checks of StageController.", items, "microscopy.focus")


# ============================================================================ PlateController
def plate():
    lw = E("Labware", "Labware", "Labware definition (load name) of ImSwitch.",
           C(B("String"), Set=F["labware"], _dyn="ExperimentController.getLabwareList load names"))
    items = [
        Prop("Labware", "Labware", "The labware definitions that ImSwitch knows.", False, L(R("LabwareInfo"))),
        Prop("PlatePlacements", "Plate Placements", "Taught placements of labware on the stage, device frame. "
             "ImSwitch stores them in the user frame; the server converts them with the current stage offset.",
             True, L(R("PlatePlacement"))),
        Cmd("GetWellPositions", "Get Well Positions", "Return the stage positions of well centers from the taught "
            "placement, device frame. Nothing moves. A validator checks each well against the labware.", False,
            params=[lw, E("Wells", "Wells", "Well names.", C(L(WELL), MinimalElementCount=1, MaximalElementCount=1536))],
            responses=[E("Positions", "Positions", "One entry per well, in request order.",
                         L(ST(E("Well", "Well", "Well name.", WELL), E("X", "X", "Well center X.", Real(UM)),
                              E("Y", "Y", "Well center Y.", Real(UM)))))],
            errors=errs("PlateNotPlaced")),
        Cmd("MoveToWell", "Move To Well", f"Move XY to a well center plus an offset. A validator checks that the "
            f"target stays inside the well and inside the travel limits. {SINGLE} {LOCKED}", True,
            params=[lw, E("Well", "Well", "Well name.", WELL),
                    E("OffsetX", "Offset X", "Offset from the well center along stage X.",
                      lim(-F["half_well"], F["half_well"], "half of the largest well pitch or well size of all labware")),
                    E("OffsetY", "Offset Y", "Offset from the well center along stage Y.",
                      lim(-F["half_well"], F["half_well"], "half of the largest well pitch or well size of all labware")),
                    E("RetractFocus", "Retract Focus", "True moves Z to the safe focus position before the move.",
                      B("Boolean"))],
            responses=[E("Position", "Position", "Stage position after the move.", R("StagePosition"))],
            errors=errs(*MOTION, "PlateNotPlaced", "CollisionDetected")),
        stage_position_def(),
        TypeDef("LabwareInfo", "Labware Info", "Geometry of one labware definition, in its own frame.",
                ST(E("LoadName", "Load Name", "Load name.", C(B("String"), MaximalLength=128)),
                   E("Rows", "Rows", "Number of rows.", Int(MinimalInclusive=1)),
                   E("Columns", "Columns", "Number of columns.", Int(MinimalInclusive=1)),
                   E("PitchX", "Pitch X", "Distance between well centers along a row.", Real(UM, MinimalInclusive=0)),
                   E("PitchY", "Pitch Y", "Distance between well centers along a column.", Real(UM, MinimalInclusive=0)),
                   E("FootprintX", "Footprint X", "Outer length.", Real(UM, MinimalExclusive=0)),
                   E("FootprintY", "Footprint Y", "Outer width.", Real(UM, MinimalExclusive=0)))),
        TypeDef("PlatePlacement", "Plate Placement", "Taught placement of one labware on the stage.",
                ST(E("Labware", "Labware", "Load name.", C(B("String"), MaximalLength=128)),
                   E("FirstWellX", "First Well X", "Stage X of the A1 center, device frame.", Real(UM)),
                   E("FirstWellY", "First Well Y", "Stage Y of the A1 center, device frame.", Real(UM)),
                   E("Angle", "Angle", "Rotation of the plate on the stage.",
                     Real(DEG, MinimalExclusive=-180, MaximalInclusive=180)),
                   E("Residual", "Residual", "Fit residual of the measured points.", Real(UM, MinimalInclusive=0)),
                   E("SpacingScale", "Spacing Scale", "Measured / nominal well spacing; 1 is nominal. No unit.",
                     Real(None, MinimalExclusive=0)),
                   E("Focus", "Focus", "Taught plate focus per objective.",
                     L(ST(E("Slot", "Slot", "Turret slot.", Int(MinimalInclusive=1)),
                          E("Z", "Z", "Focus Z, device frame.", Real(UM))))),
                   E("TaughtAt", "Taught At", "Time of the teaching.", B("Timestamp")))),
    ]
    return build("PlateController", "Plate Controller",
                 "Labware definitions of ImSwitch, taught plate placements, well positions and moves to wells. A "
                 "workcell that has its own labware model can use ImagingController.ImagePositions or "
                 "ImagePlatePositions instead.", items, "microscopy.labware")


# ============================================================================ TeachingService
def teaching():
    lw = E("Labware", "Labware", "Labware definition (load name) of ImSwitch.",
           C(B("String"), Set=F["labware"], _dyn="ExperimentController.getLabwareList load names"))
    e = busy_errs()
    items = [
        Cmd("TeachLoadingPosition", "Teach Loading Position", f"Store the current stage position as the loading "
            f"position for hand-overs, device frame. Writes the setup. {LOCKED}", False,
            responses=[E("LoadingPosition", "Loading Position", "Stored position.", R("StagePosition"))],
            errors=e + errs("NotHomed")),
        Cmd("TeachPlatePlacement", "Teach Plate Placement", f"Store the placement of a labware from measured well "
            f"centers, device frame. One point sets the position and keeps the angle. Two points far apart also "
            f"set the angle. Writes the setup (experiment.platePlacements). {LOCKED}", False,
            params=[lw, E("Points", "Points", "Measured well centers.",
                          C(L(ST(E("Well", "Well", "Well name.", WELL),
                                 E("X", "X", "Measured stage X.", axis_x()),
                                 E("Y", "Y", "Measured stage Y.", axis_y()))),
                            MinimalElementCount=1, MaximalElementCount=2))],
            responses=[E("Placement", "Placement", "Stored placement.", R("PlatePlacement"))],
            errors=e + errs("PlacementOutOfTolerance")),
        Cmd("TeachPlateFocus", "Teach Plate Focus", f"Store the current Z as the focus of the labware for the "
            f"objective in the beam. {LOCKED}", False,
            params=[lw], responses=[E("Placement", "Placement", "Placement with the new focus.", R("PlatePlacement"))],
            errors=e + errs("PlateNotPlaced")),
        Cmd("TeachObjectiveFocus", "Teach Objective Focus", f"Store the current Z as the focus of the objective in "
            f"the beam (ImSwitch saveCurrentZPosition). Teach the foci of all objectives on the same spot. {LOCKED}",
            False, responses=[E("Z", "Z", "Stored focus Z, device frame.", Real(UM))], errors=e),
        Cmd("ResetPlatePlacement", "Reset Plate Placement", f"Delete the taught placement of a labware. {LOCKED}",
            False, params=[lw], errors=e),
        stage_position_def(),
        TypeDef("PlatePlacement", "Plate Placement", "Taught placement of one labware on the stage.",
                ST(E("Labware", "Labware", "Load name.", C(B("String"), MaximalLength=128)),
                   E("FirstWellX", "First Well X", "Stage X of the A1 center, device frame.", Real(UM)),
                   E("FirstWellY", "First Well Y", "Stage Y of the A1 center, device frame.", Real(UM)),
                   E("Angle", "Angle", "Rotation of the plate on the stage.",
                     Real(DEG, MinimalExclusive=-180, MaximalInclusive=180)),
                   E("Residual", "Residual", "Fit residual of the measured points.", Real(UM, MinimalInclusive=0)),
                   E("SpacingScale", "Spacing Scale", "Measured / nominal well spacing; 1 is nominal. No unit.",
                     Real(None, MinimalExclusive=0)),
                   E("Focus", "Focus", "Taught plate focus per objective.",
                     L(ST(E("Slot", "Slot", "Turret slot.", Int(MinimalInclusive=1)),
                          E("Z", "Z", "Focus Z, device frame.", Real(UM))))),
                   E("TaughtAt", "Taught At", "Time of the teaching.", B("Timestamp")))),
    ]
    return build("TeachingService", "Teaching Service",
                 "Teach positions that the workcell and the imaging commands use: loading position, plate placement, "
                 "plate focus and objective focus. Each command reads the current stage position and writes the "
                 "ImSwitch setup. The commands are refused while anything moves.", items, "microscopy.teaching")


# ============================================================================ ImagingController
def imaging():
    det = E("Detector", "Detector", "Acquisition camera.",
            C(B("String"), Set=F["detectors"], _dyn="detectorsManager names with forAcquisition true"))
    chans = E("Channels", "Channels", "Channels, taken in this order at each position and plane.",
              C(L(R("ChannelSettings")), MinimalElementCount=1, MaximalElementCount=F["max_channels"]))
    focus = E("Focus", "Focus", "Z strategy for every position.", R("FocusSettings"))
    zstack = E("ZStack", "Z Stack", "Optional Z stack at every position. Empty list: one plane.", Opt(R("ZStack")))
    prev = E("PreviewEdge", "Preview Edge", "Longest side of the JPEG preview per image in pixels. Empty list: no "
             "previews.", Opt(Int(Set=[256, 512, 1024])))
    creq = E("ClientRequestId", "Client Request ID", "Optional scheduler step ID. The server checks it first, before "
             "any readiness check. A second request with the same non-empty ID returns the earlier run in its "
             "terminal state (Completed, Failed, Stopped or Interrupted) without imaging again, or raises "
             "DuplicateRequest while that run is active. RunDataController.GetRunByClientRequestId finds the run "
             "after a lost connection. Empty disables the check.", CLIENT_REQ)
    retention = E("Retention", "Retention", "Keep: the run stays until a client deletes it. Evictable: the server "
                  "may delete the images after the client fetched each of them once, or after sila2.evictableHours "
                  "(default 24 h), to save space on the instrument card. RunSummary.RetainedUntil gives the time.",
                  Enum(["Keep", "Evictable"]))
    rlabel = E("RunLabel", "Run Label", "Free label stored with the run, for example a sample ID.", LABEL)
    maxdur = E("MaximumDuration", "Maximum Duration", "Deadline of the run. On expiry the server stops the hardware, "
               "switches the light off, closes the files and raises DeadlineExceeded.",
               Real(S, MinimalExclusive=0, MaximalInclusive=172800))
    settle = E("SettleTime", "Settle Time", "Wait after each XY move and each channel switch before the exposure, "
               "against motion blur at high magnification.", Real(MS, MinimalInclusive=0, MaximalInclusive=5000))
    run_resp = E("Run", "Run", "Summary of the run.", R("RunSummary"))
    inter = E("AcquiredImage", "Acquired Image", "Sent after each image is written and flushed, so that FetchImage "
              "can read it at once: its record and an optional JPEG preview (at most 256 KiB, always inline). The "
              "server sends at most sila2.previewRate previews per second (default 2); above that the record comes "
              "without a preview. Best effort: a client that subscribes late gets only the newest one. The run on "
              "the instrument is the record; RunDataController.ListImages and FetchImages read it.",
              R("ImagePreview"))
    single_resp = [E("Run", "Run", "Summary of the run.", R("RunSummary")),
                   E("Images", "Images", "Record and preview of each image, in index order. The previews fill the "
                     "response up to 3 MiB in total; records beyond that come without a preview, so the "
                     "response stays below the 4 MiB gRPC default.", L(R("ImagePreview")))]
    acq = ["InstrumentBusy", "HandoverInProgress", "CameraNotReady", "IlluminationFault", "AcquisitionFailed",
           "AcquisitionStopped", "StorageFull", "DuplicateRequest", "DeadlineExceeded"]
    move = ["NotHomed", "TravelLimitsNotSet", "StageLimitReached", "MotionFailed", "AutofocusFailed",
            "NoLabwareOnStage", *ZTOWARD]
    lw = E("Labware", "Labware", "Labware definition (load name) with a taught placement.",
           C(B("String"), Set=F["labware"], _dyn="ExperimentController.getLabwareList load names"))
    common_tail = [det, chans, focus, zstack, settle, prev, retention, maxdur, creq, rlabel]
    multi_note = ("The server checks every position and the expected image count (at most sila2.maxImagesPerRun) "
                  "before the first move, moves Z-safe between positions (Z first when it moves away from the "
                  "sample, else XY first), switches each light on only during its exposure, and writes the images "
                  "at full bit depth into an OME-Zarr run on the instrument. Full images never travel in "
                  "intermediate responses. RunDataController.ActiveRun gives the RunId from the start of the run. "
                  f"Runs as an ImSwitch experiment (startWellplateExperiment). {SINGLE} {LOCKED}")
    items = [
        Cmd("AcquireImage", "Acquire Image", f"Take images at the current position: one per channel and Z plane. "
            f"XY does not move. The images are written to a run on the instrument at full bit depth. The response "
            f"has the records and JPEG previews, no full image. RunDataController.FetchImage and FetchPositionStack "
            f"return the images, with the bit depth and size the client asks for. CaptureImage returns an image "
            f"without writing a file. {SINGLE} {LOCKED}", True,
            params=[det, chans, zstack, settle, prev, retention, creq, rlabel],
            responses=single_resp, intermediates=[inter],
            errors=errs(*acq, *ZTOWARD, "PixelSizeNotCalibrated")),
        Cmd("AcquireImageAt", "Acquire Image At", f"Move to one position, set the focus, and take images: one per "
            f"channel and Z plane. No other client can move the stage between the move and the exposure. The "
            f"response is the same as for AcquireImage. {SINGLE} {LOCKED}", True,
            params=[E("Position", "Position", "Target position.", R("ImagingPosition"))] + [det, chans, focus, zstack,
                                                                                             settle, prev,
                                                                                             retention, creq, rlabel],
            responses=single_resp, intermediates=[inter],
            errors=errs(*acq, *move, "PixelSizeNotCalibrated")),
        Cmd("CaptureImage", "Capture Image", f"Take one image and return it in the response. The server writes no "
            f"file and makes no run. With Position, the server moves there first, with the same rules as "
            f"AcquireImageAt, and no other client can move the stage between the move and the exposure. The light is "
            f"on only during the exposure. Unobservable, so an image above 2 MiB goes through SiLA Binary Transfer "
            f"while the client waits and is downloaded at once. A move and the exposure take seconds; "
            f"InstrumentController.StopAll stops the call. Use AcquireImage or AcquireImageAt to store images. "
            f"{SINGLE} {LOCKED}", False,
            params=[E("Position", "Position", "Target position. Empty list: the current position, XY and Z do not "
                      "move.", Opt(R("ImagingPosition"))),
                    det,
                    E("Channel", "Channel", "Light source and camera settings of the exposure.", R("ChannelSettings")),
                    *out_params()],
            responses=[E("Image", "Image", "Single-plane OME-TIFF with OME-XML (position in the device frame, "
                         "channel, exposure, objective, pixel size), at OutputBitDepth and at most "
                         "MaximalEdgeLength pixels on the longest side.",
                         C(B("Binary"), ContentType=("image", "tiff"))),
                       E("Channel", "Channel", "Channel settings that the server used.", R("ChannelRecord")),
                       E("Position", "Position", "Stage position at the exposure, read back, device frame.",
                         R("StagePosition")),
                       E("Width", "Width", "Width of the returned image in pixels.", Int(MinimalInclusive=1)),
                       E("Height", "Height", "Height of the returned image in pixels.", Int(MinimalInclusive=1)),
                       E("PixelSize", "Pixel Size", "Pixel size of the returned image in the sample plane. Empty "
                         "when the objective has no calibrated pixel size.", Opt(Real(UM, MinimalExclusive=0))),
                       E("AcquiredAt", "Acquired At", "Time of the exposure.", B("Timestamp"))],
            errors=errs("InstrumentBusy", "HandoverInProgress", "CameraNotReady", "IlluminationFault",
                        "AcquisitionFailed", "ResultTooLarge", "NotHomed", "TravelLimitsNotSet", "StageLimitReached",
                        "MotionFailed", "CommandStopped", *ZTOWARD)),
        Cmd("ImagePositions", "Image Positions", f"Image a list of stage positions in the given order, device "
            f"frame. {multi_note}", True,
            params=[E("Positions", "Positions", "Positions in imaging order.",
                      C(L(R("ImagingPosition")), MinimalElementCount=1, MaximalElementCount=F["max_positions"],
                        _dyn="sila2.maxPositions"))] + common_tail,
            responses=[run_resp], intermediates=[inter], errors=errs(*acq, *move, "PixelSizeNotCalibrated")),
        Cmd("ImagePlatePositions", "Image Plate Positions", f"Image positions given in the plate frame: offsets "
            f"from the A1 center with the axis directions of the UniteLabs labware frame, X toward higher column "
            f"numbers, Y toward the back of the plate (toward row A, so later rows have negative Y). A client sends "
            f"its library well coordinates minus the A1 center unchanged. The server applies one Y flip to the "
            f"ImSwitch plate-map frame and converts with the taught placement (stage = A1 + R(angle) * flip(offset)). "
            f"Without Labware the server uses the placement of the labware on the stage from the last hand-over. "
            f"With Labware a validator also checks each point against its footprint. Every converted target is "
            f"checked against the travel limits. {multi_note}", True,
            params=[E("Labware", "Labware", "Optional ImSwitch labware definition (load name) with a taught "
                      "placement. Empty list: the labware on the stage. The geometry of the positions comes from "
                      "the client, not from this definition.",
                      Opt(C(B("String"), Set=F["labware"], _dyn="ExperimentController.getLabwareList load names"))),
                    E("Positions", "Positions", "Positions in imaging order.",
                          C(L(R("PlatePosition")), MinimalElementCount=1, MaximalElementCount=F["max_positions"],
                            _dyn="sila2.maxPositions"))] + common_tail,
            responses=[run_resp], intermediates=[inter],
            errors=errs(*acq, *move, "PlateNotPlaced", "PlateFocusNotTaught", "PixelSizeNotCalibrated")),
        Cmd("ImageWells", "Image Wells", f"Image a field grid at each well of a labware with a taught placement. "
            f"The field size comes from the calibrated pixel size. A validator refuses more than sila2.maxPositions "
            f"positions (wells x FieldsX x FieldsY) and more than sila2.maxImagesPerRun images. {multi_note}", True,
            params=[lw, E("Wells", "Wells", "Well names, imaged in this order.",
                          C(L(WELL), MinimalElementCount=1, MaximalElementCount=1536)),
                    E("FieldsX", "Fields X", "Fields per well along X.", Int(MinimalInclusive=1, MaximalInclusive=20)),
                    E("FieldsY", "Fields Y", "Fields per well along Y.", Int(MinimalInclusive=1, MaximalInclusive=20)),
                    E("Overlap", "Overlap", "Overlap of neighboring fields.",
                      Real(PCT, MinimalInclusive=0, MaximalInclusive=50))] + common_tail,
            responses=[run_resp], intermediates=[inter],
            errors=errs(*acq, *move, "PlateNotPlaced", "PlateFocusNotTaught", "PixelSizeNotCalibrated")),
        Cmd("StopRun", "Stop Run", f"Stop the running acquisition after the current image. The files are closed, "
            f"the light is off, and the command ends with AcquisitionStopped. The run then has the state Stopped and "
            f"its images stay fetchable. Idempotent: returns WasRunning false when no run is active. {UNLOCKED}", False,
            responses=[E("WasRunning", "Was Running", "True when a run was active.", B("Boolean"))],
            errors=errs("StopIncomplete")),
        TypeDef("ImagingPosition", "Imaging Position", "One target in the device frame. The server builds this type "
                "at start with the travel limits of the setup.",
                ST(E("Label", "Label", "Client label, echoed in each ImageRecord. Can be empty.", LABEL),
                   E("X", "X", "Target X.", axis_x()), E("Y", "Y", "Target Y.", axis_y()),
                   E("Z", "Z", "Target Z for FocusSettings.ZReference Given. Empty for the other references.",
                     Opt(axis_z_target())))),
        TypeDef("PlatePosition", "Plate Position", "One target in the plate frame: offset from the A1 center in the "
                "axis directions of the UniteLabs labware frame (docs.unitelabs.io, Deck, Coordinate system): X "
                "toward higher column numbers, Y toward the back of the plate, that is toward row A.",
                ST(E("Label", "Label", "Client label, echoed in each ImageRecord. Can be empty.", LABEL),
                   E("X", "X", "Offset from the A1 center toward higher column numbers.",
                     lim(-F["footprint"][0], F["footprint"][0], "+/- largest labware footprint length")),
                   E("Y", "Y", "Offset from the A1 center toward row A. Wells in later rows have negative Y.",
                     lim(-F["footprint"][1], F["footprint"][1], "+/- largest labware footprint width")))),
        TypeDef("FocusSettings", "Focus Settings", "How the server sets Z at each position.",
                ST(E("ZReference", "Z Reference", "Given: the Z of the position. Current: the Z at the start of the "
                     "run. ObjectiveFocus: the stored focus of the objective. PlateFocus: the taught plate focus for "
                     "the objective.", Enum(["Given", "Current", "ObjectiveFocus", "PlateFocus"])),
                   E("ZOffset", "Z Offset", "Offset added to the reference. Positive moves toward the sample on a "
                     "stand with ZTowardSample positive.",
                     lim(-F["max_z_offset"], F["max_z_offset"], "+/- sila2.maxZOffset (default 200 µm)")),
                   E("Autofocus", "Autofocus", "When to run the autofocus.",
                     Enum(["None", "FirstPosition", "EveryPosition"])),
                   E("Range", "Range", "Full width of the autofocus sweep around the target Z.",
                     Real(UM, MinimalExclusive=0, MaximalInclusive=F["max_af_range"],
                          _dyn="sila2.maxAutofocusRange (default 200 µm)")),
                   E("Step", "Step", "Autofocus plane distance.", Real(UM, MinimalInclusive=0.1, MaximalInclusive=50)),
                   E("AutofocusChannel", "Autofocus Channel", "Light and camera settings for the autofocus, for "
                     "example a brightfield LED before fluorescence channels, so the sweep does not bleach the "
                     "sample. Empty list: the first imaging channel.", Opt(R("ChannelSettings"))),
                   E("OnFailure", "On Failure", "What to do when the autofocus finds no focus: fail the run, skip "
                     "the position, or image at the target Z.", Enum(["FailRun", "SkipPosition", "ImageAtTarget"])))),
        TypeDef("ZStack", "Z Stack", "Planes around the focus Z of each position. The names do not depend on the "
                "sign of Z on the stand.",
                ST(E("AwayFromSample", "Away From Sample", "Extent away from the sample.",
                     Real(UM, MinimalInclusive=0, MaximalInclusive=1000)),
                   E("TowardSample", "Toward Sample", "Extent toward the sample. A validator checks it against the "
                     "focus margin.", lim(0, F["max_z_offset"], "sila2.maxZOffset")),
                   E("Step", "Step", "Plane distance.", Real(UM, MinimalInclusive=0.1, MaximalInclusive=100)),
                   E("Order", "Order", "ChannelThenZ: all channels at a plane, then the next plane. ZThenChannel: "
                     "the whole stack per channel, then the next channel. run.json records it.",
                     Enum(["ChannelThenZ", "ZThenChannel"])))),
        channel_settings_def(), channel_record_def(), stage_position_def(), image_record_def(),
        labware_reference_def(), run_summary_def(),
        TypeDef("ImagePreview", "Image Preview", "Record of one stored image and an optional preview.",
                ST(E("Record", "Record", "Image metadata.", R("ImageRecord")),
                   E("Preview", "Preview", "8-bit JPEG, stretched to Record.DisplayMinimum and DisplayMaximum, at "
                     "most 256 KiB so that it always travels inline. Empty list when PreviewStatus is not Included.",
                     Opt(C(B("Binary"), ContentType=("image", "jpeg"), MaximalLength=262144))),
                   E("PreviewStatus", "Preview Status", "Included; NotRequested (PreviewEdge empty); RateLimited "
                     "(above sila2.previewRate, or the encoder fell behind); BudgetExceeded (the response byte budget "
                     "of AcquireImage is used up).",
                     Enum(["Included", "NotRequested", "RateLimited", "BudgetExceeded", "Unknown"])))),
    ]
    return build("ImagingController", "Imaging Controller",
                 "Acquire images: at the current position, at one position, at a list of stage positions, at "
                 "positions in a plate frame, or on a field grid per well. Every Acquire and Image command writes a run with a "
                 "RunId; RunDataController returns its data. Their responses and intermediate responses carry "
                 "metadata and JPEG previews. CaptureImage returns one image in the response and writes no file.",
                 items, "microscopy.imaging")


# ============================================================================ RunDataController
def rundata():
    rid = E("RunId", "Run ID", "Run identifier.", RUN_ID)
    idx = E("ImageIndex", "Image Index", "Index of the image in the run.", IMAGE_INDEX)
    offset = E("Offset", "Offset", "First image index, or, with FromEnd, the number of newest images to skip.",
               IMAGE_INDEX)
    fromend = E("FromEnd", "From End", "True counts Offset from the newest image backwards.", B("Boolean"))
    count = E("Count", "Count", "Largest number of images in this page.", Int(MinimalInclusive=1, MaximalInclusive=10))
    page_resp = [E("RunId", "Run ID", "The run that the images came from.", RUN_ID),
                 E("Images", "Images", "The images of this page, in the requested direction. The page holds fewer "
                   "than Count images when the byte budget is reached: inline images (2 MiB or less each) up to "
                   "3 MiB in total, transferred images up to sila2.maxBinaryBytes in total.", L(R("ImageData"))),
                 E("NextOffset", "Next Offset", "Offset for the next page in the same direction. Equals the "
                   "number of images of the run already covered.", Int(MinimalInclusive=0)),
                 E("ImagesStored", "Images Stored", "Images stored in the run when the page was built.",
                   Int(MinimalInclusive=0)),
                 E("RunState", "Run State", "State of the run when the page was built.", Enum(RUN_STATES))]
    page_err = ["ImageNotAvailable", "TransferBacklogFull", "ResultTooLarge", "RunEvicted"]
    prepared = E("PreparedId", "Prepared ID", "Identifier of a prepared export or stitched image.", RUN_ID)
    bin_note = ("Unobservable, so the server creates the binary inside the call the client waits on: a value above "
                "2 MiB goes through SiLA Binary Transfer and the client downloads it at once, within the 60 s "
                "lifetime of CDK 0.18.")
    items = [
        Prop("ActiveRun", "Active Run", "The run that is active now, from any origin. Empty list when none. Gives "
             "the RunId from the start of a run.", True, Opt(R("RunSummary"))),
        Prop("LastEndedRun", "Last Ended Run", "The run with the highest RunSequence that has ended, in any terminal "
             "state: Completed, Failed, Stopped or Interrupted. Read its State before using its images. Empty list "
             "before the first run ends.", True, Opt(R("RunSummary"))),
        Prop("StorageStatus", "Storage Status", "Storage of the data folder and of the binary transfer store.", True,
             ST(E("FreeBytes", "Free Bytes", "Free space in the data folder, in bytes.", Int(MinimalInclusive=0)),
                E("RunsStored", "Runs Stored", "Number of runs in the run index.", Int(MinimalInclusive=0)),
                E("EvictableBytes", "Evictable Bytes", "Bytes of Evictable runs that the server may delete.",
                  Int(MinimalInclusive=0)),
                E("PendingBinaryBytes", "Pending Binary Bytes", "Bytes of large binaries that clients did not "
                  "download yet and that did not expire.", Int(MinimalInclusive=0)))),
        Cmd("ListRuns", "List Runs", "Return a page of runs, highest RunSequence first. A run that starts between 2 "
            "pages moves the others by one; use RunId to remove duplicates.", False,
            params=[E("Offset", "Offset", "Number of runs to skip.",
                      Int(MinimalInclusive=0, MaximalInclusive=F["run_retention"], _dyn="sila2.runRetention")),
                    E("Count", "Count", "Number of runs.", Int(MinimalInclusive=1, MaximalInclusive=100))],
            responses=[E("Runs", "Runs", "Page of runs.", L(R("RunSummary"))),
                       E("Total", "Total", "Number of runs in the index.", Int(MinimalInclusive=0))]),
        Cmd("GetRun", "Get Run", "Return the summary of one run. Works also after the command execution that made "
            "the run is gone, and after a restart.", False, params=[rid],
            responses=[E("Run", "Run", "Run summary.", R("RunSummary"))], errors=errs("UnknownRun")),
        Cmd("GetRunByClientRequestId", "Get Run By Client Request ID", "Return the run that a request with this "
            "ClientRequestId made, for a scheduler that lost the command execution. The index survives a restart "
            "and keeps an entry as long as its run.", False,
            params=[E("ClientRequestId", "Client Request ID", "Non-empty scheduler step ID.",
                      C(B("String"), Pattern="[A-Za-z0-9._:\\-]{1,64}"))],
            responses=[E("Run", "Run", "Run summary.", R("RunSummary"))], errors=errs("UnknownRun")),
        Cmd("ListImages", "List Images", "Return a page of image records of a run, also while it runs.", False,
            params=[rid, E("Offset", "Offset", "First image index.", IMAGE_INDEX),
                    E("Count", "Count", "Number of records.", Int(MinimalInclusive=1, MaximalInclusive=1000))],
            responses=[E("Images", "Images", "Page of records.", L(R("ImageRecord"))),
                       E("ImagesStored", "Images Stored", "Images stored in the run so far.", Int(MinimalInclusive=0)),
                       E("NextOffset", "Next Offset", "Offset for the next page.", Int(MinimalInclusive=0))],
            errors=errs("UnknownRun", "ImageNotAvailable")),
        Cmd("FetchImage", "Fetch Image", f"Return one stored image as single-plane OME-TIFF, also while "
            f"the run continues. The server writes the TIFF from the OME-Zarr store on request and checks the size "
            f"before it reads pixels. {bin_note}", False,
            params=[rid, idx, *out_params()],
            responses=[E("Image", "Image", "Record and OME-TIFF.", R("ImageData"))],
            errors=errs("UnknownRun", *page_err)),
        Cmd("FetchImages", "Fetch Images", f"Return a page of up to Count images of a run as single-plane "
            f"OME-TIFF, also of an active run (images written so far). The client paces the transfer: the server "
            f"builds the next page only when the client asks for it, so the memory of the instrument holds at most "
            f"one page per client. Continue with NextOffset. {bin_note}", False,
            params=[rid, offset, count, fromend, *out_params()], responses=page_resp,
            errors=errs("UnknownRun", *page_err)),
        Cmd("FetchLastRunImages", "Fetch Last Run Images", f"Same as FetchImages for LastEndedRun, resolved once "
            f"when the call starts. The response names the run; continue with FetchImages(RunId, NextOffset), so a "
            f"run that ends later does not change the data under the client. Example: Offset 0, Count 10, FromEnd "
            f"true returns the 10 newest images of the last scan. {bin_note}", False,
            params=[offset, count, fromend, *out_params()], responses=page_resp,
            errors=errs("NoEndedRun", *page_err)),
        Cmd("FetchPositionStack", "Fetch Position Stack", f"Return all channels and planes of one position (or one "
            f"field of a well) as one multi-plane OME-TIFF (CZYX, PhysicalSizeZ and per-plane PositionZ set), for "
            f"deconvolution and viewers that need the stack. Refused with ResultTooLarge above sila2.maxBinaryBytes; "
            f"then use PrepareExport. {bin_note}", False,
            params=[rid, E("PositionIndex", "Position Index", "Index of the position (or well field) in the run, "
                           "from 0, as in ImageRecord.PositionIndex.",
                           Int(MinimalInclusive=0, MaximalInclusive=F["max_positions"] - 1,
                               _dyn="sila2.maxPositions - 1")), *out_params()],
            responses=[E("Stack", "Stack", "Multi-plane OME-TIFF at OutputBitDepth and MaximalEdgeLength.",
                         C(B("Binary"), ContentType=("image", "tiff"))),
                       E("Records", "Records", "Records of the planes in the file, in file order.",
                         L(R("ImageRecord")))],
            errors=errs("UnknownRun", *page_err)),
        Cmd("FetchPreview", "Fetch Preview", "Return one image as 8-bit JPEG for display, stretched to its display "
            "window.", False,
            params=[rid, idx, E("MaximalEdgeLength", "Maximal Edge Length", "Longest side in pixels.",
                                Int(MinimalInclusive=64, MaximalInclusive=4096))],
            responses=[E("Preview", "Preview", "JPEG, at most 2 MiB, always inline.",
                         C(B("Binary"), ContentType=("image", "jpeg"), MaximalLength=2097152))],
            errors=errs("UnknownRun", "ImageNotAvailable", "RunEvicted")),
        Cmd("PrepareStitchedImage", "Prepare Stitched Image", f"Build the stitched canvas of one position or well "
            f"and one channel at a pyramid level, full bit depth, as OME-TIFF on the instrument. Level 0 is full "
            f"resolution; each level halves the size. Observable, because building the canvas can take long. The "
            f"result is small; FetchStitchedImage returns the file. Not protected by the workcell lock. "
            f"{SINGLE_NOMOTION}", True,
            params=[rid, E("PositionIndex", "Position Index", "Position or well index.", Int(MinimalInclusive=0)),
                    E("ChannelIndex", "Channel Index", "Channel index.",
                      Int(MinimalInclusive=0, MaximalInclusive=F["max_channels"] - 1)),
                    E("Level", "Level", "Pyramid level.", Int(MinimalInclusive=0, MaximalInclusive=6))],
            responses=[prepared,
                       E("Bytes", "Bytes", "Size of the prepared file in bytes.", Int(MinimalInclusive=1)),
                       E("ExpiresAt", "Expires At", "Time after which the server deletes the prepared file.",
                         B("Timestamp"))],
            errors=errs("UnknownRun", "ImageNotAvailable", "ResultTooLarge", "StorageFull", "RunEvicted",
                        "InstrumentBusy")),
        Cmd("FetchStitchedImage", "Fetch Stitched Image", f"Return a stitched canvas that PrepareStitchedImage "
            f"built. {bin_note}", False,
            params=[prepared],
            responses=[E("Image", "Image", "Stitched OME-TIFF at camera bit depth.",
                         C(B("Binary"), ContentType=("image", "tiff")))],
            errors=errs("PreparedExpired", "TransferBacklogFull")),
        Cmd("PrepareExport", "Prepare Export", f"Split an ended run (OME-Zarr store and run.json) into ZIP parts of "
            f"whole files on the instrument, with paths relative to the run folder. Unpacking all parts into one "
            f"folder gives the complete run. Works for every ended run, also for jobs and runs of the ImSwitch user "
            f"interface. Observable, because the split reads the whole run. Not protected by the workcell lock. "
            f"{SINGLE_NOMOTION}", True,
            params=[rid, E("PartSize", "Part Size", "Largest size of one ZIP part in bytes. A single file larger "
                           "than PartSize gets a part of its own.",
                           Int(MinimalInclusive=1048576, MaximalInclusive=F["max_export_part"],
                               _dyn="sila2.maxExportPartBytes (default 32 MiB until a cloud transfer test passes)"))],
            responses=[prepared,
                       E("PartCount", "Part Count", "Number of parts.", Int(MinimalInclusive=1)),
                       E("TotalBytes", "Total Bytes", "Sum of the part sizes in bytes.", Int(MinimalInclusive=1)),
                       E("ExpiresAt", "Expires At", "Time after which the server deletes the parts.", B("Timestamp"))],
            errors=errs("UnknownRun", "RunStillRunning", "StorageFull", "RunEvicted", "InstrumentBusy")),
        Cmd("FetchExportPart", "Fetch Export Part", f"Return one ZIP part that PrepareExport built. Parts can be "
            f"fetched in any order and again until they expire. {bin_note}", False,
            params=[prepared, E("Part", "Part", "Part index, from 0. A validator checks it against PartCount.",
                                Int(MinimalInclusive=0))],
            responses=[E("Archive", "Archive", "One ZIP part.", C(B("Binary"), ContentType=("application", "zip")))],
            errors=errs("PreparedExpired", "TransferBacklogFull")),
        Cmd("DeleteRun", "Delete Run", f"Delete an ended run that a SiLA client started, with its files. Idempotent: "
            f"a second call for the same run returns FreedBytes 0. Observable, because removing an OME-Zarr store "
            f"with many chunk files can take seconds. {SINGLE_NOMOTION} {LOCKED}", True,
            params=[rid], responses=[E("FreedBytes", "Freed Bytes", "Bytes freed.", Int(MinimalInclusive=0))],
            errors=errs("UnknownRun", "RunStillRunning", "RunNotDeletable")),
        channel_record_def(), stage_position_def(), image_record_def(), labware_reference_def(), run_summary_def(),
        TypeDef("ImageData", "Image Data", "One stored image at the requested bit depth and size.",
                ST(E("Record", "Record", "Image metadata.", R("ImageRecord")),
                   E("Data", "Data", "Single-plane OME-TIFF with OME-XML (position in the device frame, stage offset "
                     "at acquisition, channel, exposure, objective, pixel size), at OutputBitDepth and MaximalEdgeLength. "
                     "Record keeps the values of the stored image. The size limit "
                     "sila2.maxBinaryBytes is checked before the read; the response type has no setup-dependent "
                     "constraint.",
                     C(B("Binary"), ContentType=("image", "tiff"))))),
    ]
    return build("RunDataController", "Run Data Controller",
                 "Runs and their data on the instrument, by RunId: last ended run, run list, image records, full "
                 "images (OME-TIFF), position stacks, previews (JPEG), stitched canvases and whole-run export (ZIP "
                 "parts). Runs are stored as OME-Zarr below the data folder; no command returns a file path. Every "
                 "command that returns a large binary is unobservable, so the binary is created while the client "
                 "waits and is downloaded at once; slow work runs first in an observable Prepare command with a small "
                 "result. Not protected by the workcell lock except DeleteRun, so a client can read data while "
                 "another client holds the lock.", items, "microscopy.data")


# ============================================================================ JobController
def jobs():
    name = E("Name", "Name", "Name of a saved job. A validator checks that the job exists; users save and delete "
             "jobs at run time, so the name has no Set constraint.", C(B("String"), Pattern="[A-Za-z0-9_.\\-]{1,128}"))
    params = E("Parameters", "Parameters", "Values for the job parameters. A validator checks names, types and "
               "ranges against JobInfo.Parameters.", C(L(R("JobParameter")), MaximalElementCount=64))
    items = [
        Prop("Jobs", "Jobs", "The saved jobs, with their parameters and ask-first steps.", True, L(R("JobInfo"))),
        Prop("JobState", "Job State", "State of the current or last job.", True, R("JobProgress")),
        Cmd("ValidateJob", "Validate Job", "Check a job and its parameters with the ImSwitch job validation. Nothing "
            "moves.", False, params=[name, params],
            responses=[E("Valid", "Valid", "True when the job can start.", B("Boolean")),
                       E("Findings", "Findings", "Errors and warnings.", L(C(B("String"), MaximalLength=1024))),
                       E("AskFirstSteps", "Ask First Steps", "Steps that need acknowledgment.",
                         L(C(B("String"), MaximalLength=128)))],
            errors=errs("UnknownJob")),
        Cmd("RunJob", "Run Job", f"Run a saved ImSwitch job (Aufgaben). The job may move the stage, switch light, "
            f"take images, and drive pumps and valves. Images go into a run with a RunId. The server logs "
            f"AcknowledgedSteps with the client identity in the run. {SINGLE} {LOCKED}", True,
            params=[name, params,
                    E("AcknowledgedSteps", "Acknowledged Steps", "The ask-first steps that the workflow author "
                      "allows. Must list every step in JobInfo.AskFirstSteps.",
                      C(L(C(B("String"), MaximalLength=128)), MaximalElementCount=64)),
                    E("MaximumDuration", "Maximum Duration", "Deadline of the job.",
                      Real(S, MinimalExclusive=0, MaximalInclusive=172800)),
                    E("ClientRequestId", "Client Request ID", "Optional scheduler step ID for retries.", CLIENT_REQ)],
            responses=[E("Run", "Run", "Run summary of the job.", R("RunSummary"))],
            intermediates=[E("Progress", "Progress", "Job progress after each step.", R("JobProgress"))],
            errors=errs("UnknownJob", "JobInvalid", "StepsNotAcknowledged", "InstrumentBusy", "HandoverInProgress",
                        "CameraNotReady", "FocusGuardNotSet", "JobFailed", "JobAborted", "DeadlineExceeded",
                        "DuplicateRequest")),
        Cmd("AnswerJobQuestion", "Answer Job Question", f"Answer the open question of the running job. A validator "
            f"checks the answer against JobQuestion.Choices. {LOCKED}", False,
            params=[E("Answer", "Answer", "One of the choices.", C(B("String"), MaximalLength=256))],
            errors=errs("NoQuestionPending")),
        Cmd("PauseJob", "Pause Job", f"Pause the running job after the current step. {LOCKED}", False,
            errors=errs("NoJobRunning")),
        Cmd("ResumeJob", "Resume Job", f"Resume a paused job. Refused during a hand-over. {LOCKED}", False,
            errors=errs("NoJobRunning", "HandoverInProgress")),
        Cmd("AbortJob", "Abort Job", f"Abort the job at once (forced). The light goes off. Idempotent: returns "
            f"WasRunning false when no job runs. {UNLOCKED}", False,
            responses=[E("WasRunning", "Was Running", "True when a job ran or was paused.", B("Boolean"))],
            errors=errs("StopIncomplete")),
        labware_reference_def(), run_summary_def(),
        TypeDef("JobParameter", "Job Parameter", "A value for one job parameter.",
                ST(E("Name", "Name", "Parameter name.", C(B("String"), MaximalLength=128)),
                   E("Value", "Value", "Value as SiLA Real, Integer, String or Boolean.",
                     C(B("Any"), AllowedTypes=[B("Real"), B("Integer"), B("String"), B("Boolean")])))),
        TypeDef("JobInfo", "Job Info", "One saved job.",
                ST(E("Name", "Name", "Job name.", C(B("String"), MaximalLength=128)),
                   E("Title", "Title", "Title for operators.", C(B("String"), MaximalLength=256)),
                   E("Parameters", "Parameters", "Parameters of the job.",
                     L(ST(E("Name", "Name", "Parameter name.", C(B("String"), MaximalLength=128)),
                          E("Type", "Type", "SiLA type of the value.", Literal(["Real", "Integer", "String", "Boolean"])),
                          E("Unit", "Unit", "Unit label of unitelabs.cdk.units, or None.",
                            Literal(["None", "µm", "nm", "ms", "s", "%", "°", "Unknown"]))))),
                   E("AskFirstSteps", "Ask First Steps", "Steps that need acknowledgment in RunJob.",
                     L(C(B("String"), MaximalLength=128))))),
        TypeDef("JobProgress", "Job Progress", "State and progress of a job.",
                ST(E("State", "State", "Job state.", Enum(["Idle", "Running", "Paused", "WaitingForAnswer", "Unknown"])),
                   E("Job", "Job", "Job name. Empty list when no job ran.", Opt(C(B("String"), MaximalLength=128))),
                   E("RunId", "Run ID", "Run of the job. Empty list when the job has no run.", Opt(RUN_ID)),
                   E("StepsDone", "Steps Done", "Completed steps.", Int(MinimalInclusive=0)),
                   E("StepsTotal", "Steps Total", "Planned steps.", Int(MinimalInclusive=0)),
                   E("CurrentStep", "Current Step", "Name of the current step. Empty when none.",
                     C(B("String"), MaximalLength=256)),
                   E("Question", "Question", "Open question. Empty list when none.",
                     Opt(ST(E("Text", "Text", "Question text.", C(B("String"), MaximalLength=2048)),
                            E("Choices", "Choices", "Allowed answers.", L(C(B("String"), MaximalLength=256)))))))),
    ]
    return build("JobController", "Job Controller",
                 "Run saved ImSwitch jobs (Aufgaben), answer their questions, pause, resume and abort them.",
                 items, "microscopy.jobs")


# ============================================================================ InstrumentController
BUSY = ["Experiment", "Recording", "Workflow", "Job", "StageMap", "FocusLock", "FrameCalibration", "OPM", "SLM",
        "Processing", "WorkcellLock", "Handover", "SiLAMotion", "Autofocus", "Homing", "ObjectiveChange",
        "StageMotion", "ServerRestart", "Other"]
SUBSYSTEMS = ["SiLACommands", "Experiment", "Job", "Recording", "Autofocus", "LiveFocusMonitoring", "FocusLock",
              "FocusLockCalibration", "FrameHoming", "StageMap", "Prescan", "FastStageScan", "StageAxes", "Pumps",
              "Valves", "Illumination"]


def instrument():
    items = [
        Prop("State", "State", "Overall state. NotReady: a readiness issue blocks motion or imaging. "
             "RecoveryRequired: a hand-over was reset and Home is needed. Stopping: a stop or cancel runs and the "
             "hardware does not stand still yet; do not send a robot. Restarting: the SiLA server stops for a "
             "constraint fallback restart; wait and reconnect.", True,
             Enum(["Ready", "Busy", "Stopping", "HandoverInProgress", "RecoveryRequired", "NotReady", "Restarting",
                   "Error", "Unknown"])),
        Prop("BusyReasons", "Busy Reasons", "Every reason why the microscope is busy now: each key of ImSwitch "
             "busy.py plus the states of the SiLA server. Other holds a reason that a newer ImSwitch adds.", True,
             L(ST(E("Code", "Code", "Reason code.", Enum(BUSY)),
                  E("Message", "Message", "Text for operators.", C(B("String"), MaximalLength=1024))))),
        Prop("ReadinessIssues", "Readiness Issues", "Conditions that make commands fail until an operator acts. "
             "A scheduler reads them before it plans.", True,
             L(ST(E("Code", "Code", "Issue code.",
                    Enum(["NotHomed", "TravelLimitsNotSet", "FocusGuardNotSet", "CameraNotReady",
                          "CollisionProtectionNotArmed", "LoadingPositionNotTaught", "StorageLow",
                          "ConstraintsOutdated", "Other"])),
                  E("Message", "Message", "Text for operators.", C(B("String"), MaximalLength=1024))))),
        Prop("ConstraintRevision", "Constraint Revision", "Increments each time the server replaces a startup "
             "constraint (travel calibration). A client that caches feature definitions keys the "
             "cache on (SessionId, ConstraintRevision) and reads the definitions again when either changes. The "
             "value starts at 0 in each session.", True, Int(MinimalInclusive=0)),
        Prop("LockRemainingTime", "Lock Remaining Time", "Time until the workcell lock of the standard "
             "LockController expires if nobody uses it. The server renews the lock while a run that a lock holder "
             "started is active, and stops renewing when it ends. Empty list when the server is not locked or the "
             "lock has no timeout.", True, Opt(Real(S, MinimalInclusive=0))),
        Prop("SessionId", "Session ID", "Identifier of this ImSwitch process. A new value means that ImSwitch "
             "restarted; runs that were active are then Interrupted.", False,
             C(B("String"), Pattern="[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")),
        Prop("LastError", "Last Error", "The last defined or undefined execution error of any SiLA command. Empty "
             "list when none since start.", True,
             Opt(ST(E("Command", "Command", "Fully qualified command identifier.", C(B("String"), MaximalLength=512)),
                    E("Error", "Error", "Error identifier.", C(B("String"), MaximalLength=256)),
                    E("Message", "Message", "Error message.", C(B("String"), MaximalLength=2048)),
                    E("OccurredAt", "Occurred At", "Time of the error.", B("Timestamp"))))),
        Cmd("StopAll", "Stop All", f"Stop every activity, also activities that the ImSwitch user interface or the "
            f"HTTP API started: SiLA commands, experiments, jobs, recording, autofocus, focus lock and monitoring, "
            f"frame homing, stage map and prescan, fast stage scans, all axes, pumps and valves, then switch all light "
            f"off. Starts no motion. Never refused, also during a hand-over or while another client holds the lock. "
            f"Idempotent. Returns after the axes stand still, after at most a few seconds. {UNLOCKED}", False,
            responses=[E("Report", "Report", "One entry per subsystem.",
                         L(ST(E("Subsystem", "Subsystem", "Subsystem.", Enum(SUBSYSTEMS)),
                              E("Outcome", "Outcome", "Result for this subsystem. Failed means it may still run or "
                                "light may still be on.", Enum(["NotRunning", "Stopped", "Failed", "Unknown"])),
                              E("Message", "Message", "Reason when Failed, else empty.",
                                C(B("String"), MaximalLength=1024)))))]),
    ]
    return build("InstrumentController", "Instrument Controller",
                 "Overall state of the microscope for a scheduler: state, busy reasons, readiness issues, constraint "
                 "revision, session and last error, and StopAll.", items, "microscopy")


# ============================================================================ DeviceInformationProvider
def info():
    s = lambda: C(B("String"), MaximalLength=256)
    items = [
        Prop("ImSwitchVersion", "ImSwitch Version", "Version of the ImSwitch software.", False, s()),
        Prop("SetupName", "Setup Name", "File name of the loaded setup.", False, s()),
        Prop("MicroscopeStand", "Microscope Stand", "Name of the microscope stand from the setup.", False, s()),
        Prop("FirmwareVersion", "Firmware Version", "Firmware version of the UC2 board. Empty list when no board is "
             "connected.", False, Opt(s())),
    ]
    return build("DeviceInformationProvider", "Device Information Provider",
                 "Static information about the microscope: software and firmware versions, setup and stand. The "
                 "values change only with an ImSwitch restart. The simulation mode is in the standard "
                 "SimulationController.", items, "microscopy")


# ============================================================================ HandoverController
H_STATES = ["Idle", "PreparingForInput", "ReadyForInput", "PreparingForOutput", "ReadyForOutput",
            "RecoveryRequired", "Unknown"]


def handover():
    items = [
        Prop("HandoverState", "Handover State", "State of the plate hand-over. The server stores it in the config "
             "folder, so it survives a restart.", True, Enum(H_STATES)),
        Prop("LabwareOnStage", "Labware On Stage", "The labware on the stage from the last LabwareDelivered. Empty "
             "list when the stage is empty.", True,
             Opt(ST(E("LabwareType", "Labware Type", "Labware type that the scheduler gave. Free text, because the "
                      "workcell model can use names that ImSwitch does not know.", C(B("String"), MaximalLength=256)),
                    E("LabwareUniqueId", "Labware Unique ID", "Labware identifier that the scheduler gave.",
                      C(B("String"), MaximalLength=256)),
                    E("LoadName", "Load Name", "ImSwitch labware definition that the server mapped the type to. "
                      "Empty list when there is no mapping.", Opt(C(B("String"), MaximalLength=128))),
                    E("DeliveredAt", "Delivered At", "Time of LabwareDelivered.", B("Timestamp"))))),
        Prop("LoadingPosition", "Loading Position", "Taught loading position, device frame. Empty list when not "
             "taught; then PrepareForInput and PrepareForOutput fail with InvalidCommandSequence.", True,
             Opt(R("StagePosition"))),
        Prop("LastHandoverError", "Last Handover Error", "The last failure of a standard hand-over command, so that "
             "a scheduler can tell the causes apart without parsing a message. Empty list when none.", True,
             Opt(ST(E("Step", "Step", "Hand-over command.", Enum(["PrepareForInput", "LabwareDelivered",
                                                                  "PrepareForOutput", "LabwareRemoved"])),
                    E("Reason", "Reason", "Cause.", Enum(["InstrumentBusy", "LoadingPositionNotTaught", "StageOccupied",
                                                          "NoLabwareOnStage", "NotAtLoadingPosition", "MotionFailed",
                                                          "SequenceError", "Other"])),
                    E("Message", "Message", "Text for operators.", C(B("String"), MaximalLength=1024)),
                    E("OccurredAt", "Occurred At", "Time of the failure.", B("Timestamp"))))),
        Cmd("ResetHandover", "Reset Handover", f"Operator recovery after a hand-over that a robot did not complete. "
            f"Compare-and-set: the server changes the state only when it equals ExpectedState. The stage does not "
            f"move. The state becomes RecoveryRequired: until Home ends it, only Home, RetractFocus, Stop and StopAll "
            f"are accepted, because the stage position and the plate are no longer trusted. {LOCKED}", False,
            params=[E("ExpectedState", "Expected State", "The state that the client read before.", Enum(H_STATES)),
                    E("PlatePresent", "Plate Present", "True when a plate is on the stage now.", B("Boolean")),
                    E("LabwareType", "Labware Type", "Labware type of the plate on the stage. Empty when none.",
                      C(B("String"), MaximalLength=256)),
                    E("LabwareUniqueId", "Labware Unique ID", "Identifier of the plate on the stage. Empty when none.",
                      C(B("String"), MaximalLength=256))],
            errors=errs("StateChanged", "InstrumentBusy")),
        stage_position_def(),
    ]
    return build("HandoverController", "Handover Controller",
                 "Status and recovery for the standard LabwareTransferSiteController, which this server implements "
                 "unchanged (byte-identical definition). PrepareForInput and PrepareForOutput switch all light off "
                 "(also the LED matrix), stop live view, focus lock, scans, pumps and valves, retract Z to the safe "
                 "position, move XY to the loading position and then Z to the loading Z. From then until LabwareDelivered or LabwareRemoved, no SiLA, HTTP or user-interface "
                 "command can move the stage or switch light on.", items, "microscopy.handover")


ALL = {
    "StageController": stage, "ObjectiveController": objective, "CameraController": camera,
    "IlluminationController": illumination, "AutofocusController": autofocus, "PlateController": plate,
    "TeachingService": teaching, "ImagingController": imaging, "RunDataController": rundata,
    "JobController": jobs, "InstrumentController": instrument, "DeviceInformationProvider": info,
    "HandoverController": handover,
}
