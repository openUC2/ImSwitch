"""Exercise every SiLA 2 endpoint of an ImSwitch microscope, as a workcell would.

    imswitch-sila-check --host 192.168.1.42 --port 50052
    imswitch-sila-check --discover --motion --light      # virtual microscope: everything

Needs only ``unitelabs-sila``, not a running ImSwitch: it can run on the workcell's computer.
``--list`` shows the SiLA servers announcing themselves on the network.

Connects like the UniteLabs client tutorial (``sila.client.Client``), reads every property,
takes one value from every observable property, calls every command of the 17 features of
the interface (``controllers/sila2/fdl``) and checks the defined errors and validation errors
of the refusals. Steps that move the stage need ``--motion``, steps that switch light on
need ``--light``; ``--home`` adds homing (end switches, and the hand-over recovery that ends
with Home) and ``--teach`` the steps that overwrite saved settings (plate placement and focus,
objective focus, loading position, the server-initiated connection mode, which is set back).
Every command and property is either run or listed as skipped. Exit code 1 when a step fails
or an element is neither run nor skipped.

On a real instrument: run without flags first; add --motion/--light only when the stage is
free and nobody looks into the light path, and --teach only on purpose.
"""

import argparse
import asyncio
import json
import sys
import time
import uuid

from sila.client import Client, ClientConfig

FEATURES = ("DeviceInformationProvider", "InstrumentController", "StageController",
            "ObjectiveController", "CameraController", "IlluminationController",
            "AutofocusController", "PlateController", "TeachingService", "ImagingController",
            "RunDataController", "JobController", "HandoverController", "SimulationController",
            "CancelController", "LabwareTransferSiteController", "LockController")
CORE = ("SiLAService", "ConnectionConfigurationService")  # every CDK server has these
HANDOVER = {"Position": "Stage", "SubPosition": 1}
RUN_ENDS = ("AcquisitionStopped", "AcquisitionFailed")


class Check:
    """Runs steps against one client and records the outcome of each."""

    def __init__(self, client, allowed: dict, intensity: float, job: str):
        self.client = client
        # feature identifier (e.g. "StageController") -> feature
        self.features = {fid.split("/")[-2]: feat for fid, feat in client.features.items()}
        self.allowed = allowed  # {"motion", "light", "home", "teach"} -> bool
        self.intensity = intensity
        self.job = job
        self.results = []  # (element, status, detail)
        self.touched = set()
        self.lock_id = ""   # the unitelabs client always sends the lock identifier
        self.ctx = {}       # values steps hand to later steps (detector, source, run ...)

    def record(self, element, status, detail=""):
        self.results.append((element, status, str(detail)[:200]))
        self.touched.add(element)
        mark = {"ok": "ok  ", "fail": "FAIL", "skip": "skip"}[status]
        print(f"[{mark}] {element:<55} {detail}"[:160], flush=True)

    def skip(self, feature, commands, reason):
        for command in commands:
            self.record(f"{feature}.{command}", "skip", reason)

    async def _lock_metadata(self, feature):
        lock = self.features.get("LockController")
        if lock is None or feature in CORE:
            return None
        return [await lock.metadata["LockIdentifier"].from_native(self.client, self.lock_id)]

    async def call(self, feature, command, *, expect_error="", needs=(), timeout=180,
                   metadata=None, quiet=False, accept=(), **params):
        """Run one command; returns its responses, or None when skipped, refused or failed.
        ``expect_error``: the step passes only with that error; ``accept``: errors that are
        a valid outcome too (e.g. FocusSafetyLimit without a taught focus)."""
        element = f"{feature}.{command}"
        missing = [n for n in needs if not self.allowed[n]]
        if missing:
            self.record(element, "skip", f"needs --{' --'.join(missing)}")
            return None
        handle = self.features[feature].commands[command]
        if metadata is None:
            metadata = await self._lock_metadata(feature)
        try:
            responses = await self._execute(handle, params, timeout, metadata)
        except Exception as e:  # a defined error is the expected outcome of some steps
            name = getattr(e, "identifier", "") or type(e).__name__
            ok = (bool(expect_error) and name == expect_error) or name in accept
            self.record(element, "ok" if ok else "fail", f"{name}: {e}")
            return None
        if expect_error:
            self.record(element, "fail", f"expected {expect_error}, got {_short(responses)}")
            return None
        if not quiet:
            self.record(element, "ok", _short(responses))
        return responses

    async def start(self, feature, command, **params):
        """Start an observable command and return its execution without waiting."""
        return await self.features[feature].commands[command].execute(
            parameters=params, metadata=await self._lock_metadata(feature))

    async def _execute(self, handle, params, timeout, metadata):
        if type(handle).__name__ != "ObservableCommand":
            return await handle.execute(parameters=params, metadata=metadata)
        execution = await handle.execute(parameters=params, metadata=metadata)
        deadline = time.monotonic() + timeout
        while not execution.done:
            if time.monotonic() > deadline:
                raise TimeoutError(f"not done after {timeout} s")
            await asyncio.sleep(0.2)
        return await execution.get_responses()

    async def read(self, feature, prop):
        p = self.features[feature].properties[prop]
        if hasattr(p, "read"):
            return await p.read()
        stream = await p.subscribe()
        try:
            return await asyncio.wait_for(anext(stream), timeout=5)
        finally:
            stream.cancel() if hasattr(stream, "cancel") else stream.close()

    async def read_properties(self, feature):
        for name in self.features[feature].properties:
            try:
                self.record(f"{feature}.{name}", "ok", _short(await self.read(feature, name)))
            except Exception as e:
                self.record(f"{feature}.{name}", "fail", f"{type(e).__name__}: {e}")


def _short(value) -> str:
    if isinstance(value, dict):
        return json.dumps({k: (f"<{len(v)} bytes>" if isinstance(v, bytes) else v)
                           for k, v in value.items()}, default=str)[:120]
    return str(value)[:120]


def _channel(c: Check) -> dict:
    return {"Illumination": c.ctx["source"], "Intensity": c.intensity,
            "ExposureTime": c.ctx["exposure"], "Gain": c.ctx["gain"]}


async def _devices(c: Check):
    f = "SimulationController"
    simulated = await c.read(f, "SimulationMode")
    await c.call(f, "StartSimulationMode" if simulated else "StartRealMode")
    await c.call(f, "StartRealMode" if simulated else "StartSimulationMode",
                 expect_error="StartRealModeFailed" if simulated else "StartSimulationModeFailed")
    detectors = await c.read("CameraController", "Detectors")
    settings = await c.read("CameraController", "DetectorSettings")
    sources = await c.read("IlluminationController", "IlluminationSources")
    c.ctx.update(detector=detectors[0]["Name"] if detectors else "",
                 exposure=settings[0]["ExposureTime"] if settings and
                 settings[0]["ExposureTime"] >= max(0.01, detectors[0]["ExposureMinimum"])
                 else 10.0,
                 gain=settings[0]["Gain"] if settings else 0.0,
                 source=sources[0]["Name"] if sources else "",
                 objectives=await c.read("ObjectiveController", "Objectives"))


async def _camera(c: Check):
    f, det = "CameraController", c.ctx["detector"]
    if not det:
        return c.skip(f, ("SetExposureTime", "SetGain", "SetBinning", "SnapPreview"),
                      "no camera")
    await c.call(f, "SetExposureTime", Detector=det, ExposureTime=c.ctx["exposure"])
    await c.call(f, "SetGain", Detector=det, Gain=c.ctx["gain"])
    await c.call(f, "SetBinning", Detector=det, Binning=1)
    await c.call(f, "SetExposureTime", Detector=det, ExposureTime=1e9,
                 expect_error="ValidationError")
    snap = await c.call(f, "SnapPreview", Detector=det, MaximalEdgeLength=256)
    if snap is not None and not bytes(snap["Preview"]).startswith(b"\xff\xd8"):
        c.record(f"{f}.SnapPreview", "fail", "not a JPEG")


async def _illumination(c: Check):
    f, src = "IlluminationController", c.ctx["source"]
    await c.call(f, "SetIllumination", Source=src, Intensity=1000.0, MaximumOnTime=2.0,
                 expect_error="ValidationError")
    await c.call(f, "SetIllumination", Source=src, Intensity=c.intensity, MaximumOnTime=2.0,
                 needs=("light",))
    await c.call(f, "SwitchOff", Source=src)
    report = await c.call(f, "SwitchOffAll")
    if report and not all(r["Off"] for r in report["Report"]):
        c.record(f"{f}.SwitchOffAll", "fail", f"a source stayed on: {report}")


async def _stage(c: Check):
    f = "StageController"
    await c.call(f, "MoveBy", X=0.0, Y=0.0)                       # no motion
    limits = {t["Axis"]: t for t in await c.read(f, "TravelLimits")}
    if "X" in limits:
        await c.call(f, "MoveTo", X=limits["X"]["Maximum"] + 1.0, Y=0.0, RetractFocus=False,
                     expect_error="ValidationError")
    pos = await c.call(f, "MoveBy", X=50.0, Y=0.0, needs=("motion",))
    if pos is None:
        c.skip(f, ("MoveTo", "MoveFocusTo", "MoveFocusBy", "RetractFocus"), "needs --motion")
    else:
        p = pos["Position"]
        await c.call(f, "MoveTo", X=p["X"] - 50.0, Y=p["Y"], RetractFocus=False)
        await c.call(f, "MoveFocusBy", Z=-5.0 if await c.read(f, "ZTowardSample") == "positive"
                     else 5.0)
        await c.call(f, "MoveFocusTo", Z=p["Z"], accept=("FocusSafetyLimit",))
        await c.call(f, "RetractFocus")
        await c.call(f, "MoveFocusTo", Z=p["Z"], accept=("FocusSafetyLimit",), quiet=True)
        await _exclusive(c, p)
    await c.call(f, "Stop")
    await c.call(f, "Home", Axes=["X", "Y"], needs=("motion", "home"), timeout=300)


async def _exclusive(c: Check, p: dict):
    """A second motion command while one runs is refused at initiation (InstrumentBusy)."""
    f = "StageController"
    run = await c.start(f, "MoveBy", X=3000.0, Y=0.0)
    await c.call(f, "MoveBy", X=10.0, Y=0.0, expect_error="InstrumentBusy", quiet=False)
    while not run.done:
        await asyncio.sleep(0.2)
    await c.call(f, "MoveTo", X=p["X"], Y=p["Y"], RetractFocus=False, quiet=True)


async def _objective(c: Check):
    f = "ObjectiveController"
    current = await c.read(f, "CurrentObjective")
    keys = {o["Slot"]: o["Key"] for o in c.ctx["objectives"]}
    if not current["Slot"] or not keys:
        return c.skip(f, ("MoveToObjective",), "no objective turret")
    key = keys[current["Slot"][0]]
    await c.call(f, "MoveToObjective", Objective=key, FocusCorrection=False, needs=("motion",))
    other = next((k for s, k in keys.items() if s != current["Slot"][0]), key)
    await c.call(f, "MoveToObjective", Objective=other, FocusCorrection=True,
                 needs=("motion",), accept=("ObjectiveFocusNotTaught",
                                            "FocusDifferenceTooLarge"), quiet=True)


async def _autofocus(c: Check):
    f, det = "AutofocusController", c.ctx["detector"]
    await c.call(f, "Autofocus", Detector=det, Channel=_channel(c), Range=20.0, Step=50.0,
                 expect_error="ValidationError")   # Step > Range
    await c.call(f, "Autofocus", Detector=det, Channel=_channel(c), Range=20.0, Step=5.0,
                 needs=("motion", "light"), accept=("FocusSafetyLimit", "AutofocusFailed"))
    await c.call(f, "FindSample", Detector=det, Channel=_channel(c), TowardSample=0.0,
                 AwayFromSample=40.0, Step=10.0, needs=("motion", "light"),
                 accept=("NoSampleFound", "FocusSafetyLimit"))


async def _plates(c: Check):
    f, t = "PlateController", "TeachingService"
    labware = [lw["LoadName"] for lw in await c.read(f, "Labware")]
    plate = next((n for n in labware if "96" in n), labware[0] if labware else "")
    c.ctx["plate"] = plate
    await c.call(f, "GetWellPositions", Labware=plate, Wells=["Z99"],
                 expect_error="ValidationError")
    pos = (await c.read("StageController", "Position"))
    await c.call(t, "TeachPlatePlacement", Labware=plate,
                 Points=[{"Well": "A1", "X": pos["X"], "Y": pos["Y"]}], needs=("teach",))
    placed = any(p["Labware"] == plate for p in await c.read(f, "PlatePlacements"))
    c.ctx["placed"] = placed
    await c.call(f, "GetWellPositions", Labware=plate, Wells=["A1", "B2"],
                 accept=() if placed else ("PlateNotPlaced",))
    await c.call(f, "MoveToWell", Labware=plate, Well="A1", OffsetX=0.0, OffsetY=0.0,
                 RetractFocus=False, needs=("motion",), accept=("PlateNotPlaced",))
    await c.call(t, "TeachPlateFocus", Labware=plate, needs=("teach",),
                 accept=("PlateNotPlaced",))
    await c.call(t, "TeachObjectiveFocus", needs=("teach",))
    await c.call(t, "TeachLoadingPosition", needs=("teach",))
    c.ctx["reset_plate"] = plate   # reset at the end, after the imaging steps used it


def _imaging_common(c: Check, crid="") -> dict:
    return {"Detector": c.ctx["detector"], "Channels": [_channel(c)], "ZStack": [],
            "SettleTime": 0.0, "PreviewEdge": [256], "Retention": "keep",
            "ClientRequestId": crid, "RunLabel": "silacheck"}


FOCUS = {"ZReference": "current", "ZOffset": 0.0, "Autofocus": "none", "Range": 50.0,
         "Step": 5.0, "AutofocusChannel": [], "OnFailure": "fail run"}


async def _imaging(c: Check):
    f, det = "ImagingController", c.ctx["detector"]
    pos = await c.read("StageController", "Position")
    here = {"Label": "here", "X": pos["X"], "Y": pos["Y"], "Z": []}
    common = _imaging_common(c)
    await c.call(f, "ImagePositions", Positions=[], Focus=FOCUS, MaximumDuration=60.0,
                 **common, expect_error="ValidationError")
    await c.call(f, "CaptureImage", Position=[], Detector=det, Channel=_channel(c),
                 OutputBitDepth=8, MaximalEdgeLength=256, needs=("light",))
    await c.call(f, "AcquireImage", **{k: v for k, v in common.items()}, needs=("light",))
    await c.call(f, "AcquireImageAt", Position=here, Focus=FOCUS, needs=("motion", "light"),
                 **common)
    crid = f"silacheck-{uuid.uuid4().hex[:8]}"
    c.ctx["crid"] = crid
    second = {**here, "Label": "right", "X": pos["X"] + 200.0}
    run = await c.call(f, "ImagePositions", Positions=[here, second], Focus=FOCUS,
                       MaximumDuration=300.0, **_imaging_common(c, crid),
                       needs=("motion", "light"))
    if run is not None:
        c.ctx["run"] = run["Run"]["RunId"]
        again = await c.call(f, "ImagePositions", Positions=[here, second], Focus=FOCUS,
                             MaximumDuration=300.0, **_imaging_common(c, crid), quiet=True)
        if again is not None and again["Run"]["RunId"] != run["Run"]["RunId"]:
            c.record(f"{f}.ImagePositions", "fail", "a retry with the same ClientRequestId "
                                                    "made a new run")
    plate, placed = c.ctx.get("plate"), c.ctx.get("placed")
    if placed:
        await c.call(f, "ImagePlatePositions", Labware=[plate],
                     Positions=[{"Label": "A1", "X": 0.0, "Y": 0.0}], Focus=FOCUS,
                     MaximumDuration=300.0, **common, needs=("motion", "light"))
        await c.call(f, "ImageWells", Labware=plate, Wells=["A1"], FieldsX=2, FieldsY=1,
                     Overlap=10.0, Focus=FOCUS, MaximumDuration=300.0, **common,
                     needs=("motion", "light"), accept=("PixelSizeNotCalibrated",))
    else:
        c.skip(f, ("ImagePlatePositions", "ImageWells"), "no taught plate (--teach)")
    await _stop_run(c, here, second)


async def _stop_run(c: Check, a: dict, b: dict):
    f = "ImagingController"
    if not (c.allowed["motion"] and c.allowed["light"]):
        await c.call(f, "StopRun")
        return
    positions = [a, b] * 10
    run = await c.start(f, "ImagePositions", Positions=positions, Focus=FOCUS,
                        MaximumDuration=300.0, **_imaging_common(c))
    await asyncio.sleep(1.0)
    await c.call("StageController", "MoveBy", X=10.0, Y=0.0, expect_error="InstrumentBusy")
    await c.call(f, "StopRun")
    while not run.done:
        await asyncio.sleep(0.2)
    try:
        await run.get_responses()
        c.record(f"{f}.ImagePositions", "fail", "a stopped run reported success")
    except Exception as e:
        name = getattr(e, "identifier", "") or type(e).__name__
        c.record(f"{f}.ImagePositions", "ok" if name == "AcquisitionStopped" else "fail",
                 f"stopped run: {name}")


async def _rundata(c: Check):
    f = "RunDataController"
    await c.call(f, "ListRuns", Offset=0, Count=10)
    await c.call(f, "GetRun", RunId=str(uuid.uuid4()), expect_error="UnknownRun")
    run = c.ctx.get("run")
    names = ("GetRun", "GetRunByClientRequestId", "ListImages", "FetchImage", "FetchImages",
             "FetchLastRunImages", "FetchPositionStack", "FetchPreview", "PrepareStitchedImage",
             "FetchStitchedImage", "PrepareExport", "FetchExportPart", "DeleteRun")
    if not run:
        return c.skip(f, names, "no run (needs --motion --light)")
    out = {"OutputBitDepth": 16, "MaximalEdgeLength": 256}
    await c.call(f, "GetRun", RunId=run)
    await c.call(f, "GetRunByClientRequestId", ClientRequestId=c.ctx["crid"])
    await c.call(f, "ListImages", RunId=run, Offset=0, Count=100)
    await c.call(f, "FetchImage", RunId=run, ImageIndex=0, **out)
    await c.call(f, "FetchImages", RunId=run, Offset=0, Count=2, FromEnd=True, **out)
    await c.call(f, "FetchLastRunImages", Offset=0, Count=1, FromEnd=False, **out)
    await c.call(f, "FetchPositionStack", RunId=run, PositionIndex=0, **out)
    await c.call(f, "FetchPreview", RunId=run, ImageIndex=0, MaximalEdgeLength=256)
    st = await c.call(f, "PrepareStitchedImage", RunId=run, PositionIndex=0, ChannelIndex=0,
                      Level=0, accept=("ImageNotAvailable", "ResultTooLarge"))
    if st:
        await c.call(f, "FetchStitchedImage", PreparedId=st["PreparedId"])
    else:
        c.skip(f, ("FetchStitchedImage",), "no stitched image")
    ex = await c.call(f, "PrepareExport", RunId=run, PartSize=4 * 1024 * 1024)
    if ex:
        await c.call(f, "FetchExportPart", PreparedId=ex["PreparedId"], Part=0)
    await c.call(f, "FetchExportPart", PreparedId=str(uuid.uuid4()), Part=0,
                 expect_error="PreparedExpired", quiet=True)
    await c.call(f, "DeleteRun", RunId=run)


async def _jobs(c: Check):
    f = "JobController"
    jobs = [j["Name"] for j in await c.read(f, "Jobs")]
    await c.call(f, "ValidateJob", Name="no-such-job", Parameters=[], expect_error="UnknownJob")
    await c.call(f, "AnswerJobQuestion", Answer="yes", expect_error="NoQuestionPending")
    await c.call(f, "PauseJob", expect_error="NoJobRunning")
    await c.call(f, "ResumeJob", expect_error="NoJobRunning")
    if c.job in jobs:
        report = await c.call(f, "ValidateJob", Name=c.job, Parameters=[])
        steps = (report or {}).get("AskFirstSteps", [])
        await c.call(f, "RunJob", Name=c.job, Parameters=[], AcknowledgedSteps=list(steps),
                     MaximumDuration=600.0, ClientRequestId="", needs=("motion", "light"),
                     timeout=600)
    else:
        c.skip(f, ("ValidateJob", "RunJob"), f"no job {c.job!r} (--job NAME)")
    await c.call(f, "AbortJob")


async def _handover(c: Check):
    f, h = "LabwareTransferSiteController", "HandoverController"
    await c.call(f, "LabwareDelivered", HandoverPosition=HANDOVER,
                 expect_error="InvalidCommandSequence")
    await c.call(f, "PrepareForInput", HandoverPosition={**HANDOVER, "Position": "Nowhere"},
                 InternalPosition=1, LabwareType="plate", LabwareUniqueID="x",
                 expect_error="ValidationError")
    await c.call(h, "ResetHandover", ExpectedState="ready for output", PlatePresent=False,
                 LabwareType="", LabwareUniqueId="", expect_error="StateChanged")
    plate = c.ctx.get("plate") or "plate"
    ok = await c.call(f, "PrepareForInput", HandoverPosition=HANDOVER, InternalPosition=1,
                      LabwareType=plate, LabwareUniqueID="silacheck-1", needs=("motion",),
                      accept=("InvalidCommandSequence",))
    if ok is None:
        return c.skip(f, ("LabwareDelivered", "PrepareForOutput", "LabwareRemoved"),
                      "PrepareForInput did not run (--motion, a taught loading position)")
    await c.call("StageController", "MoveBy", X=10.0, Y=0.0, expect_error="HandoverInProgress")
    await c.call(f, "LabwareDelivered", HandoverPosition=HANDOVER)
    await c.call(f, "PrepareForInput", HandoverPosition=HANDOVER, InternalPosition=1,
                 LabwareType=plate, LabwareUniqueID="silacheck-2",
                 expect_error="InvalidCommandSequence")  # a plate is already on the stage
    await c.call(f, "PrepareForOutput", HandoverPosition=HANDOVER, InternalPosition=1)
    await c.call(f, "LabwareRemoved", HandoverPosition=HANDOVER)
    if c.allowed["home"]:   # recovery: ResetHandover, then Home ends it
        await c.call(h, "ResetHandover", ExpectedState="idle", PlatePresent=False,
                     LabwareType="", LabwareUniqueId="")
        await c.call("StageController", "Home", Axes=["X", "Y"], timeout=300, quiet=True)


async def _lock(c: Check):
    f = "LockController"
    await c.call(f, "LockServer", LockIdentifier="silacheck", Timeout=60)
    await c.call(f, "LockServer", LockIdentifier="other", Timeout=60,
                 expect_error="ServerAlreadyLocked")
    c.lock_id = "intruder"
    await c.call("StageController", "MoveBy", X=0.0, Y=0.0, expect_error="InvalidLockIdentifier",
                 quiet=True)
    await c.call("StageController", "Stop")                # stops stay open to every client
    c.lock_id = "silacheck"
    await c.call("StageController", "MoveBy", X=0.0, Y=0.0, quiet=True)   # the holder works on
    remaining = await c.read("InstrumentController", "LockRemainingTime")
    c.record("InstrumentController.LockRemainingTime", "ok" if remaining else "fail",
             f"locked: {remaining}")
    await c.call(f, "UnlockServer", LockIdentifier="wrong", expect_error="InvalidLockIdentifier")
    await c.call(f, "UnlockServer", LockIdentifier="silacheck")
    c.lock_id = ""
    await c.call(f, "UnlockServer", LockIdentifier="silacheck", expect_error="ServerNotLocked")
    await _lock_expiry(c)


async def _cancel_and_stop(c: Check):
    f = "CancelController"
    await c.call(f, "CancelCommand", CommandExecutionUUID=str(uuid.uuid4()),
                 expect_error="InvalidCommandExecutionUUID")
    await c.call(f, "CancelAll")
    report = await c.call("InstrumentController", "StopAll")
    if report and any(r["Outcome"] == "failed" for r in report["Report"]):
        c.record("InstrumentController.StopAll", "fail", f"a subsystem failed: {report}")


async def _service(c: Check) -> str:
    service = c.features["SiLAService"].properties
    info = {name: await service[name].read() for name in
            ("ServerName", "ServerType", "ServerUUID", "ServerVersion")}
    print(f"Server: {info}", flush=True)
    missing = [f for f in FEATURES if f not in c.features]
    for name in missing:
        c.record(name, "fail", "feature not implemented by the server")
    return info["ServerUUID"]


async def _core(c: Check):
    """The SiLA Service (every feature definition must come back as XML) and the
    connection configuration a cloud or server-initiated setup uses."""
    f = "SiLAService"
    implemented = await c.features[f].properties["ImplementedFeatures"].read()
    bad = []
    for fid in implemented:
        xml = await c.call(f, "GetFeatureDefinition", FeatureIdentifier=fid, quiet=True)
        if xml is None or "<Feature" not in xml["FeatureDefinition"]:
            bad.append(fid)
    c.record(f"{f}.GetFeatureDefinition", "fail" if bad else "ok",
             f"no definition for {bad}" if bad else f"{len(implemented)} feature definitions")
    await c.call(f, "GetFeatureDefinition", FeatureIdentifier="org.example/x/Nope/v1",
                 expect_error="UnimplementedFeature")
    name = await c.features[f].properties["ServerName"].read()
    await c.call(f, "SetServerName", ServerName=name)  # the same name: nothing changes
    f = "ConnectionConfigurationService"
    await c.call(f, "DisconnectSiLAClient", ClientName="silacheck-none", Remove=False,
                 expect_error="InvalidSiLAClient")
    # Toggle the server-initiated mode and set it back: it is saved on the microscope, and a
    # workcell's cloud connection drops while it is off.
    on = await c.features[f].properties["ServerInitiatedConnectionModeStatus"].read()
    toggle = ["EnableServerInitiatedConnectionMode", "DisableServerInitiatedConnectionMode"]
    for command in (toggle[::-1] if on else toggle):
        await c.call(f, command, needs=("teach",))
    c.record(f"{f}.ConnectSiLAClient", "skip", "connects the server out to a client; per site")


async def _lock_expiry(c: Check):
    """A lock that times out is reported to IsLocked subscribers without anyone asking."""
    f = "LockController"
    await c.call(f, "LockServer", LockIdentifier="short", Timeout=1, quiet=True)
    stream = await c.features[f].properties["IsLocked"].subscribe()
    try:
        seen = []
        deadline = time.monotonic() + 4.0
        while time.monotonic() < deadline and seen[-1:] != [False]:
            seen.append(await asyncio.wait_for(anext(stream), timeout=4.0))
    except asyncio.TimeoutError:
        pass
    finally:
        stream.cancel() if hasattr(stream, "cancel") else stream.close()
    c.record(f"{f}.IsLocked", "ok" if seen[-1:] == [False] else "fail",
             f"a 1 s lock expired, subscribers saw {seen}")


async def run_check(client, motion=False, light=False, home=False, teach=False, intensity=10.0,
                    job="autofocus_here_macro") -> Check:
    """Run every step; returns the Check with its results."""
    allowed = {"motion": motion, "light": light, "home": home, "teach": teach}
    c = Check(client, allowed, intensity, job)
    await _service(c)
    for feature in CORE + FEATURES:
        if feature in c.features:
            await c.read_properties(feature)
    await _core(c)
    await _devices(c)
    for step in (_camera, _illumination, _stage, _objective, _autofocus, _plates, _imaging,
                 _rundata, _jobs, _handover, _lock, _cancel_and_stop):
        await step(c)
    if teach and c.ctx.get("reset_plate"):
        await c.call("TeachingService", "ResetPlatePlacement", Labware=c.ctx["reset_plate"])
    else:
        c.skip("TeachingService", ("ResetPlatePlacement",), "needs --teach")
    _untouched(c)
    return c


def _untouched(c: Check) -> None:
    for feature in CORE + FEATURES:
        feat = c.features.get(feature)
        for name in list(feat.commands) + list(feat.properties) if feat else []:
            if f"{feature}.{name}" not in c.touched:
                c.record(f"{feature}.{name}", "fail", "not exercised by the check")


async def _discover(args) -> tuple:
    """Host and port of the server found over mDNS (by --name / --uuid, else the only one)."""
    from sila.client.discovery import Discovery
    async with Discovery() as discovery:
        if args.uuid or args.name:
            service = await discovery.wait_for(uuid=args.uuid or None, name=args.name or None,
                                               timeout=args.discover_timeout * 1000)
        else:
            await asyncio.sleep(args.discover_timeout)
            services = list(discovery.services.values())
            if len(services) != 1:
                raise SystemExit(f"{len(services)} SiLA servers found; pick one with --name "
                                 "or --uuid (see --list).")
            service = services[0]
    print(f"Found {service.name} ({service.uuid}) at {service.addresses[0]}:{service.port}")
    return service.addresses[0], service.port


async def _connect(args) -> Client:
    # Not Client.discover: in unitelabs-sila 0.14 it drops TLS settings and the timeout.
    host, port = await _discover(args) if args.discover else (args.host, args.port)
    root = open(args.ca, "rb").read() if args.ca else None
    return Client(ClientConfig(hostname=host, port=port, tls=args.tls,
                               root_certificates=root, default_timeout=60_000))


async def _list(seconds: float) -> int:
    """Print the SiLA servers that announce themselves on the network."""
    from sila.client.discovery import Discovery
    async with Discovery() as discovery:
        await asyncio.sleep(seconds)
        services = list(discovery.services.values())
    for s in services:
        print(f"{s.name}  uuid={s.uuid}  {', '.join(s.addresses)}:{s.port}")
    if not services:
        print("No SiLA server found (multicast blocked? try --host/--port).")
    return 0 if services else 1


async def _main(args) -> int:
    if args.list:
        return await _list(args.discover_timeout)
    client = await _connect(args)
    async with client:
        c = await run_check(client, args.motion, args.light, args.home, args.teach,
                            args.intensity, args.job)
    failed = [r for r in c.results if r[1] == "fail"]
    counts = {s: sum(1 for r in c.results if r[1] == s) for s in ("ok", "fail", "skip")}
    print(f"\n{counts['ok']} ok, {counts['fail']} failed, {counts['skip']} skipped")
    if args.json:
        with open(args.json, "w") as fh:
            json.dump([dict(zip(("element", "status", "detail"), r)) for r in c.results], fh,
                      indent=1)
    return 1 if failed else 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=50052)
    p.add_argument("--tls", action="store_true", help="connect with TLS")
    p.add_argument("--ca", help="PEM file of the CA that signed the server certificate")
    p.add_argument("--list", action="store_true",
                   help="only list the SiLA servers found over mDNS and exit")
    p.add_argument("--discover", action="store_true", help="find the server over mDNS")
    p.add_argument("--uuid", help="with --discover: the server UUID")
    p.add_argument("--name", help="with --discover: the server name")
    p.add_argument("--discover-timeout", type=float, default=10.0, help="seconds")
    p.add_argument("--motion", action="store_true", help="also run steps that move the stage")
    p.add_argument("--light", action="store_true", help="also run steps that switch light on")
    p.add_argument("--home", action="store_true", help="also home the stage (end switches)")
    p.add_argument("--teach", action="store_true",
                   help="also overwrite taught positions, foci and the plate placement")
    p.add_argument("--job", default="autofocus_here_macro",
                   help="saved job RunJob runs with --motion --light")
    p.add_argument("--intensity", type=float, default=10.0,
                   help="illumination intensity for the light steps, percent of the range")
    p.add_argument("--json", help="write the results to this file")
    return asyncio.run(_main(p.parse_args(argv)))


if __name__ == "__main__":
    sys.exit(main())
