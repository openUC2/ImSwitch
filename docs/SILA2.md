# SiLA 2 server (lab-automation workcells)

ImSwitch serves the microscope as a [SiLA 2](https://sila-standard.com) device. In a
lab-automation workcell (for example UniteLabs) the microscope is one station among an incubator,
a plate hotel, a liquid handler and a robot arm; the workcell's scheduler runs the workflow and
calls the microscope's functions as steps. The server is built on the UniteLabs connector kit
(`unitelabs-cdk`); the code is `SiLa2Manager` (server lifecycle), `SiLa2Controller` and
`controllers/sila2/` (the interface contract in `fdl/`, the handlers in `server/`, ImSwitch
access in `io/`) and `model/workcell_lock.py` (the lock and hand-over against the UI). The
interface is the one UniteLabs and openUC2 agreed on 2026-12-03:
`controllers/sila2/fdl/DECISIONS.md` gives the reasons, `IMPLEMENTATION.md` the plan. Background and diagrams for users: openUC2 docs, Development → Software →
Lab automation (SiLA 2).

## Role in a workcell

The microscope is a passive device: it does not plan, it exposes functions. The scheduler
decides when a plate arrives, what is imaged and where the plate goes next. ImSwitch keeps what
only the instrument knows: its stage frame and travel limits, the taught plate origins and
loading position, its objectives, illumination and saved jobs, and its refusals.

| The workcell does | The microscope does |
|---|---|
| Plans the workflow, holds inventory and sample identity | Moves, focuses, illuminates, images |
| Moves plates with the robot | Hand-over side: light off, stage to the loading position |
| Locks the microscope for the duration of a workflow | Keeps the ImSwitch UI out while locked |
| Stores results in its data system | Writes each run as OME-Zarr under a RunId; returns images on request |

## Enable it

In the UI: **System → Lab automation**. The switch turns the SiLA server on or off; the fields
edit the setup's `sila2` block (server name, description, bind address, port, UUID, discovery,
TLS, UniteLabs cloud endpoint as a host name, hand-over position). "Save" writes the setup file
for the next start, "Save and restart SiLA server" applies it at once (refused while a workcell
holds the lock, a plate hand-over is open or a SiLA command runs). Below the form: the
addresses clients use, the UUID, the instrument state, the readiness issues, the focus guard
and the lock, with "Release lock" for a crashed workcell. Over HTTP:
`SiLa2Controller/getSiLA2Settings` and `setSiLA2Settings` (POST; 422 names a bad value).

In the setup JSON: add `"SiLa2"` to `availableWidgets` and a `sila2` block:

```json
"sila2": {
  "serverName": "FRAME 12",
  "serverPort": 50052,
  "discovery": true
}
```

| Key | Default | Meaning |
|---|---|---|
| `enabled` | `true` | Start the server |
| `serverName`, `serverDescription`, `serverVersion`, `vendorUrl` | | Reported by the SiLA Service feature |
| `serverHost` / `serverPort` | `0.0.0.0` / `50052` | Address the gRPC server binds to |
| `serverUUID` | derived | Unset: a UUID derived from host name and port, the same after every restart. Set it when a workcell must find the instrument after a host-name change |
| `discovery` | `true` | Announce over mDNS, so clients find the server by UUID or name |
| `tls`, `certificateChain`, `privateKey` | off | Serve over TLS; paths to (or PEM text of) the certificate chain and key |
| `cloudEndpoint`, `cloudPort` | none, `443` | UniteLabs cloud endpoint host name, `<tenant cloud endpoint UUID>.unitelabs.io` (not the tenant UUID, ask UniteLabs; a URL is reduced to its host and port); unset = local network only. The log shows each attempt (`[sila.server.cloud_server]`), a warning when it is not up 30 s after the start, and `getSiLA2Status` → `cloud` whether it is connected |
| `handoverPositionName` | `Stage` | Name of the plate hand-over position |
| `plateOrigins` | `{}` | Before 2026-12: SetPlateOrigin's `[dx, dy]` µm per labware. Read once as the first well's position; plates are now kept in `experiment.platePlacements` (docs/WELL_PLATES.md) |

Policy keys of the same block (checked at start; an invalid value stops the server and
`getSiLA2Status` → `error` names the key): `zTowardSample` and `focusCeilingZ` (µm, device
frame) override the focus guard the FRAME calibration measures (see "Focus guard" below),
`focusMargin`, `maxRelativeZ`, `maxZOffset`,
`maxAutofocusRange`, `safeZ` (else the stage's `safePositionZHoming`),
`maxObjectiveFocusDifference`, `requireHoming` / `requireTravelLimits` /
`requirePixelSizeCalibration` (default true on a real stage), `requireCollisionProtection`,
`requirePlateForImaging`, `fallbackTravel` (virtual stage only), `maxIntensityPercent` (per
source), `maxLightOnSeconds`, `maxPositions`, `maxImagesPerRun`, `maxBinaryBytes`,
`maxPendingBinaryBytes`, `maxExportPartBytes`, `preparedLifetime`, `previewRate`,
`evictableHours`, `runRetention`, `publishHttpUrl`, `executionLifetime`; defaults and units in
`fdl/IMPLEMENTATION.md` step 2. The bundled setups carry no `cloudEndpoint`: each instrument
sets its own tenant.

The loading position is the positioner's `sampleLoadingPosition{X,Y,Z}` (device frame, µm),
taught with TeachingService/TeachLoadingPosition or `PositionerController/setSampleLoadingPosition`.

`GET /imswitch/api/SiLa2Controller/getSiLA2Status` reports whether the server runs, its UUID and
address, the last error, the lock, the instrument state, the hand-over state, the plate on the
stage (type and id as the robot announced it), the session id, the constraint revision and the
plate types with a measured placement (`calibratedPlates`).

Network: the workcell needs to reach the port (gRPC over TCP) and, for discovery, mDNS
(UDP 5353 multicast). Guest Wi-Fi, VPNs and VLANs often block multicast; connect by address then.

Discovery announces, on each network interface, that interface's own address
(`DiscoveryConfig.network_interfaces` = all non-loopback IPv4 addresses). Without it the library
announced `127.0.0.1` for a server bound to `0.0.0.0`, and UniteLabs GroundControl on another
computer listed the FRAME as online (its probe falls back to the sender's address) but sent every
request to itself (`ECONNREFUSED 127.0.0.1:50052`). GroundControl keeps the connection and the
feature definitions it saw first: after an update, quit and reopen it.

GroundControl has no Swagger page. The browsable Swagger UI is the REST API of a UniteLabs
Platform tenant (cloud, or UniteLabs Desktop on premises), set up by UniteLabs; the FRAME shows up
there once it is connected to the tenant. ImSwitch's own HTTP API has Swagger at
`/imswitch/api/docs`.

## Features

17 features: 13 with originator `com.openuc2` (MaturityLevel Draft) and 4 SiLA standard
features, byte for byte as in sila_base. The server serves the files in
`controllers/sila2/fdl/` unchanged, with the startup values of the setup (travel limits,
cameras, light sources, labware, objectives, policy) filled in; `test_sila2_contract.py`
checks that in CI. Read `GetFeatureDefinition` for every parameter, constraint and error.

| Feature | What it does |
|---|---|
| `InstrumentController` | State (ready, busy, stopping, handover in progress, recovery required, not ready ...), BusyReasons, ReadinessIssues, ConstraintRevision, SessionId, LockRemainingTime, LastError; **StopAll** stops SiLA, HTTP and UI activity and reports per subsystem |
| `DeviceInformationProvider` | ImSwitch version, setup, stand, firmware |
| `StageController` | Position (10 Hz, device frame), StageOffset, TravelLimits, Z safety values, ReferenceFocus, HomingState; MoveTo, MoveBy (XY), MoveFocusTo, MoveFocusBy, RetractFocus, Home, Stop |
| `ObjectiveController` | Objectives (key, pixel size, stored focus), CurrentObjective, TurretPosition; MoveToObjective (light off, Z safe, turret, optional focus correction) |
| `CameraController` | Detectors, DetectorSettings, CameraHealth; SetExposureTime, SetGain, SetBinning, SnapPreview (JPEG) |
| `IlluminationController` | IlluminationSources, IlluminationState; SetIllumination (percent of the range, with an automatic switch-off), SwitchOff, SwitchOffAll |
| `AutofocusController` | Autofocus (sweep around Z), FindSample (search around the reference focus) |
| `PlateController`, `TeachingService` | Labware and plate placements of openUC2; GetWellPositions, MoveToWell; teach loading position, plate placement, plate focus, objective focus |
| `ImagingController` | AcquireImage, AcquireImageAt, ImagePositions, ImagePlatePositions, ImageWells (write a run), CaptureImage (returns one image, writes nothing), StopRun |
| `RunDataController` | ActiveRun, LastEndedRun, StorageStatus; ListRuns, GetRun, GetRunByClientRequestId, ListImages, FetchImage(s), FetchLastRunImages, FetchPositionStack, FetchPreview, Prepare/FetchStitchedImage, Prepare/FetchExport(Part), DeleteRun |
| `JobController` | Jobs, JobState; ValidateJob, RunJob (saved Aufgaben jobs), AnswerJobQuestion, Pause/Resume/AbortJob |
| `HandoverController` | HandoverState, LabwareOnStage, LoadingPosition, LastHandoverError; ResetHandover |
| `org.silastandard`: `LabwareTransferSiteController` v1, `LockController` v2, `CancelController` v1, `SimulationController` v1 | Plate hand-over, lock, cancel, simulation mode (fixed by the setup) |

Rules every command follows (DECISIONS.md DP6, DP8, DP18):

- **Device frame.** All coordinates are motor positions without the stage offset, so an
  operator re-zero changes no SiLA coordinate. StageOffset reports the offset for information.
- **Refusals before anything moves.** Out-of-range values are SiLA validation errors from the
  constraints; live checks (homing, travel limits, focus ceiling and reference focus + margin,
  camera health, image counts, busy work, an open hand-over) are validators that raise the
  command's defined errors at initiation.
- **One mover at a time.** Every command that moves, lights or acquires is observable, SINGLE
  and takes a server-wide motion reservation as its last validator; a second one gets
  InstrumentBusy. Stops (Stop, StopRun, AbortJob, StopAll, SwitchOff) are never refused.
- **True outcomes.** A stopped or failed run raises AcquisitionStopped, AcquisitionFailed,
  DeadlineExceeded, JobAborted or JobFailed; its images stay fetchable under its RunId.
- **Images.** Runs are stored as OME-Zarr in `<data>/SiLA/<date>_<RunId>/` with `run.json`;
  no response contains a file path. Intermediate responses carry one record and a
  rate-limited JPEG per stored image. Large binaries come only from unobservable Fetch
  commands (OutputBitDepth 8 or 16, MaximalEdgeLength); exports come in whole-file ZIP parts.
  A ClientRequestId makes a retry return the earlier run.

Plates: ImagePlatePositions takes offsets from the A1 centre in the UniteLabs labware frame (Y
toward row A); the server flips them into ImSwitch's plate frame and applies the taught
placement. ImagePositions takes plain device-frame coordinates and needs no labware.

### Focus guard

Two values keep the objective out of the sample: the Z direction towards the sample and the
focus ceiling, the Z no interface may pass towards the sample (UI, HTTP, jobs and SiLA alike;
a refused move is 409 `{reason: focusCeiling}`). The FRAME calibration measures both: its step
"Z direction towards the sample" moves Z off its end switch and, without an overview camera,
asks the operator whether the objective went towards the sample or away from it; the first
objective's focus sweep measures the direction in any case. The ceiling is the focus nearest
the sample of all calibrated objectives plus `focusCeilingMarginUm` (300 µm). Both are stored
as stage properties (`zTowardSample`, `focusCeilingZ` in the positioner's managerProperties) and
apply at once; the SiLA constraints and `ConstraintRevision` follow, like after the travel step.
`sila2.zTowardSample` / `sila2.focusCeilingZ` override them. Until a calibration ran, a real
stage reports the readiness issue `focus guard not set`, and the SiLA server refuses Z moves
towards the sample (FocusGuardNotSet); the UI is not limited then.

### Plate hand-over

The microscope is the passive side of the SiLA labware-transfer pair; the robot implements
Labware Transfer Manipulator Controller.

```mermaid
sequenceDiagram
  participant S as Scheduler
  participant R as Robot
  participant M as Microscope
  S->>M: LockServer(id, timeout)
  S->>M: PrepareForInput(Stage, 1, type, id)
  Note over M: everything off, Z away, XY, then Z to the loading position
  S->>R: PrepareForOutput / PutLabware
  S->>M: LabwareDelivered(Stage)
  S->>M: ImagePositions(...) or ImageWells(...) or RunJob(...)
  S->>M: PrepareForOutput(Stage, 1)
  S->>R: GetLabware
  S->>M: LabwareRemoved(Stage)
  S->>M: UnlockServer(id)
```

Between Prepare and LabwareDelivered / LabwareRemoved nothing moves or lights up: SiLA motion
commands get HandoverInProgress, HTTP moves 423, other starters a busy refusal. The state is
kept in `<config>/sila2_handover.json`; a restart during a hand-over comes back as
"recovery required" (ResetHandover with the expected state, then Home). Refusals of the
standard commands are InvalidCommandSequence with the cause as message prefix;
HandoverController.LastHandoverError gives it as an enumeration.

### Teaching (once per instrument and plate type)

1. Home the stage, jog it to where the gripper can put a plate, then
   TeachingService/TeachLoadingPosition. Saved in the setup (device frame).
2. Put a plate of the type on the stage and measure well centres (device frame) with
   TeachPlatePlacement: one point sets the position, two far apart also the angle. Saved as the
   ImSwitch plate placement, the same the plate map's "Place plate" measures.
3. Focus on the plate and call TeachPlateFocus for each objective, and TeachObjectiveFocus on
   one spot for both objectives (MoveToObjective with FocusCorrection needs both from this
   session on the same plate).

### Lock

The scheduler locks the microscope with the standard LockController v2 (LockServer with an
identifier and a timeout in s; 0 = none). While locked:

- Every command that moves, lights, acquires, teaches or writes the setup needs the lock
  identifier (`InvalidLockIdentifier` otherwise). Stops, reads, fetches, CancelController and
  SimulationController stay open to every client.
- The ImSwitch HTTP API, and with it the UI, may read and stop but not move, switch light or
  start: those requests get **423 Locked**. Busy checks refuse other starters.
- The timeout runs from the holder's last call or the progress of a run it started; the clock
  is monotonic. InstrumentController.LockRemainingTime shows it.
- `POST /imswitch/api/SiLa2Controller/releaseWorkcellLock` frees the microscope by hand when a
  workcell crashed while holding it.

While nobody holds the lock, calls without the identifier are accepted (UniteLabs decision
D2). The unitelabs client always sends the metadata a server declares; send an empty
identifier then.

## Checking an instrument: `imswitch-sila-check`

A SiLA client in the style of the
[UniteLabs client tutorial](https://docs.unitelabs.io/connector-development/tutorial/build-a-sila-client/)
that finds the server over mDNS (or takes host and port), reads every property, takes one value
from every observable property, calls every command and checks the refusals, including the core
SiLA Service (every feature definition) and Connection Configuration Service. Every element of
every feature is either run or listed as skipped; the exit code is 1 when one fails. It needs
only `unitelabs-sila` (`imswitch/sila_check.py`), so it runs on the workcell's computer too.

```bash
imswitch-sila-check --list
```

```bash
imswitch-sila-check --discover --name "FRAME 12"
```

```bash
imswitch-sila-check --host 192.168.1.42 --port 50052
```

```bash
imswitch-sila-check --discover --name "FRAME 12" --motion --light --intensity 10 --json report.json
```

| Flag | Adds |
|---|---|
| (none) | Properties, simulation mode, camera settings, preview, refusals (constraints, validators, unknown runs), the lock, cancel, StopAll |
| `--motion` | Small moves (50 µm), Z away and back, RetractFocus, the exclusive-motion refusal, MoveToObjective, MoveToWell, the hand-over sequence |
| `--light` | SetIllumination at `--intensity` percent (default 10) for 2 s, CaptureImage, AcquireImage |
| `--motion --light` | Autofocus, FindSample, AcquireImageAt, ImagePositions (with a ClientRequestId retry), ImagePlatePositions, ImageWells, StopRun of a running run, every RunData fetch and export, RunJob (`--job`, default `autofocus_here_macro`) |
| `--teach` | TeachPlatePlacement (96-well plate, A1 at the current position), TeachPlateFocus, TeachObjectiveFocus, TeachLoadingPosition, ResetPlatePlacement: overwrites taught values; toggles the server-initiated connection mode and sets it back |
| `--home` | Homing, and the hand-over recovery (ResetHandover, then Home) |

On a real instrument run it without flags first; add `--motion` and `--light` only with the
stage free and nobody looking into the light path, `--teach` only on purpose. On the virtual
microscope with every flag: 147 ok, 0 failed, 1 skipped (ConnectSiLAClient needs a client on
the site).

CI runs it against the virtual microscope with everything except homing, plus a test that the
lock keeps HTTP moves out (`imswitch/imcontrol/_test/api/test_sila2.py`, step "SiLA 2 check" in
`test.yml`).

### A client built from the tutorial alone

On 2026-11-26 a fresh coding agent (no access to ImSwitch's code or docs) was given only the
tutorial and the running virtual server, with this brief:

> Build a test client that locates the SiLA server "Virtual FRAME" on the network by discovery,
> connects to it, and tests all of its endpoints, following
> https://docs.unitelabs.io/connector-development/tutorial/build-a-sila-client/. Treat the
> server as a black box: learn its features from GetFeatureDefinition. Read every property,
> take a value from every observable property, call every command, and provoke every declared
> error. Report coverage, failures, and everything in the feature definitions that made the
> client hard to write.

(This was the interface before 2026-12-03.) In about 30 minutes it covered all 85 elements of
the 8 features and found 8 server faults,
all fixed and now tested by `imswitch-sila-check`: moves and autofocus were not refused during
a scan, a second scan gave an undefined error, bad JSON and an empty well list were not
validation errors, an internal position other than 1 was accepted, a timed-out lock was not
pushed to IsLocked subscribers, and the server-initiated connection mode failed (the connector
had no file to save it to; now `<config>/sila2_connections.json`). Its integrator complaints
added TravelLimits, LoadingPosition, Illumination and ExposureTimes, plainer descriptions, and
one-line logs for refusals (refusals took 0.1–0.3 s while a traceback was rendered, now 1 ms).
Repeat the run after larger changes.

### Extending it with an AI coding agent

The check is meant to grow with the features. To have an agent extend it, give it this page,
the client tutorial above and the running server:

> The SiLA server of this ImSwitch runs at `<host>:<port>`. Read `docs/SILA2.md`,
> `controllers/sila2/fdl/` (the contract), `controllers/sila2/server/features/` and
> `imswitch/sila_check.py`. Add steps to `sila_check.py` so
> every command and property is called, including the defined errors of the refusals, with
> motion, light and setup writes behind the existing flags. Run it against the virtual
> microscope until it passes, and report anything that looks like a server bug instead of
> changing the check to pass.

## Limits and open points

- Not tested on hardware: everything above runs on the virtual microscope. Step 15 of
  `fdl/IMPLEMENTATION.md` (focus ceiling and margins per stand, the unit of A, the travel
  calibration refresh, transfer times through the UniteLabs cloud) is open, and so are the
  confirmations in DECISIONS.md "Answers of openUC2".
- Imaging uses one software loop per position, channel and plane (`io/acquisition.py`), not
  the experiment controller's hardware-timed scans; ImageWells stores one OME-Zarr per field,
  not the HCS plate layout.
- Runs started from the ImSwitch UI or HTTP are not in the SiLA run index: a microscope used
  over SiLA is not driven from the UI at the same time, and the lock keeps the UI from starting
  acquisitions while a workcell holds it.
- ImageWells stores one OME-Zarr per field (with `Well` and `Field` in each record), not the
  NGFF HCS plate layout (one store with plate / row / column / field groups) that viewers such
  as napari-ome-zarr and OMERO open as a plate.
- No plate-presence sensor: LabwareDelivered is taken on trust.
- Library notes for UniteLabs (unitelabs-sila 0.14 / cdk 0.18) are in DECISIONS.md, "CDK
  changes requested from UniteLabs"; `Client.discover()` also drops its TLS arguments (the check
  uses `Discovery.wait_for`).
- Discovery notes for UniteLabs: with no `network_interfaces`, a server on `0.0.0.0` announces
  `find_ip_addresses("0.0.0.0")`, which is `[<LAN>, "127.0.0.1"]` or only `127.0.0.1` when the host
  name does not resolve. GroundControl 1.39 stores the `127.0.0.1` A record; its online probe falls
  back to the sender's address, but a cached client does not, and two servers announcing
  `127.0.0.1:50052` share one entry in its address lookup.
