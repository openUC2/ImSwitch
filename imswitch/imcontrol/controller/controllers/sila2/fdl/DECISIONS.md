# ImSwitch SiLA 2 interface: final decisions of the design board

The board accepts the merged candidate as the base, with the round-2 amendments below. All 6 personas named the merged candidate as their base in both rounds (6 of 6). The final interface has 13 custom features (originator `com.openuc2`, MaturityLevel `Draft`) and 4 standard features (`LabwareTransferSiteController` v1, `LockController` v2, `CancelController` v1, `SimulationController` v1).

The largest changes from the merged candidate:

- Every command that returns a large binary is now unobservable. Slow work runs first in an observable `Prepare` command with a small result. Reason: CDK 0.18 encodes the result of an observable command when the body returns. A binary above 2 MiB then expires 60 s later, also when the client asks for it later.
- The client-paced, unobservable `FetchImages` replaces the download-waiting stream `FetchRunImages`. Reason: the public API of unitelabs-sila 0.14.2 has no hook that tells the server that a download completed.
- The board removed `LastRun`. `LastCompletedRun` is now `LastEndedRun` (any terminal state).
- Plate offsets use the axis directions of the UniteLabs labware frame: Y points toward row A.
- States are `enum.Enum` on the server, so the XML shows the CDK wire values (`idle`, `recovery required`).
- The server publishes `SimulationController`. `HandoverService` is now `HandoverController`. The stage position has no A axis; `ObjectiveController.TurretPosition` reports the turret.

## Decisions of UniteLabs on 2026-12-03

UniteLabs answered the open decisions D1 to D5 of the review. They change DP11 and DP16 below. The XML files already include the changes.

| ID | Decision | Effect on this interface |
|---|---|---|
| D1 | Read the travel limits at server start and set them as SiLA min and max constraints on the move commands. The client and the server both check them. | As DP3. |
| D2 | The lock identifier is optional. A client chooses if it locks the server. | As DP7: a call without a lock identifier is accepted while no client holds the lock. |
| D3 | Number objective slots 1 and 2. When the slots have names, use the names. Detectors and other devices are selected by name. | `MoveToObjective` takes `Objective` (String, Set constraint): the slot names when every slot has a unique name, else "1" to "N". `Objectives[].Key` gives the value per slot. |
| D4 | One command writes images to a file, and one returns them. The one that returns takes the bit depth and the maximum size, with constraints for the bounds. | `AcquireImage`, `AcquireImageAt` and the multi-position commands write a run and return records and previews only (`ReturnImage` and the inline `Image` are removed). The new unobservable `CaptureImage` returns one image and writes no file. `CaptureImage`, `FetchImage`, `FetchImages`, `FetchLastRunImages` and `FetchPositionStack` take `OutputBitDepth` (Set 8, 16) and `MaximalEdgeLength` (64 to the longest camera edge, set at startup). |
| D5 | Support the labware of the openUC2 software, and plain coordinates and position lists without labware. Higher-level software has its own coordinate system and labware definitions. | `ImagePositions` (device frame, no labware) stays the main entry for schedulers. `ImagePlatePositions` and `ImageWells` use the openUC2 labware and placements. The server does not import the UniteLabs labware library. |
| D6 to D8 | openUC2 decides. | See "Open questions". |

## Files and validation

| File | Category | Concern |
|---|---|---|
| `StageController-v1_0.sila.xml` | microscopy.stage | Position, offset, travel limits, Z safety values, XY and Z moves, homing, stop |
| `ObjectiveController-v1_0.sila.xml` | microscopy.objective | Objectives, turret state and position, Z-safe objective change |
| `CameraController-v1_0.sila.xml` | microscopy.camera | Camera info, exposure, gain, binning, health, JPEG preview |
| `IlluminationController-v1_0.sila.xml` | microscopy.illumination | Lasers, LEDs, LED-matrix channels, automatic switch-off |
| `AutofocusController-v1_0.sila.xml` | microscopy.focus | Autofocus, sample search |
| `PlateController-v1_0.sila.xml` | microscopy.labware | Labware, plate placements, well positions, move to well |
| `TeachingService-v1_0.sila.xml` | microscopy.teaching | Loading position, plate placement, plate focus, objective focus |
| `ImagingController-v1_0.sila.xml` | microscopy.imaging | Snapshot here, snapshot at one position, coordinate lists, plate positions, wells, stop |
| `RunDataController-v1_0.sila.xml` | microscopy.data | Runs, last ended run, records, image fetch, stacks, previews, stitched image, export, delete |
| `JobController-v1_0.sila.xml` | microscopy.jobs | Saved Aufgaben jobs, questions, pause, resume, abort |
| `InstrumentController-v1_0.sila.xml` | microscopy | State, busy reasons, readiness, constraint revision, lock time, last error, StopAll |
| `DeviceInformationProvider-v1_0.sila.xml` | microscopy | Versions, setup, stand |
| `HandoverController-v1_0.sila.xml` | microscopy.handover | Hand-over state, labware on stage, loading position, last error, reset |
| `LabwareTransferSiteController-v1_0.sila.xml` | org.silastandard | Standard v1, byte-identical to sila_base |
| `LockController-v2_0.sila.xml` | org.silastandard | Standard v2, byte-identical to sila_base |
| `CancelController-v1_0.sila.xml` | org.silastandard | Standard v1, byte-identical to sila_base |
| `SimulationController-v1_0.sila.xml` | org.silastandard | Standard v1, byte-identical to sila_base |

The generator `_gen/features.py` writes the 13 custom files. `_gen/build.py` copies the 4 standard files and validates all files. Edit the generator, not the XML. Run `python3 _gen/build.py` in this folder.

Validation results:

- `xmllint --schema` with the SiLA 1.1 `FeatureDefinition.xsd` of unitelabs-sila 0.14.2: 17 of 17 files are valid.
- Reference check: no undefined or unused data type or error in any custom file.
- `Feature.from_definition` of unitelabs-sila 0.14.2 (`_gen/parse_check.py`, run with `arch -x86_64` because the venv is x86_64): 17 of 17 files parse.
- The 4 standard files are byte-identical to sila_base.
- The 2019 `FeatureDefinition.xsd` of sila_base refuses the 13 custom files for one reason only: its originator pattern `[a-z][a-z\.]*` has no digits, so `com.openuc2` fails. The SiLA 1.1 XSD allows `[a-z][a-z0-9]*(\.[a-z][a-z0-9]*)*`. No other error.

Each startup constraint has the XML comment `<!-- startup value: ... -->` with its source. The example values come from the FRAME setup snapshot. Its travel limits are X 0 to 118,000 µm, Y 0 to 82,000 µm and Z -5,000 to 12,000 µm. Its focus ceiling is 4,000 µm.

> Estimate: the fixture travel limits and the focus ceiling are illustrative. Basis: the bundled FRAME setup has no travel limits yet. A running server writes the values of its own setup.

## How the board decided

The chair counted the round-2 positions of the 6 personas (gitlab, docs, cdk, microscopy, automation, meeting). Where a vote rested on a claim about the CDK, ImSwitch or the UniteLabs docs, the chair checked the claim in the source. Evidence beat votes in 4 places; each table says so.

The chair checked these facts:

| Claim | Result | Source |
|---|---|---|
| SINGLE holds only during initiation (meeting, round 2) | False. `execute()` enters `command_execution_scope` again around the whole body and the response encode. A repeat during the run gets `CommandExecutionNotAccepted` from the scope, but `validate` runs first, so the motion reservation answers with `InstrumentBusy`. A short race exists between the scope release in `initiate` and the new scope in the task. | unitelabs-sila 0.14.2 `sila/server/observable_command.py` (`initiate` and `execute`), `sila/framework/common/server.py` (`command_execution_scope`, SINGLE branch) |
| A binary in an observable result expires 60 s after completion | True. The CDK encodes the responses when the body returns. `BinaryTransfer.valid_for` is 60 s from `created_at`; a download does not extend it. | `observable_command.py` `execute`, `sila/framework/binary_transfer/binary_transfer.py` |
| The server cannot see a completed chunk download through public API | True. `download_chunk` and `delete_binary` have no hook. | `sila/server/binary_transfer_handler.py` |
| Stock `LockIdentifier` refuses every protected call while no client holds the lock | True. `intercept` raises `InvalidLockIdentifier` when `self.feature.lock is None`. Lock expiry uses `datetime.now()`. | CDK `features/core/lock_controller/lock_controller.py` |
| `add_constraint` appends and refuses structures | True. | CDK `sila/common/feature.py` `add_constraint` |
| A CDK enum goes on the wire lower case with spaces | True. `_name_to_value` returns `name.lower().replace("_", " ")`. | CDK `sila/data_types/enum.py` |
| CDK 0.18 ships a SimulationController base | True. | CDK `features/core/simulation_controller/simulation_controller_base.py` |
| UniteLabs labware frame: A1 back left, origin front-left, +Y to the back | True. | docs.unitelabs.io `/concepts/operate/deck/#labware` |
| ImSwitch plate frame: offsets from A1, columns +x, rows +y | True. | `imswitch/imcontrol/model/labware/placement.py` `plate_vector`, `to_stage` |
| Travel limits are in the device frame | True. | `PositionerManager.setTravelLimits`, `getTravelLimitsUser`, `checkTravelLimits` |

## Decision points

Tallies use round-2 positions. A heading with "(evidence)" is a decision where evidence decided against the count or broke a tie.

### DP1 Feature split and names

| | |
|---|---|
| Outcome | 13 custom features: Stage, Objective, Camera, Illumination, Autofocus, Plate, TeachingService, Imaging, RunData, Job, Instrument (with `StopAll`), DeviceInformationProvider, **HandoverController**. 4 standard: LabwareTransferSite v1, Lock v2, Cancel v1, **SimulationController v1**. Focus lock is out of v1. The board removed `DeviceInformationProvider.SimulationMode`, because the standard feature carries it. |
| Tally | Split: 6 of 6. Publish SimulationController: 6 of 6 (meeting on the condition that the call for the current mode succeeds, which the outcome meets). Rename to HandoverController: 5 for, 0 against, meeting neutral. |
| Rationale | BEST_PRACTICES `test-always-include-simulation-mode` asks for the feature, and every reference connector publishes it. `err-start-real-mode-failed` defines the behavior of a fixed mode: a call for the current mode is a no-op success, a call for the other mode raises `StartRealModeFailed` or `StartSimulationModeFailed` and names the loaded setup. The connector never changes the setup by itself (AGENTS.md: `setSetupFileName` is ask-first). A feature with status properties and a recovery command is a Controller (`name-suffix-by-role`). |
| Dissent | None left. cdk, automation and meeting withdrew "dead endpoint". |

### DP2 Coordinate frame

| | |
|---|---|
| Outcome | Device frame for all SiLA coordinates. `StageController.StageOffset` is observable, for information. One io function converts plate placements with the live offset. `run.json` and an OME MapAnnotation record `frame=device` and the stage offset at acquisition. |
| Tally | 6 of 6. |
| Rationale | ImSwitch stores and checks the travel limits, the loading position and the transport position in the device frame. In this frame, an operator re-zero changes no constraint and no taught workcell position. The OME record lets a Fiji user match image positions to the UI (microscopy). |
| Dissent | None. |

### DP3 Travel-limit constraints after a calibration or an offset change; relative moves

| | |
|---|---|
| Outcome | (1) At start, one idempotent helper writes the full constraint list of each parameter (replace, never append) and a factory builds the constrained structure types before `Connector.register`. (2) ImSwitch emits `sigTravelLimitsChanged`. The server takes the motion reservation (it waits until no motion command runs), replaces the bounds in place on every registered copy, releases the reservation and increments `InstrumentController.ConstraintRevision`. Clients key their definition cache on (`SessionId`, `ConstraintRevision`). (3) The live validators read the current limits at once, also before the replacement. (4) ImSwitch keeps its HTTP 409 check, mapped to `StageLimitReached`. (5) Only if the gRPC decoder test fails: restart the SiLA server with new feature instances, only while no execution and no hand-over is open, with `InstrumentController.State` = `restarting` first. An offset change touches no constraint (DP2). `MoveBy`: static bound ±(max − min) per axis; the validator reads the position under the motion reservation and checks position + distance against the live limits. |
| Tally | In-place replacement: 6 of 6. Restart as guarded fallback: 5 (gitlab, cdk, microscopy, automation, meeting) to 1 (docs: no restart path). |
| Rationale | `register_feature` refuses after start, so a restart stops the whole gRPC server and drops every running execution and subscription, which kills a running plate scan. `add_constraint` appends: a second call after a SiLA restart gives 2 `MaximalInclusive` elements and breaks the XSD, so the helper must replace. The validator, not the constraint, is the safety guarantee (`dt-validation-error-for-fully-dynamic-constraints`). The replacement waits for the reservation. This meets the docs condition that no running execution sees its bound change. |
| Dissent | docs: no restart path at all. Recorded deviation: the UniteLabs error-handling guide says that a constraint's range stays fixed once the server has started. The board asks UniteLabs for a public `set_constraints`. |

### DP4 Z safety model

| | |
|---|---|
| Outcome | Static `sila2.focusCeilingZ` folded into every absolute Z constraint (sample side) and enforced in `PositionerManager` for all interfaces; `FocusGuardNotSet` on a real stage without it. Reference-focus validator: plate focus of the labware on the stage for the objective in the beam, else the objective focus, plus `sila2.focusMargin`. `MoveFocusTo` and `MoveFocusBy` (±100 µm) are separate from `MoveTo` and `MoveBy` (XY only). Imaging Z only through `FocusSettings.ZReference` + `ZOffset` (±200 µm). `FindSample` is relative to the reference. The former `FocusSafety` structure is split into the properties `ZTowardSample`, `FocusCeiling`, `FocusMargin`, `ReferenceFocus` (observable), `SafeFocusPosition`, `MaximumRelativeZ`. New: `FocusSettings.AutofocusChannel` (list 0..1). Deferred to v1.1: focus map, tracking and per-well autofocus strategies. |
| Tally | Merged Z model: 6 of 6. Property split: 5 explicit (gitlab, docs, cdk, automation, meeting), microscopy silent. AutofocusChannel: microscopy, not contested. Focus-map strategies in v1: 1 (microscopy) to 2 (gitlab, meeting: v1.1). |
| Rationale | `op-property-per-value`. A per-objective ceiling as a constraint would change the definition on every turret move. An autofocus channel keeps the sweep from bleaching fluorescence; `AutofocusController.Autofocus` already takes a channel. A focus map adds a run-time Z surface that the ceiling must clamp; it needs the conformance tests first. |
| Dissent | microscopy: focus map and tracking autofocus in v1 (tilt above 50 µm on a FRAME, `getZLiftLeveling`). Open question below. |

### DP5 Position data type and the A axis (evidence)

| | |
|---|---|
| Outcome | `StagePosition` has X, Y, Z only. `ObjectiveController.TurretPosition` (observable, list 0..1, ImSwitch A position, unit to verify) gives the turret to a digital twin. No target type has A; only `MoveToObjective` moves the turret. |
| Tally | 3 to 3. For X, Y, Z + TurretPosition: gitlab, docs, automation. For A inside StagePosition: cdk, microscopy, meeting. |
| Rationale | Evidence broke the tie. All 6 agree that the unit of A is not verified (`stepsizeA`; `objectivePositions` 29,000 and 0 look like steps). `StagePosition` goes into every `ImageRecord`, `run.json` and the OME metadata, so a wrong unit there corrupts stored data. In a separate property the doubt stays local. The atomicity concern (a twin reads 2 properties) is met by `CurrentObjective.State`, which is `moving` while the turret turns. |
| Dissent | cdk, microscopy (atomic X/Y/Z/A snapshot), meeting (meeting decision "X, Y, Z and A"). Recorded as a deviation from the meeting wording. |

### DP6 Execution mode and motion exclusivity (evidence)

| | |
|---|---|
| Outcome | `ExecutionMode.SINGLE` on every observable command that moves, plus a server-wide motion reservation taken in a validator. The reservation is the last validator of each command, so a parameter refusal cannot leak it. The body's `finally` releases it, after the hardware stands still. A watchdog releases a reservation that no body claims within 5 s. A second motion command, also a repeat of the same command, gets `InstrumentBusy` at initiation. Each command description says so, because FDL has no execution mode. |
| Tally | 6 of 6 on the mechanism. |
| Rationale | The source shows that `validate` runs before the SINGLE scope, so the merged text ("repeats get `CommandExecutionNotAccepted`") was wrong. The meeting claim that SINGLE releases after initiation is also wrong: `execute()` holds the scope for the whole body. The race window between the 2 scopes is real, and the reservation closes it. A defined error raised in a validator passes through `initiate` unchanged (`except SiLAError: raise`). |
| Dissent | None. |

### DP7 Lock enforcement

| | |
|---|---|
| Outcome | Standard LockController v2 unchanged. A `LockIdentifier` subclass overrides `intercept` and `from_buffer`. While no client holds the lock, they accept a call without the identifier or with empty bytes. The subclass has an explicit affects list (table "Lock"). Lock expiry and renewal use `time.monotonic()`. The server renews the lock while a run that the lock holder started is active, and stops when the run ends. New `InstrumentController.LockRemainingTime`. While a client holds the lock, HTTP returns 423 for motion and light. |
| Tally | Mandatory subclass with both overrides: 6 of 6. Lock visibility: 6 of 6 (lock holder identity needs authentication; see open questions). Monotonic clock: automation, not contested. |
| Rationale | The stock intercept contradicts the LockController v2 text (after the lock ends, a client need not send the identifier). The unitelabs-sila client checks the declared affects and always sends the identifier, so the overrides matter for third-party clients such as the SiLA Browser. A Raspberry Pi without a real-time clock jumps its clock at the first time synchronization. A wall-clock lock can then expire at once or last for hours. |
| Dissent | None. |

### DP8 Cancel and stop

| | |
|---|---|
| Outcome | CancelController v1 through `find_command_execution` and a stop callback per execution. The cleanup runs inside the command body: catch `asyncio.CancelledError`, await the hardware stop and light off, then re-raise; release the reservation in `finally`. `InstrumentController.State` is `stopping` until the hardware stands still. `StopAll` returns a `StopReport` per subsystem; single stops are idempotent (`WasMoving`, `WasRunning`) and raise only `StopIncomplete`. Motion commands end with `CommandStopped`; runs with `AcquisitionStopped`; jobs with `JobAborted`. Every SINGLE description says that a cancel ends with an undefined error on CDK 0.18. |
| Tally | 6 of 6. |
| Rationale | `CommandExecution.cancel()` sets `FINISHED_WITH_ERROR` at once, before the cleanup. A scheduler that reads "finished" would send a robot onto a stage that still decelerates. Holding the reservation and the `stopping` state gives a true readiness signal. |
| Dissent | None. |

### DP9 Observability of short and data commands (evidence)

| | |
|---|---|
| Outcome | Observable: all motion and acquisition commands, `SnapPreview` (JPEG ≤ 2 MiB, inline), `PrepareExport`, `PrepareStitchedImage`, `DeleteRun`. Unobservable: `FetchImage`, `FetchImages`, `FetchLastRunImages`, `FetchPositionStack`, `FetchPreview`, `FetchExportPart`, `FetchStitchedImage`, setters, teaching, stops, `ResetHandover`, list and get reads. |
| Tally | 6 of 6 in round 2 (gitlab and docs withdrew "FetchImage observable"). |
| Rationale | A binary above 2 MiB in an observable result expires 60 s after completion. An unobservable call creates the binary while the client waits, so the download starts at once. The slow part (building an export or a stitched level) moves into an observable `Prepare` command with a small result. |
| Dissent | None. To verify: the p95 time of `FetchImage` for the largest frame on a Raspberry Pi 5; above about 1 s, add a prepare step (docs, meeting). |

### DP10 Intermediate responses

| | |
|---|---|
| Outcome | One `AcquiredImage` (`ImagePreview`) per stored image, sent after `storage.py` wrote and flushed the image. JPEG at most 256 KiB, always inline. `PreviewEdge` is a list 0..1 of Set {256, 512, 1024}; empty means no previews. The server sends at most `sila2.previewRate` previews per second (default 2); the record is always sent. `PreviewStatus` gives the reason when the record has no preview. `ImageRecord.DisplayMinimum` and `DisplayMaximum` record the 0.1 and 99.9 percentile window of the JPEG stretch. All acquisition commands, also `AcquireImage` and `AcquireImageAt`, send these intermediates. |
| Tally | Per-image record + 256 KiB JPEG: 6 of 6. Rate limit: 6 of 6. Display window: 5 (gitlab, docs, cdk, microscopy, meeting). No 0 sentinel in PreviewEdge: 3 (gitlab, docs, cdk) to 1 (microscopy). |
| Rationale | The intermediate stream per subscriber is unbounded (`Stream()` with `maxsize` 0): a stalled cloud subscriber on a 10,000-position scan could buffer gigabytes. A 12-bit image in uint16 gives a black JPEG without a stretch. A list 0..1 follows the DP18 rule for absent values. |
| Dissent | microscopy: keep 0 as a documented Set value. |

### DP11 Return of a single-position acquisition (evidence)

| | |
|---|---|
| Changed by D4 | `AcquireImage` and `AcquireImageAt` no longer return an image; `CaptureImage` returns one. The rest of this row is the board outcome, kept for the record. |
| Outcome | `AcquireImage` and `AcquireImageAt` return `Run` (`RunSummary`), `Image` (list 0..1: one multi-plane OME-TIFF of the position, at most 2 MiB, only when `ReturnImage` is true and the file fits) and `Images` (records and previews). The response stays at most 3 MiB: previews fill the budget after `Image`; records beyond it come without a preview (`PreviewStatus` = `budget exceeded`). Full images otherwise come from the unobservable `FetchImage`, `FetchImages` or `FetchPositionStack`. |
| Tally | Records + previews with a byte budget as the base: 5 (gitlab, docs, cdk, microscopy, automation). Inline image up to 2 MiB as an option: 3 (cdk, microscopy, meeting) to 3 (gitlab, docs, automation). meeting asked for any size. |
| Rationale | Evidence broke the tie. A Binary of at most 2^21 bytes travels inline and creates no `BinaryTransfer`, so it has no 60 s lifetime. The option therefore keeps the meeting decision ("snap returns the binary directly") for binned, ROI and 8-bit snaps without the expiry risk. The response shape does not change (list 0..1, opt-in parameter, documented 2 MiB rule), which answers the docs objection. A file above 2 MiB in this observable result would expire 60 s after completion, so the board refuses the meeting option for any size. |
| Dissent | gitlab, docs, automation (one extra fetch call is simpler); meeting (any size, with `FetchImage` as the retry path). |

### DP12 Storage on the instrument and run identity

| | |
|---|---|
| Outcome | Each run is OME-Zarr (NGFF 0.4) written through `storage.py`: one store per position, the HCS layout for wells, and `run.json`, in `<data>/SiLA/<date>_<RunId>/`. OME-TIFF only on request. Server UUID 4 `RunId` plus a persisted `RunSequence`. Optional `ClientRequestId`: checked first in `validate`, before every readiness check; a retry returns the earlier run in any terminal state, or raises `DuplicateRequest` while that run is active. `GetRunByClientRequestId` finds the run after a lost connection; the index survives a restart. New `Retention` parameter {`keep`, `evictable`} with `RunSummary.RetainedUntil` and the error `RunEvicted`. No file path in any response. `DataUrl` is a list 0..1, empty unless `sila2.publishHttpUrl`. |
| Tally | Storage and identity: 6 of 6. Dedup order and lookup: 6 of 6. Retention parameter: 5 (docs, cdk, microscopy, automation, meeting) to 1 (gitlab). Same writer, no second spool format: docs, microscopy, gitlab. |
| Rationale | `storage.py` is the only image writer in ImSwitch (AGENTS.md). A spool in another format would add a second writer and would not save writes. `evictable` lets the janitor free the SD card after the client fetched each image once, or after `sila2.evictableHours`. The eviction is visible (`RetainedUntil`, `RunEvicted`), so a scheduler can tell an evicted run from an unknown `RunId`. |
| Dissent | gitlab: no retention option; use `DeleteRun`. |

### DP13 Large-binary fetch API

| | |
|---|---|
| Outcome | `ListImages` (≤ 1,000, `NextOffset`). `FetchImage` (one single-plane OME-TIFF). `FetchImages(RunId, Offset, Count ≤ 10, FromEnd)`: unobservable, client-paced, byte budget per page (inline images ≤ 3 MiB in total, transferred images ≤ `sila2.maxBinaryBytes`), returns `NextOffset`, `ImagesStored`, `RunState`. `FetchPositionStack(RunId, PositionIndex)`: one CZYX OME-TIFF. `PrepareStitchedImage` (observable) + `FetchStitchedImage(PreparedId)` (unobservable). `PrepareExport(RunId, PartSize)` (observable) + `FetchExportPart(PreparedId, Part)` (unobservable): whole-file ZIP parts, default and maximum 32 MiB (`sila2.maxExportPartBytes`). Prepared files expire after `sila2.preparedLifetime` (600 s) with `PreparedExpired`. A janitor deletes expired binaries every 10 s; `sila2.maxPendingBinaryBytes` gives `TransferBacklogFull` (retryable). |
| Tally | 6 of 6 (automation, microscopy, meeting withdrew the download-waiting stream). FetchPositionStack: 3 for (microscopy, cdk, meeting), none against. 32 MiB part default: 6 of 6. |
| Rationale | Waiting for each download needs the private `download_chunk` hook and can never see inline images. A client-paced page bounds memory with public API only and is resumable with `NextOffset`. Whole-file parts keep each `application/zip` valid; byte slices are not. 128 MiB in 60 s needs about 18 Mbit/s from a Pi through the cloud relay, which nobody measured. The CDK deletes expired binaries only when a client asks for them, so without the janitor every unfetched value leaks memory. |
| Dissent | None. |

### DP14 Meaning of "last run"

| | |
|---|---|
| Outcome | `ActiveRun` and `LastEndedRun` (highest `RunSequence` in any terminal state: Completed, Failed, Stopped, Interrupted), both observable lists 0..1. The board removed `LastRun`. `FetchLastRunImages` resolves `LastEndedRun` once, returns its `RunId` and `RunState`, and the client continues with `FetchImages(RunId, NextOffset)`. Error `NoEndedRun`. |
| Tally | Rename and terminal-state meaning: 6 of 6. Drop LastRun: 5 to 1 (microscopy). |
| Rationale | "Completed" collides with the run state `completed`, and after `StopRun` a scheduler wants the partial images. `LastRun` is `ActiveRun` when a run is active, else `LastEndedRun` (`op-no-redundant-properties`). Ordering by `RunSequence`, not by time, survives a clock jump. |
| Dissent | microscopy: keep `LastRun` so that one subscription shows a new run start. |

### DP15 Plate frame of `ImagePlatePositions` (evidence)

| | |
|---|---|
| Outcome | Offsets from the A1 center in the axis directions of the UniteLabs labware frame: X toward higher column numbers, Y toward the back of the plate (toward row A), so later rows have negative Y. A client sends its library well center minus the A1 center unchanged. One tested io function flips Y into the ImSwitch plate-map frame and applies the placement (stage = A1 + R(angle) · flip(offset)), also with plate-map rotation 180. `Labware` is a list 0..1; empty means the labware on the stage from the last hand-over. With `Labware`, a validator also checks the footprint. |
| Tally | Y toward row A: 6 of 6. Origin at the A1 center: 4 (cdk, microscopy, automation, meeting) to 2 (gitlab, docs: front-left corner). Labware optional: 6 of 6. |
| Rationale | The docs page `/concepts/operate/deck/#labware` defines the UniteLabs labware frame, and the meeting made the UniteLabs labware library the single source of truth. The flip belongs in one server function, not in every client. The A1-center origin needs no footprint origin on the microscope, so ImSwitch's labware list does not become a second geometry source. This closes open question D5 of the merged candidate. |
| Dissent | gitlab, docs: origin at the front-left corner of the labware. |

### DP16 Objective change

| | |
|---|---|
| Changed by D3 | The parameter is `Objective`: the slot name, or the slot number as text. |
| Outcome | `MoveToObjective(Slot, FocusCorrection)`: light off, Z to `SafeFocusPosition`, turret with `skipZ=True`, then with `FocusCorrection` Z to the stored focus from the safe side. Needs both foci from the same plate in this session and a difference ≤ `sila2.maxObjectiveFocusDifference`. Returns `FocusCorrected`. A validator raises `ObjectiveFocusNotTaught` and `FocusDifferenceTooLarge`. One tested function maps the 1-based slot to the ImSwitch index. Imaging commands raise `PixelSizeNotCalibrated` when the objective in the beam has no calibrated pixel size (always for `ImageWells`; for the others when `sila2.requirePixelSizeCalibration` is true, default on a real stage). |
| Tally | 6 of 6. |
| Rationale | AGENTS.md 4.7: a stale focus difference drives the high magnification into the slide, and a refused Z still switches the turret. A wrong pixel size or slot mapping silently corrupts stitching. |
| Dissent | None. |

### DP17 Hand-over recovery and standard error mapping

| | |
|---|---|
| Outcome | Standard LabwareTransferSiteController byte-identical; refusals are `InvalidCommandSequence` with the cause as message prefix. `HandoverController.ResetHandover(ExpectedState, PlatePresent, LabwareType, LabwareUniqueId)`: compare-and-set, lock-protected; the state then is `recovery required` until `Home`. `LastHandoverError` gives the cause as an enumeration. The state persists in `<config>/sila2_handover.json`. A `Handover` key in `busy.py` blocks motion and light from SiLA, HTTP and the UI. Prepare also stops live view and switches the LED matrix off. |
| Tally | Behavior: 6 of 6. Name HandoverController: 5, meeting neutral. Record the deviation: 6 of 6. |
| Rationale | Schedulers match the standard feature by its fully qualified identifier, so a changed `org.silastandard` v1 is no longer the standard. Recorded deviation: UniteLabs `proj-extend-standard-feature-in-place` asks to add device endpoints to the standard feature class. |
| Dissent | None. |

### DP18 Units, enumerations, absent values, response types (evidence)

| | |
|---|---|
| Outcome | Absent values are lists with `MaximalElementCount` 1. States, kinds, reasons and codes are `enum.Enum` with an `UNKNOWN` member on outputs; the XML shows the CDK wire values (`PREPARING_FOR_INPUT` → `preparing for input`). Exact names that are not states use `typing.Literal`: axis names X, Y, Z; unit labels; SiLA type names. Pixel and byte counts have no unit. Gain has no unit; `DetectorInfo.GainScale` says what it means. Optical power is `units.unit("mW")`. Output types carry no setup Set, no setup range and no setup `MaximalLength`, also not on response Binaries; size limits go on request parameters and into the description. |
| Tally | enum.Enum with CDK wire values: 4 (gitlab, docs, microscopy, automation) to 2 (cdk, meeting: `typing.Literal` with PascalCase). `units.unit("mW")`: 6 of 6. Output types without setup constraints: 6 of 6. |
| Rationale | `dt-enum-for-status` asks for an Enum, and other UniteLabs connectors (liconic-stx, brooks) send CDK wire values, so a scheduler handles one convention. The CDK source confirms the wire form. `Constrained.from_native` also validates responses, so a setup-derived constraint on an output type would make an old run fail to serialize after a setup change. |
| Dissent | cdk, meeting: PascalCase through `typing.Literal` until the CDK has a wire-name override. |

## Overall best-design tally

| Round | merged (with amendments) | gitlab | docs | cdk | microscopy | automation | meeting |
|---|---|---|---|---|---|---|---|
| 1 | 6 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2 | 6 | 0 | 0 | 0 | 0 | 0 | 0 |

Every persona chose the merged candidate as the base and differed only in the amendments. This document is that base plus the amendments that won.

## Other accepted items from the new issues

- `SettleTime` (0 to 5,000 ms) on every acquisition command (microscopy).
- `CameraController.SetBinning` with a startup Set, `DetectorInfo.SupportedBinnings`, `ImageRecord.Binning`; `ImageRecord.PixelSize` = objective pixel size × binning (microscopy).
- `ImageRecord.SamplesPerPixel` {1, 3} for RGB cameras (microscopy).
- `ChannelRecord.ExcitationWavelength` (list 0..1, nm) (microscopy).
- `ZStack.Order` {`channel then z`, `z then channel`} (microscopy).
- `RunSummary.Orientation` (FlipX, FlipY from the sign of the calibrated scale) (microscopy).
- `InstrumentController.State` gets `stopping` and `restarting` (cdk, automation).
- A validator checks the expected image count against `sila2.maxImagesPerRun` at initiation (automation).
- `default_lifetime` of the SiLA server config is at least the longest run; long commands also extend with `status.update` (meeting, automation).
- `MaturityLevel="Draft"` until the conformance tests pass; renames happen before v1.0 (gitlab).
- The committed XML is a snapshot of what the CDK emits, checked in CI (gitlab, docs).

Deferred items:

- Time-lapse inside one run: the scheduler loops, or a job runs it (meeting decision).
- Focus map and tracking autofocus: v1.1.
- Emission wavelength: needs a filter configuration.
- Lock holder identity: needs authentication.

## Constraints

"Startup" means that the server sets the value in `on_before_start` or in a factory before `Connector.register`, from the setup. "Static" means that the feature definition holds a fixed value. "Validator" means a live check at initiation that raises a `ValidationError` on the parameter.

### Parameters with startup constraints

| Parameter | Constraint | Unit | Kind | Source in ImSwitch | Refresh |
|---|---|---|---|---|---|
| `StageController.MoveTo.X`, `ImagingPosition.X`, `TeachPlatePlacement.Points.X` | MinimalInclusive, MaximalInclusive | µm | Startup, refreshed | Setup `minX`, `maxX` when `limitXenabled`, device frame (`PositionerManager.setTravelLimits`); else `sila2.fallbackTravel` | In place on `sigTravelLimitsChanged`, under the motion reservation; `ConstraintRevision` + 1 |
| Same for `.Y` | MinimalInclusive, MaximalInclusive | µm | Startup, refreshed | `minY`, `maxY`, `limitYenabled` | Same |
| `StageController.MoveFocusTo.Z`, `ImagingPosition.Z` | MinimalInclusive, MaximalInclusive | µm | Startup, refreshed | `minZ`, `maxZ`; the sample-side bound replaced by `sila2.focusCeilingZ` when that is tighter | Same; a new ceiling needs a setup reload |
| `StageController.MoveBy.X`, `.Y` | ±(max − min) | µm | Startup, refreshed | Travel limits | Same; the validator checks position + distance |
| `StageController.MoveFocusBy.Z` | ±`sila2.maxRelativeZ` (100) | µm | Startup | Setup | Setup reload; the validator checks Z + distance against limits, ceiling and reference focus |
| `FocusSettings.ZOffset`, `ZStack.TowardSample` | ±`sila2.maxZOffset` (200); 0 to 200 | µm | Startup | Setup | Setup reload |
| `AutofocusController.Autofocus.Range`, `FocusSettings.Range` | 0 (exclusive) to `sila2.maxAutofocusRange` (200) | µm | Startup | Setup | Setup reload; validator: Step ≤ Range, ≤ 400 planes, sweep inside limits and reference + margin |
| `Detector` (Camera, Autofocus, Imaging) | Set | none | Startup | `detectorsManager` names with `forAcquisition` | ImSwitch restart (the setup fixes the cameras); validator refuses a placeholder camera (`CameraNotReady`) |
| `IlluminationController.SetIllumination.Source`, `SwitchOff.Source`, `ChannelSettings.Illumination` | Set | none | Startup | Lasers without pump and valve channels, LEDs, LED-matrix channels of `ExperimentController.getHardwareParameters` | ImSwitch restart |
| `ObjectiveController.MoveToObjective.Objective` | Set: slot names, or "1" to "N" | none | Startup | `objective.objectiveNames` | ImSwitch restart |
| `OutputBitDepth` (`CaptureImage`, `Fetch*` images) | Set 8, 16 | none | Static | D4 | |
| `MaximalEdgeLength` (`CaptureImage`, `Fetch*` images) | 64 to the longest edge of the largest acquisition camera frame | none (pixels) | Startup | detector shape | ImSwitch restart |
| `Labware` (Plate, Teaching, `ImageWells`, `ImagePlatePositions`) | Set (list 0..1 in `ImagePlatePositions`) | none | Startup | `ExperimentController.getLabwareList` load names | ImSwitch restart |
| `ExposureTime` (Camera, `ChannelSettings`) | Union of all camera ranges | ms | Startup | `exposure` valueMin, valueMax per camera | ImSwitch restart; validator per selected camera |
| `Gain` | Union of all camera ranges | none | Startup | `gain` valueMin, valueMax | Same |
| `CameraController.SetBinning.Binning` | Set, union of all cameras | none | Startup | `SettingsController.getDetectorSupportedBinnings` | Same; validator per camera |
| `Intensity` (Illumination, `ChannelSettings`) | 0 (exclusive) to the highest `IntensityCap` | % | Startup | `sila2.maxIntensityPercent` per source | Setup reload; validator per source |
| `SetIllumination.MaximumOnTime` | 0 (exclusive) to `sila2.maxLightOnSeconds` (600) | s | Startup | Setup | Setup reload |
| `PlateController.MoveToWell.OffsetX`, `.OffsetY` | ±half of the largest well pitch or size | µm | Startup | Labware definitions | ImSwitch restart; validator per labware |
| `PlatePosition.X`, `.Y` | ±largest footprint length, width | µm | Startup | Labware definitions | Same; footprint validator when the client gives `Labware` |
| `ImagePositions.Positions`, `ImagePlatePositions.Positions` (count) | 1 to `sila2.maxPositions` (10,000) | none | Startup | Setup | Setup reload |
| `ImageIndex`, `Offset` (RunData) | 0 to `sila2.maxImagesPerRun` − 1 (19,999) | none | Startup | Setup | Setup reload |
| `FetchPositionStack.PositionIndex` | 0 to `sila2.maxPositions` − 1 | none | Startup | Setup | Setup reload |
| `ListRuns.Offset` | 0 to `sila2.runRetention` (500) | none | Startup | Setup | Setup reload |
| `PrepareExport.PartSize` | 1 MiB to `sila2.maxExportPartBytes` (32 MiB) | none (bytes) | Startup | Setup | Setup reload |

"Setup reload" means an ImSwitch restart with the changed setup. The `sila2.*` values are server policy and change only through the setup file.

### Static constraints

| Parameter | Constraint | Unit |
|---|---|---|
| `Home.Axes` | List of 1 to 3 of Set {X, Y, Z} | none |
| `Autofocus.Step`, `FocusSettings.Step` | 0.1 to 50 | µm |
| `FindSample.TowardSample`, `.AwayFromSample`, `.Step` | 0 to 1,000; 0 to 1,500; 2 to 50 (clip ranges of `find_sample.py`) | µm |
| `ZStack.AwayFromSample`, `.Step` | 0 to 1,000; 0.1 to 100 | µm |
| `Channels` | 1 to 8 elements | none |
| `ImageWells.FieldsX`, `.FieldsY`, `.Overlap`, `.Wells` | 1 to 20; 1 to 20; 0 to 50 %; 1 to 1,536 elements | none, % |
| `SettleTime` | 0 to 5,000 | ms |
| `MaximumDuration` (Imaging, Job) | 0 (exclusive) to 172,800 | s |
| `PreviewEdge` | List 0..1 of Set {256, 512, 1024} | none (pixels) |
| `SnapPreview.MaximalEdgeLength`, `FetchPreview.MaximalEdgeLength` | Set {256, 512, 1024}; 64 to 4,096 | none (pixels) |
| `ListImages.Count`, `ListRuns.Count`, `FetchImages.Count` | 1 to 1,000; 1 to 100; 1 to 10 | none |
| `PrepareStitchedImage.ChannelIndex`, `.Level` | 0 to 7; 0 to 6 | none |
| `RunId`, `PreparedId` | UUID 4 pattern | none |
| `ClientRequestId` | `[A-Za-z0-9._:\-]{0,64}` (`{1,64}` for the lookup) | none |
| `Label`, `RunLabel` | At most 64 characters | none |
| Well names | `[A-Z]{1,2}([1-9]|[1-4][0-9])` and a validator per labware | none |
| Job name | `[A-Za-z0-9_.\-]{1,128}` and a validator (jobs change at run time, so no Set) | none |
| Binaries | `image/tiff`, `image/jpeg` (≤ 256 KiB in intermediates, ≤ 2 MiB on request), `application/zip` | none |
| Every Real parameter | A validator refuses NaN and infinity | |

### Checks in validators only (values that change at run time)

- `MoveBy`, `MoveFocusBy`: position read under the motion reservation + distance, against the live limits, the ceiling and reference focus + margin.
- Every Z target toward the sample: reference focus + `sila2.focusMargin`; `FocusGuardNotSet` without a ceiling on a real stage; `CollisionProtectionNotArmed` with `sila2.requireCollisionProtection`.
- Exposure, gain and binning against the selected camera; intensity against the cap of the selected source.
- Well names and plate points against the labware; converted plate targets against the travel limits.
- `ImagesExpected` (positions × fields × channels × planes) ≤ `sila2.maxImagesPerRun`; positions of `ImageWells` ≤ `sila2.maxPositions`.
- `FetchExportPart.Part` < `PartCount`; job parameters against `JobInfo`; `AnswerJobQuestion.Answer` against the choices.
- The motion reservation is the last validator of every command that moves.

> Estimate: the policy limits (10,000 positions, 20,000 images, 8 channels, 20 fields, 600 s light, 32 MiB parts) have no ImSwitch source. Basis: the proposals; openUC2 changes them when an assay needs more.

## Units

| Quantity | CDK unit |
|---|---|
| Positions, distances, limits, pixel size, well pitch, Z ranges, offsets | `MICROMETER` |
| Exposure time, settle time | `MILLISECOND` |
| Light on-time, deadlines, lock remaining time | `SECOND` |
| Wavelength | `NANOMETER` |
| Intensity, overlap, intensity cap | `PERCENT` |
| Plate angle | `DEGREE` |
| Optical power at 100 % | `units.unit("mW")` |

These values have no unit: gain, magnification, numerical aperture, spacing scale, focus metric, native intensity, display window, binning, pixel counts and byte counts. The descriptions say what they mean. No identifier contains a unit. Define the constants once in `io/units.py`.

## Data types

| Type | Features | Content |
|---|---|---|
| `StagePosition` | Stage, Objective, Plate, Teaching, Imaging, RunData, Handover | X, Y, Z, device frame, read back |
| `TravelLimit` | Stage | Axis, minimum, maximum |
| `ImagingPosition` | Imaging | Label, X, Y, optional Z, startup constraints |
| `PlatePosition` | Imaging | Label, X, Y from the A1 center, UniteLabs axis directions |
| `ChannelSettings` | Imaging, Autofocus | Illumination (Set), intensity, exposure, gain, startup constraints |
| `ChannelRecord` | Imaging, RunData | Channel values of a stored image incl. native intensity and excitation wavelength, no setup Sets |
| `FocusSettings`, `ZStack` | Imaging | Z reference, offset, autofocus mode, range, step, autofocus channel, failure policy; Z stack with order |
| `ImageRecord` | Imaging, RunData | Run, indices, label, well, field, channel, position, focus outcome, size, bit depth, samples, binning, pixel size, display window, objective, time |
| `ImagePreview` | Imaging | Record, optional JPEG, preview status |
| `ImageData` | RunData | Record and single-plane OME-TIFF |
| `RunSummary`, `LabwareReference` | Imaging, RunData, Job | Run identity and sequence, kind, origin, state, times, counts, labware, objective, pixel size, access, retention, orientation, URL, errors |
| `Objective`, `DetectorInfo`, `IlluminationSource` | Objective, Camera, Illumination | Device descriptions |
| `PlatePlacement`, `LabwareInfo` | Plate, Teaching | Placement with per-objective focus; labware geometry |
| `AutofocusResult` | Autofocus | Focus position, metric, planes |
| `JobParameter`, `JobInfo`, `JobProgress` | Job | Typed parameters, job list, state with the open question |

SiLA scopes data types to a feature, so the generator copies each shared type into every feature that uses it. The constraint helper keeps a registry of every copy of a constrained type, and a test asserts equal bounds after a refresh.

## Observability

| Kind | Elements |
|---|---|
| Observable, SINGLE, motion reservation | `MoveTo`, `MoveBy`, `MoveFocusTo`, `MoveFocusBy`, `RetractFocus`, `Home`, `MoveToObjective`, `Autofocus`, `FindSample`, `MoveToWell`, `SnapPreview` (camera reservation, no motion) |
| Observable, SINGLE, motion reservation, makes a run | `AcquireImage`, `AcquireImageAt`, `ImagePositions`, `ImagePlatePositions`, `ImageWells`, `RunJob` |
| Observable, SINGLE, no motion | `PrepareExport`, `PrepareStitchedImage`, `DeleteRun` |
| Unobservable command | Setters, `SetIllumination`, `SwitchOff`, `SwitchOffAll`, teaching, `GetWellPositions`, `ListRuns`, `GetRun`, `GetRunByClientRequestId`, `ListImages`, all `Fetch*` commands, job control, `ValidateJob`, `Stop`, `StopRun`, `AbortJob`, `StopAll`, `ResetHandover` |
| Observable property | `Position`, `StageOffset`, `TravelLimits`, `ReferenceFocus`, `HomingState`, `Objectives`, `CurrentObjective`, `TurretPosition`, `DetectorSettings`, `CameraHealth`, `IlluminationState`, `PlatePlacements`, `ActiveRun`, `LastEndedRun`, `StorageStatus`, `Jobs`, `JobState`, `State`, `BusyReasons`, `ReadinessIssues`, `ConstraintRevision`, `LockRemainingTime`, `LastError`, hand-over properties |
| Unobservable property | `ZTowardSample`, `FocusCeiling`, `FocusMargin`, `SafeFocusPosition`, `MaximumRelativeZ`, `Detectors`, `IlluminationSources`, `Labware`, `SessionId`, `DeviceInformationProvider` properties |

`Position` sends a value when an axis moves by 0.1 µm or more, at most 10 per second, from one shared publisher. Progress values are real counts (`op-no-fake-progress`).

## Lock

| Protected by the workcell lock | Not protected |
|---|---|
| Every command that moves, lights, acquires, teaches or writes the setup: Stage moves and `Home`, `MoveToObjective`, Camera setters and `SnapPreview`, `SetIllumination`, Autofocus, `MoveToWell`, Teaching, all Imaging acquisitions, `RunJob`, `AnswerJobQuestion`, `PauseJob`, `ResumeJob`, `DeleteRun`, `ResetHandover`, the 4 standard hand-over commands | `StopAll`, `Stop`, `StopRun`, `AbortJob`, `SwitchOff`, `SwitchOffAll`, CancelController, SimulationController, all properties, every RunData read and fetch, `PrepareExport`, `PrepareStitchedImage`, `ValidateJob`, `GetWellPositions` |

## Data design

### a) Many coordinates in one command

| Command | Input | Frame |
|---|---|---|
| `ImagingController.ImagePositions` | Up to `sila2.maxPositions` `ImagingPosition` (X, Y, optional Z) | Device frame |
| `ImagingController.ImagePlatePositions` | Optional `Labware`, up to `sila2.maxPositions` `PlatePosition` | Offsets from A1, UniteLabs axis directions, converted with the taught placement |
| `ImagingController.ImageWells` | `Labware`, wells, `FieldsX`, `FieldsY`, `Overlap` | ImSwitch labware definition and placement |

All 3 take `Detector`, `Channels` (1 to 8), `Focus`, `ZStack`, `SettleTime`, `PreviewEdge`, `Retention`, `MaximumDuration`, `ClientRequestId` and `RunLabel`. The server validates every position and the image count before the first move, then runs an ImSwitch experiment. The command returns the `RunSummary`; `ActiveRun` gives the `RunId` from the start.

### b) One coordinate

- `AcquireImageAt(Position, ...)`: move, set the focus, take one image per channel and plane. No other client can move the stage between the move and the exposure.
- `AcquireImage(...)`: the same at the current position; XY does not move.
- `CameraController.SnapPreview`: display only, not stored, no `RunId`.

`AcquireImage` and `AcquireImageAt` write the images to a run and return `Run` and `Images` (records and previews within a 3 MiB response budget).

- `CaptureImage(Position?, Detector, Channel, OutputBitDepth, MaximalEdgeLength)`: unobservable. It moves when a position is given, takes one image and returns it as OME-TIFF. It writes no file and makes no run (D4).

### c) Content types, intermediate responses, storage, run IDs

| Data | Content type | Size | Where |
|---|---|---|---|
| Image, one plane, OME-XML, at `OutputBitDepth` and `MaximalEdgeLength` | `image/tiff` | Up to `sila2.maxBinaryBytes`; Binary Transfer above 2 MiB | `CaptureImage`, `FetchImage`, `FetchImages`, `FetchLastRunImages` |
| All channels and planes of one position, CZYX | `image/tiff` | Up to `sila2.maxBinaryBytes` | `FetchPositionStack` |
| Stitched canvas, one channel, one pyramid level | `image/tiff` | Up to `sila2.maxBinaryBytes` | `FetchStitchedImage` |
| Preview in intermediates and acquisition responses | `image/jpeg`, 8 bit | ≤ 256 KiB, inline | `AcquiredImage`, `Images` |
| Preview on request | `image/jpeg`, 8 bit | ≤ 2 MiB, inline | `SnapPreview`, `FetchPreview` |
| Whole run (OME-Zarr store and `run.json`) | `application/zip`, whole files | ≤ `PartSize` per part | `FetchExportPart` |

Each Binary has one fixed content type, so no command has a format selector. OME-Zarr is a folder; it travels only inside the ZIP.

Intermediate responses: one `AcquiredImage` per stored image, after `storage.py` flushed the image, so `FetchImage` can read it at once. Previews are rate-limited; records are always sent. The stream is a notification. A client that missed messages reads `ListImages` from its last index.

Storage: `<data>/SiLA/<date>_<RunId>/` holds one OME-Zarr store per position (HCS plate layout for `ImageWells`) and `run.json`. `run.json` has the request, client identity, `ClientRequestId`, `RunSequence`, frame, stage offset at start, objective, labware IDs, retention, acknowledged job steps and errors. Every write goes through `storage.py`. Runs of jobs and of the ImSwitch UI get a `RunId` in the same index; `PerImageAccess` is false when their images are not indexed.

Run identity: server UUID 4 `RunId`, persisted `RunSequence` for ordering, optional `ClientRequestId` for retries. No response has a file path.

### d) Fetching the last run and a given run

| Need | Calls |
|---|---|
| The 10 newest images of the last scan | `FetchLastRunImages(Offset 0, Count 10, FromEnd true)` → `RunId`, images, `NextOffset`; continue with `FetchImages(RunId, NextOffset, 10, true)` |
| All images of a run | `ListImages` for the records, then `FetchImages(RunId, Offset, 10, false)` until `NextOffset` = `ImagesStored` and `RunState` is terminal |
| One image | `FetchImage(RunId, ImageIndex)` |
| One position as a stack | `FetchPositionStack(RunId, PositionIndex)` |
| The whole run | `PrepareExport(RunId, PartSize)` → `PreparedId`, `PartCount`; then `FetchExportPart(PreparedId, Part)` for each part |
| A stitched well | `PrepareStitchedImage(...)` → `PreparedId`; then `FetchStitchedImage(PreparedId)` |
| A run after a lost connection | `GetRunByClientRequestId(ClientRequestId)` |

How CDK 0.18 (unitelabs-sila 0.14.2) handles large binaries:

1. A Binary of at most 2^21 bytes (2 MiB) travels inline in the message.
2. A larger Binary goes to the server `BinaryTransferHandler`; the message carries a transfer UUID. The client downloads chunks of 2 MiB through `BinaryDownload` and the UniteLabs cloud forwards these calls.
3. The handler keeps the value in memory for 60 s from creation. A download does not extend it. It deletes the value only on `DeleteBinary` or when a client asks for it after expiry.
4. For an observable command, the CDK encodes the result when the body returns, so the 60 s start then. For an unobservable command, the CDK encodes the result inside the call the client waits on.

The design follows from these facts:

- Large binaries come only from unobservable commands.
- One page holds at most 3 MiB of inline images, so every message stays below the 4 MiB default gRPC receive limit.
- A janitor deletes expired values every 10 s. Wrappers count pending bytes; above `sila2.maxPendingBinaryBytes` (256 MiB) the fetch commands raise `TransferBacklogFull`. A value counts twice during the encode, because the native bytes and the transfer copy exist at the same time.
- Intermediates never carry a binary above 2 MiB, because the CDK encodes intermediates once per subscriber.

> To verify: a 32 MiB part downloads within 60 s from a Raspberry Pi 5 through the UniteLabs cloud. Source to check: a live test with GroundControl on a FRAME.

## Safety

- Hand-over: `PrepareForInput` and `PrepareForOutput` refuse while an acquisition or a job runs or waits in the paused state. They release the focus lock and stop live view, scans, pumps and valves. They switch all light off, incl. the LED matrix. Then they retract Z and move XY and Z to the loading position. The `Handover` key in `busy.py` blocks motion and light from SiLA, HTTP and the UI until `LabwareDelivered` or `LabwareRemoved`.
- Z: DP4 and DP16. `Home` with X or Y moves Z away from the sample first.
- Light: every acquisition and autofocus switches its light off at the end, on failure and on cancel. `SetIllumination` has an automatic switch-off. `SwitchOffAll` reports each source.
- Stop: `StopAll` is never refused and stops UI and HTTP activities too. `State` is `stopping` until the hardware stands still.
- Homing: with `sila2.requireHoming` (default true on a real stage), absolute moves raise `NotHomed`.
- Placeholder cameras: every acquisition and `SnapPreview` raise `CameraNotReady`, so no fake frame gets a real `RunId`.
- After a run the server restores the trigger mode, live view, exposure and gain that the camera had before.

## Mapping to ImSwitch

| SiLA element | ImSwitch call |
|---|---|
| `StageController.Position`, `StageOffset` | `PositionerController.getDevicePositionAxis` (device frame), `getStageOffsetAxis`; `sigUpdatedPosition` |
| `TravelLimits` | `PositionerManager` travel limits (setup `min<ax>`, `max<ax>`, `limit<ax>enabled`); new `sigTravelLimitsChanged` |
| `ZTowardSample`, `FocusCeiling`, `FocusMargin`, `SafeFocusPosition`, `MaximumRelativeZ` | `sila2.*` setup keys; `safePositionZHoming` |
| `ReferenceFocus` | `experiment.platePlacements` focus per slot, else `ObjectiveController` stored focus (`z0`, `z1`) |
| `HomingState`, `Home` | `PositionerController.homeAxis`, `startFrameHoming`, `getFrameHomingState`, `getHomingStatus` |
| `MoveTo`, `MoveBy`, `MoveFocusTo`, `MoveFocusBy`, `RetractFocus` | `PositionerController.movePositioner(isAbsolute, isBlocking=True)`, offset added back for absolute device-frame targets |
| `Stop` | `PositionerController.stopAllAxes` |
| `Objectives`, `CurrentObjective`, `TurretPosition` | `ObjectiveController.getstatus`, `getCurrentObjective`; A axis of `getDevicePositionAxis` |
| `MoveToObjective` | Light off, `movePositioner` Z to safe, `ObjectiveController.moveToObjective(slot, skipZ=True)`, connector Z move |
| `Detectors`, `DetectorSettings`, `CameraHealth` | `SettingsController.getDetectorParameterTree`, `getDetectorParameters`, `getDetectorSupportedBinnings`; `LiveViewController.getCameraHealth` |
| `SetExposureTime`, `SetGain`, `SetBinning` | `SettingsController.setDetectorExposureTime`, `setDetectorGain`, `setDetectorBinning` |
| `SnapPreview` | `RecordingController.snapNumpyToFastAPI` path (frame), `stopLiveViewForLongExposure` for long exposures, JPEG in io |
| `IlluminationSources`, `IlluminationState` | `LaserController.getLaserNames`, `getLaserValueRanges`, `LEDController`, `LEDMatrixController`, `ExperimentController.getHardwareParameters` |
| `SetIllumination`, `SwitchOff`, `SwitchOffAll` | `setLaserValue`, `setLaserActive`, `setLEDValue`, `setLEDActive`, `LEDMatrixController.setAllLEDOff`, `setRing`, `setHalves` |
| `Autofocus`, `FindSample` | `AutofocusController.autoFocus`, `findSample`, `getAutofocusStatus`, `stopAutofocus` |
| `Labware`, `PlatePlacements`, `GetWellPositions` | `ExperimentController.getLabwareList`, `getLabwareDefinition`, `getPlatePlacement`, `getPlateWells` |
| `MoveToWell` | `getPlateWells` + `movePositioner` |
| `TeachLoadingPosition`, `HandoverController.LoadingPosition` | `PositionerController.setSampleLoadingPosition(useCurrent=True)` (setup `sampleLoadingPosition{X,Y,Z}`, device frame); manager `sampleLoadingPositions` |
| `TeachPlatePlacement`, `ResetPlatePlacement` | `ExperimentController.setPlatePlacement`, `resetPlatePlacement` |
| `TeachPlateFocus`, `TeachObjectiveFocus` | Setup write of the plate focus; `ObjectiveController.saveCurrentZPosition` |
| `AcquireImage`, `AcquireImageAt` | Detector frame + `storage.NgffImage`; `movePositioner` for the move |
| `ImagePositions`, `ImagePlatePositions`, `ImageWells` | `ExperimentController.startWellplateExperiment` with the new frame listener registry; `placement.to_stage` |
| `StopRun` | `ExperimentController.stopExperiment` |
| `ActiveRun`, `LastEndedRun`, `ListRuns`, `GetRun`, `GetRunByClientRequestId` | New run index below `<data>/SiLA/`; `ExperimentController.getExperimentRuns`, `AufgabenController.listAufgabenRuns` for other origins |
| `ListImages`, `FetchImage`, `FetchImages`, `FetchLastRunImages`, `FetchPositionStack`, `FetchPreview` | Run index + `storage.py` readers (OME-Zarr → OME-TIFF in io) |
| `PrepareStitchedImage`, `FetchStitchedImage` | Stitched OME-Zarr canvas of the run, pyramid level read |
| `PrepareExport`, `FetchExportPart`, `DeleteRun` | Run folder; ZIP of whole files in io |
| `StorageStatus` | `StorageController.get_storage_status`, binary-store counter |
| `Jobs`, `ValidateJob`, `RunJob`, `AnswerJobQuestion`, `PauseJob`, `ResumeJob`, `AbortJob`, `JobState` | `AufgabenController.listAufgabenJobs`, `getAufgabenJob`, `validateAufgabenJob`, `startAufgabenJob`, `answerAufgabenQuestion`, `pauseAufgabenJob`, `resumeAufgabenJob`, `abortAufgabenJob(force)`, `getAufgabenStatus` |
| `InstrumentController.State`, `BusyReasons`, `ReadinessIssues` | `busy.busy_reasons`, `busy.camera_reasons`, `UC2ConfigController.getCollisionState`, SiLA server state |
| `StopAll` | `ExperimentController.forceStopExperiment`, `abortAufgabenJob`, `RecordingController.stopRecording`, `stopAutofocus`, `stopLiveMonitoring`, `FocusLockController.unlockFocus`, `cancelFrameHoming`, `stopStageMap`, `stopPrescan`, `stopFastStageScanAcquisition`, `stopAllAxes`, pumps and valves off, `SwitchOffAll` |
| `DeviceInformationProvider` | `version`, `UC2ConfigController.getCurrentSetupFilename`, `getMicroscopeStandName`, `getFirmwareInfo` |
| `SimulationController` | Setup kind (all virtual devices or not); no switch |
| `HandoverController`, `LabwareTransferSiteController` | Connector state machine, `<config>/sila2_handover.json`, `busy.py` `Handover` key, `StopAll` steps, Z retract, then `PositionerController.moveToSampleLoadingPosition(is_blocking=True)` |
| `LockController` | CDK feature with the `LockIdentifier` subclass; `busy.py` `WorkcellLock` key for HTTP 423 |
| `CancelController` | `Context.find_command_execution` + per-execution stop callback |

The features call ImSwitch controllers with `asyncio.to_thread`. Frame conversion, plate flip, experiment building, light off, run index, JPEG and TIFF encoding live in `io/` below `controllers/sila2/`, with no SiLA imports.

## CDK changes requested from UniteLabs

| Change | Why | Workaround on 0.18 |
|---|---|---|
| Public `Feature.set_constraints(handler, parameter, constraints)` with replace semantics, also for structure elements and nested types | `add_constraint` appends and refuses structures | Own helper that writes `Constrained.constraints` (internal) |
| `LockIdentifier` that accepts absent metadata while no client holds the lock; monotonic lock clock | Stock intercept contradicts LockController v2 | Subclass overriding `intercept` and `from_buffer` |
| Binary transfer: configurable `valid_for`, renewal on `DownloadChunk`, timed eviction, public hooks for pending bytes | 60 s window; leak of unfetched values | Janitor and wrappers on the private `_binaries` store |
| Bounded intermediate-response stream with replace-oldest | Unbounded per-subscriber buffers | Connector rate limit |
| Enum wire-name override | Fleet wire form is lower case; some clients want exact names | Use the wire form |
| CancelController base whose cancel waits for the body cleanup and can end with a defined error | `cancel()` reports finished before the hardware stops | Hold the reservation and `stopping` state in the body |
| SINGLE lock handed from `initiate` to `execute` without a gap | Race window between the 2 scopes | Motion reservation in a validator |

## ImSwitch changes needed

- `sigTravelLimitsChanged` from `PositionerManager.setTravelLimits` and the FRAME `travel` step.
- The focus ceiling in `PositionerManager`, next to the travel limits, with a reason code in the HTTP 409 detail.
- `busy.py` keys `Handover` and `WorkcellLock`; HTTP 423 for motion and light while a client holds the lock.
- A frame listener registry in `ExperimentController` that gives every frame (all channels and planes) with pixels, and a flush before notify.
- The run index below `<data>/SiLA/` with `RunSequence` and the `ClientRequestId` index.
- The `sila2.*` setup keys (IMPLEMENTATION.md step 2).
- Camera state restore after a SiLA run.

## Recorded deviations

| Deviation | Rule or decision | Reason |
|---|---|---|
| Constraints replaced in place after a travel calibration | UniteLabs error-handling guide: a constraint's range stays fixed once the server has started | A restart drops running scans and subscriptions; the validator stays the safety guarantee |
| Byte-identical standard LabwareTransferSiteController + separate HandoverController | `proj-extend-standard-feature-in-place` | Schedulers match the standard by its fully qualified identifier |
| Originator `com.openuc2` | 2019 sila_base XSD refuses digits | The SiLA 1.1 XSD of unitelabs-sila allows them |
| Turret position in its own property, not in the stage position | Meeting: X, Y, Z and A for the digital twin | The unit of A is not verified; stored image metadata must not carry it |
| Snapshot binary from the unobservable `CaptureImage`, not from `AcquireImage` | Meeting: snap returns the binary directly | A binary above 2 MiB in an observable result expires 60 s after completion (D4) |
| `RunId` instead of a client file path for "to file" | Meeting: a save variant with a path | The ImSwitch HTTP server has no authentication; paths are instrument details |

## Open questions

> Open question: is `experiment.platePlacements` stored in the user frame, and should ImSwitch store it in the device frame? Source to check: `imswitch/imcontrol/model/labware/placement.py` (it says only "stage µm"). Suggested answer: verify with a non-zero offset, then store in the device frame, so an offset change cannot move a taught plate. Owner: openUC2.

> Open question: what is the unit of the A axis on the FRAME (`stepsizeA`, `objectivePositions` 29,000 and 0)? Suggested answer: measure; until then `TurretPosition` carries the ImSwitch value with the µm label and the description says "to verify". Owner: openUC2 hardware.

> Open question: defaults of `sila2.focusMargin`, `sila2.maxRelativeZ` and `sila2.focusCeilingZ` per stand. Suggested answer: 100 µm, 100 µm, and the measured focus of the highest objective plus 300 µm, then measure on a FRAME. Owner: openUC2.

> To verify (release gate): the gRPC decoder of the server uses replaced constraints, also inside structure elements. Source to check: an in-process CDK test server. It calls `MoveFocusTo` and `ImagePositions` with a value between the old and new bound, before and after the replacement. If it fails, use the guarded restart.

> To verify (release gate): a `ValidationError` from a startup constraint reaches the client through the UniteLabs cloud endpoint and names the parameter. The cloud UI shows the bounds (meeting action item).

> To verify: the sila2 Python client, the SiLA Browser and scheduler adapters accept 3 things. These are a defined execution error on `Command_Initiate`, the originator `com.openuc2`, and a feature definition that changes with `ConstraintRevision`.

> To verify: the p95 time of `FetchImage` and of a 10-image `FetchImages` page on a Raspberry Pi 5. Compare it with the gRPC deadline of the UniteLabs client and the cloud relay. Above about 1 s for one image, add a prepare step.

> Open question: focus map and tracking autofocus for v1.1 (tilt above 50 µm over a plate on a FRAME). Suggested answer: add `ZReference` `focus map` measured at run start inside the motion reservation, clamped by the ceiling validator. Owner: openUC2 with the board.

> Open question: lock holder identity. Suggested answer: needs the SiLA authentication features; until then only `LockRemainingTime`. Owner: UniteLabs.

> Open question: which CDK changes go into CDK 0.19 (table above). Owner: UniteLabs.

> Open question: defaults of `Retention` `evictable` (24 h) and `sila2.preparedLifetime` (600 s). Suggested answer: accept, then measure SD-card use on a FRAME. Owner: openUC2.

## Answers of openUC2 (D6 to D8 and the board's open questions)

Drafted 2026-12-03 from the code and the bundled FRAME setups; confirmed or changed by openUC2 on 2026-12-05. None of them changes the feature definitions.

| ID | Answer | Status |
|---|---|---|
| D6, the turret axis | A is the objective turret. It is reported by `ObjectiveController.TurretPosition` and stays out of `StagePosition`, as proposed. It counts in the same convention as Z (`stepsizeA` = `stepsizeZ` = 0.3125 on the bundled FRAME setups); whether that is a real distance is still to be measured. | Confirmed |
| D7, the Z direction | Measured by the FRAME calibration, not assumed. The bundled documents disagreed (`findSample` and AGENTS.md: +Z towards the slide; `FRAME_AUTOCALIBRATION_PLAN.md`: negative Z towards the sample), and FRAME stands home Z in either direction. The calibration step "Z direction towards the sample" moves Z off its end switch, the only way it can go. Without an overview camera (setting `askZDirection`: auto) or always, the operator answers whether the objective moved towards the sample or away from it; away stops the run, because Z then homes towards the sample. The first objective's focus sweep measures the direction in any case. The result is stored as stage property `zTowardSample` (`positive` / `negative`); `sila2.zTowardSample` only overrides it. A real stage whose direction was never measured reports the readiness issue `focus guard not set`. | Implemented (simulation), to verify on a FRAME |
| D8, the originator | `com.openuc2`. | Confirmed |
| Frame of `experiment.platePlacements` | The user frame: the plate map stores stage positions as ImSwitch shows them (device − offset). The server converts them with the live offset, so SiLA sees device coordinates. An operator re-zero therefore shifts a taught plate in device coordinates; storing placements in the device frame is a later ImSwitch change. | Accepted |
| Focus ceiling and margins | Part of the FRAME calibration: the ceiling is the focus nearest the sample of all calibrated objectives plus `focusCeilingMarginUm` (300 µm), device frame, stored as stage property `focusCeilingZ` and set on the stage at once, so the UI, HTTP, jobs and SiLA all stop there (`sila2.focusCeilingZ` overrides it). `focusMargin` (100 µm) and `maxRelativeZ` (100 µm) keep their defaults. Labware whose sample lies further towards the objective than the calibration target (a plate with a raised well bottom) may need a larger margin. | Implemented (simulation), to verify on a FRAME |
| Travel limits after a calibration | The FRAME calibration's travel step sets the limits on the stage; the stage reports the change (`sigTravelLimitsChanged`), the validators use the new values at once and the served bounds and `ConstraintRevision` follow once no SiLA command moves. The focus guard takes the same path. | Implemented, tested |
| Runs started from the UI or HTTP | Not indexed. The lock separates the two: while a workcell holds the microscope the UI cannot start acquisitions, and a microscope used over SiLA is not driven from the UI at the same time. `ListRuns` lists the runs of SiLA clients, including their jobs. | Decided |
| The "No Name" rule of D3 | An empty, duplicate or "No Name" slot name gives the keys "1" to "N"; `FRAME-openuc2-square-plate-38245.json` therefore uses "1" and "2". | Implemented |

## Implementation notes (openUC2, 2026-12-03)

How the code meets this document, and where it deviates. Everything runs on the virtual microscope; nothing was run on a FRAME.

- **The contract is served, not re-described.** The server parses each `.sila.xml` with the server handlers of unitelabs-sila (`Feature.from_definition`) and binds ImSwitch handlers to the parsed commands and properties (`server/loader.py`, `server/binding.py`). Startup values are filled in from the setup before parsing, using the `startup value` comments. A binder refuses to start when an element has no handler. `test_sila2_contract.py` compares the served definitions with these files; the only serializer differences of unitelabs-sila (errors written before data types, descriptions re-wrapped at hyphens) are not structural.
- **DP3 release gate passed.** After an in-place replacement of the travel bounds, `GetFeatureDefinition` and the gRPC decoder both use the new bound, also inside structures (`test_travel_refresh_replaces_bounds_on_every_copy`). The guarded restart is not needed on unitelabs-sila 0.14.2.
- **DP7.** The unitelabs client checks the declared affects itself and refuses to call a protected command without the `LockIdentifier` metadata, so unitelabs clients always send it (empty while unlocked); the server-side acceptance of a missing identifier matters for other clients and is tested with a client that sends none.
- **Acquisition (deviation from step 11.3).** All imaging commands use one software loop (`io/acquisition.py`) instead of `startWellplateExperiment` with a frame listener: every image gets its record and preview after `storage.NgffImage` wrote it, StopRun ends after the current image, and ExperimentController is unchanged. It is slower than the experiment's hardware-timed scans. `ImageWells` writes the NGFF HCS plate layout: one `plate.ome.zarr` per run with `<row>/<column>/<field>` image groups, fields numbered per well in the order taken (a well imaged twice gets further fields); `Well` and `Field` stay in the records. `PrepareStitchedImage` places the fields by stage position and pixel size, without registration or flips.
- **Settings panel.** System page → Lab automation: switches the server on or off and edits the `sila2` block (name, address, UUID, discovery, TLS, cloud endpoint, hand-over position), with a live restart. `SiLa2Controller` loads on every setup for it; the server runs only when the setup lists `SiLa2` and enables the block.
- **Not done.** Runs of jobs get a SiLA run (`PerImageAccess` false); runs from the UI or HTTP are not indexed (decided above). `RunSummary.Orientation` and `DataUrl` stay empty. The hardware steps of step 15 are open.
