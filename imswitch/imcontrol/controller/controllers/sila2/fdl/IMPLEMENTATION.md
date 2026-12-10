# Implementing the final ImSwitch SiLA 2 interface

This procedure tells openUC2 developers how to build the interface on UniteLabs CDK 0.18 (unitelabs-sila 0.14.2). The interface is `DECISIONS.md` and the 17 `.sila.xml` files in this folder. Do the steps in order. Each step ends with a check. Do steps 1 to 14 on the virtual microscope only.

Code blocks are sketches against CDK 0.18. Names marked "internal" are not public CDK API. Keep them in one module, so that a CDK upgrade touches one place.

## Rules for all steps

- Use the virtual microscope: `python -m imswitch --no-ssl --http-port 8001 --config-file ~/ImSwitchConfig/imcontrol_setups/example_virtual_microscope.json`, with `--config-folder` and `--data-folder` set to a scratch folder.
- Do not connect a real stage, laser or camera before step 15.
- Mark every test that needs hardware with `@pytest.mark.hardware`.
- The feature definitions in this folder are the contract. When the code and the XML disagree, change the code, or change `_gen/features.py`, run `_gen/build.py`, and get board approval.

## Step 1. Put the contract into the repository

1. Copy the 17 `.sila.xml` files to `imswitch/imcontrol/controller/controllers/sila2/fdl/`.
2. Copy `_gen/` to `imswitch/imcontrol/controller/controllers/sila2/fdl/_gen/`.
3. Run `python3 _gen/build.py` there. All files must report `OK` and the 4 standard files `byte-identical`.

Check: the build exits with 0.

## Step 2. Add the setup keys

Add a `sila2` block to the setup schema (`model/SetupInfo.py`). Add a loader `io/config.py`. It validates the values at start and refuses an invalid setup with a message that names the key.

| Key | Default | Unit | Use |
|---|---|---|---|
| `zTowardSample` | `positive` | | Z direction toward the sample |
| `focusCeilingZ` | none | µm, device frame | Sample-side Z bound; required on a real stage |
| `focusMargin` | 100 | µm | Distance beyond the reference focus |
| `maxRelativeZ` | 100 | µm | `MoveFocusBy` bound |
| `maxZOffset` | 200 | µm | `ZOffset`, `ZStack.TowardSample` bound |
| `maxAutofocusRange` | 200 | µm | Autofocus range bound |
| `safeZ` | `safePositionZHoming` | µm, device frame | Retract position |
| `maxObjectiveFocusDifference` | 3,000 | µm | Objective change with focus correction |
| `requireHoming`, `requireTravelLimits`, `requirePixelSizeCalibration` | true on a real stage, false on a virtual one | | Readiness |
| `requireCollisionProtection`, `requirePlateForImaging` | false | | Readiness |
| `fallbackTravel` | none | µm per axis | Bounds when an axis has no enabled limit (virtual stage only) |
| `maxIntensityPercent` | 100 per source | % | Intensity cap |
| `maxLightOnSeconds` | 600 | s | `SetIllumination` bound |
| `maxPositions`, `maxImagesPerRun` | 10,000; 20,000 | | Run size |
| `maxBinaryBytes`, `maxPendingBinaryBytes` | 128 MiB; 256 MiB | bytes | Fetch limits |
| `maxExportPartBytes` | 32 MiB | bytes | `PartSize` bound |
| `preparedLifetime` | 600 | s | Prepared exports and stitched images |
| `previewRate` | 2 | 1/s | Preview rate limit |
| `evictableHours` | 24 | h | `Retention` `evictable` |
| `runRetention` | 500 | runs | Run index size |
| `publishHttpUrl` | false | | `RunSummary.DataUrl` |
| `executionLifetime` | 180,000 | s | `sila_server.default_lifetime`; longer than the longest `MaximumDuration` (172,800 s) |

> Estimate: `maxObjectiveFocusDifference` 3,000 µm has no measured basis. Measure on a FRAME in step 15.

Check: a unit test loads the virtual setup and a setup with an invalid value. The second one fails with a message that names the key.

## Step 3. Change ImSwitch core

Do these changes in the managers and controllers, not in the SiLA package:

1. `PositionerManager.setTravelLimits` and the FRAME `travel` step emit `sigTravelLimitsChanged(axis, min, max, enabled)`.
2. `PositionerManager` checks `sila2.focusCeilingZ` next to the travel limits for every Z target toward the sample, from every interface. The HTTP 409 detail gets a reason code: `travelLimit`, `focusCeiling`, `collision`.
3. `controller/busy.py` gets the keys `Handover` and `WorkcellLock`. While the `WorkcellLock` key is present, HTTP endpoints that move, light or start return 423. Reads and stops stay open.
4. `ExperimentController` gets a frame listener registry. A listener receives every stored frame (all channels and planes) with its pixels and indices. It receives the frame after `storage.py` flushed it. `sigExperimentTileAcquired` is not enough: it has no pixels and fires only for the first channel and plane of a tile.
5. A camera-state snapshot and restore helper (trigger mode, live view, exposure, gain, binning), used around every SiLA run.

Check: the existing tests under `imswitch/imcontrol/_test/` pass. New unit tests cover the signal, the ceiling refusal with its reason code and the 423 response.

## Step 4. Create the package layout

```
controllers/sila2/
  features/      one module per feature, SiLA decorators only, no ImSwitch logic
  errors/        defined execution errors per feature
  io/            ImSwitch access, no SiLA imports:
    config.py  units.py  frames.py  plates.py  motion.py  constraints.py
    runs.py    storage_read.py  previews.py  binaries.py  handover_state.py
  fdl/           the contract (step 1)
```

Rules:

- `io/` raises neutral exceptions (`io.errors.Busy`, `io.errors.LimitReached`, ...). Each feature maps them to its own defined errors. SiLA scopes errors to a feature. An `InstrumentBusy` of `StageController` that `ImagingController` raises reaches the client as an undefined error.
- `io/units.py` defines the units once: `MICROMETER`, `MILLISECOND`, `SECOND`, `NANOMETER`, `PERCENT`, `DEGREE` from `unitelabs.cdk.units`, and `MILLIWATT = units.unit("mW")`.
- Features call ImSwitch controllers with `asyncio.to_thread`.

Check: `ruff check imswitch` passes. No module in `io/` imports `unitelabs`.

## Step 5. Write the io helpers that carry safety

### 5.1 Frames and plates (`io/frames.py`, `io/plates.py`)

1. `device_to_user(p, offset)` and `user_to_device(p, offset)`.
2. `placement_to_device(placement, offset)`: converts a stored plate placement with the live offset. First verify the frame of `experiment.platePlacements` (open question in `DECISIONS.md`).
3. `plate_offset_to_stage(offset_unitelabs, placement, map_rotation)`: flips Y and applies `placement.to_stage`. The input uses the UniteLabs labware frame (+Y toward row A). The ImSwitch plate-map frame has rows along +Y.
4. `sila_objective_to_imswitch(key)` and back, per `docs/OBJECTIVE_INDEXING_CONVENTION.md`. The key is the slot name when every slot has a unique name (not empty, not "No Name"), else the slot number as text, from 1 (D3).

Tests:

- A non-zero offset.
- An asymmetric plate at plate-map rotation 0 and 180.
- A1, A12, H1 and H12 of a UniteLabs library plate give the same stage positions as `getPlateWells`.
- The slot mapping for every slot.

### 5.2 Motion reservation (`io/motion.py`)

One server-wide reservation for stage, turret, camera exposure and light.

```python
class MotionReservation:
    def reserve(self, owner: str) -> Token: ...    # raises io.errors.Busy with the busy reasons
    def claim(self, token: Token) -> None: ...     # called first in the command body
    def release(self, token: Token) -> None: ...   # called in the body's finally
    # watchdog: a token that no body claims within 5 s is released
```

`reserve` also checks `busy.busy_reasons(master)` and the hand-over state, so HTTP, UI and job activity refuse a SiLA command.

Tests: a second reserve gives `Busy`. The watchdog releases an unclaimed token after 5 s. The body releases the token in `finally` after an exception.

### 5.3 Constraint helper (`io/constraints.py`, internal)

`add_constraint` appends to the list and refuses structures. A second call after a SiLA server restart gives 2 `MaximalInclusive` elements and breaks the XSD. Use one helper for start and refresh:

```python
def set_bounds(constrained_type, minimum, maximum):
    # internal: Constrained.constraints of CDK 0.18
    keep = [c for c in constrained_type.constraints
            if not isinstance(c, (sila.constraints.MinimalInclusive, sila.constraints.MaximalInclusive))]
    constrained_type.constraints = keep + [sila.constraints.MinimalInclusive(minimum),
                                           sila.constraints.MaximalInclusive(maximum)]
```

1. Build every constrained type in a factory before `Connector.register`: axis X, Y, Z target, `ImagingPosition`, `ChannelSettings`, `TeachPlatePlacement` points. Structures cannot take `add_constraint`.
2. Register each constrained type in a registry with its source (`travel.x`, `travel.z_target`, `detectors`, ...). SiLA copies shared types into each feature; the registry holds every copy.
3. In each feature's `on_before_start`, call the helper for the feature's parameters. It is idempotent.
4. On `sigTravelLimitsChanged`, take the motion reservation. This waits until no motion command runs. Call `set_bounds` on every registry entry of the axis. Release the reservation and increment `ConstraintRevision`.

Tests:

- Start the server twice with the same feature instances. Assert 1 `MinimalInclusive` and 1 `MaximalInclusive` per parameter.
- After `setTravelLimits`, assert equal bounds on every copy and the new value in `GetFeatureDefinition`.

> To verify (release gate): an in-process CDK test server decodes `MoveFocusTo` and `ImagePositions` against the replaced bounds. This includes structure elements. If not, implement the guarded restart of `DECISIONS.md` DP3 step 5.

### 5.4 Run index and storage (`io/runs.py`, `io/storage_read.py`)

1. Folder `<data>/SiLA/<date>_<RunId>/`: one OME-Zarr store per position through `storage.NgffImage`, the HCS layout for wells, and `run.json`.
2. `run.json` holds the request, the client identity, `ClientRequestId`, `RunSequence` and `frame: device`. It also holds the stage offset at start, objective, pixel size, binning, labware IDs, retention, acknowledged job steps, errors and the final state.
3. The index persists `RunSequence` (a counter, not the clock) and a `ClientRequestId` → `RunId` map. Both survive a restart. At start, mark runs that were active as `interrupted`.
4. An image becomes visible in the index only after `storage.py` flushed it.
5. Write readers for 4 outputs: one plane as single-plane OME-TIFF, one position as CZYX OME-TIFF, a pyramid level of the stitched canvas, and whole-file ZIP parts. Compute the output size before reading pixels and refuse above `maxBinaryBytes`.
6. Index runs of jobs (`listAufgabenRuns`) and of the UI (`getExperimentRuns`) with `PerImageAccess` false when their images are not indexed.

Tests: restart with an active run gives `interrupted`; `RunSequence` orders runs after a clock jump; `ClientRequestId` lookup after a restart.

### 5.5 Previews (`io/previews.py`)

1. Encode an 8-bit JPEG. Stretch from the 0.1 to the 99.9 percentile per channel.
2. Record the window as `DisplayMinimum` and `DisplayMaximum`.
3. Lower the quality until the JPEG is at most 256 KiB.
4. A token bucket at `previewRate` drops JPEGs above the rate.
5. Treat an RGB frame as one channel with 3 samples.

Test: a 12-bit image in uint16 gives a visible preview.

### 5.6 Binary store (`io/binaries.py`, internal)

1. Wrap `BinaryTransferHandler` (private `_binaries`) to count pending bytes. Count a value twice during the encode.
2. A janitor task deletes expired values every 10 s.
3. Fetch commands check the pending bytes first and raise `TransferBacklogFull` above `maxPendingBinaryBytes`.
4. A prepared-file store (`PreparedId`, files on disk, `ExpiresAt`) with its own janitor.

Test: 20 fetched images that nobody downloads free their memory within 70 s.

## Step 6. Declare enumerations and errors

1. Declare states, kinds, reasons and codes as `enum.Enum`. The member name gives the wire value: `PREPARING_FOR_INPUT` goes on the wire as `preparing for input`. `_gen/fdl.py` has `member()` and `wire()` to derive both from the XML. Output enumerations have an `UNKNOWN` member.
2. Declare axis names, unit labels and SiLA type names as `typing.Literal[...]`.
3. Declare absent values as `list[T]` with `MaximalElementCount(1)`. The CDK refuses `Optional`.
4. Output types (`RunSummary`, `ImageRecord`, `ChannelRecord`, `ImageData`, ...) have no setup Set, no setup range and no setup `MaximalLength`.
5. Every `String` that can grow has a `MaximalLength` below 2 MiB; the framework refuses longer strings.
6. Write one exception class per defined error in `errors/<feature>.py`, with the description of the XML.

Check: the snapshot test of step 13 shows the same `Set` values as the XML.

## Step 7. Apply the command conventions

For every observable command that moves, lights or acquires:

```python
@sila.ObservableCommand(mode=sila.ExecutionMode.SINGLE, errors=[...])
async def move_to(self, x: X, y: Y, retract_focus: bool, *, status, intermediate) -> StagePosition:
    token = self._reservation_of(status)          # claim the token taken in the validator
    try:
        return await self._io.move_xy(x, y, retract_focus, stop_event=...)
    except asyncio.CancelledError:
        await self._io.stop_axes_and_light()      # cleanup inside the body
        raise
    finally:
        self._motion.release(token)               # after the hardware stands still

@move_to.validator
def _check_target(self, x, y): ...                # live limits, homing, frame checks

@move_to.validator
def _reserve(self, metadata): ...                 # ALWAYS the last validator
```

Rules:

1. Put every live check in a validator. A `ValidationError` raised in the body becomes an undefined error.
2. Register the reservation validator last. Validators run in registration order and the first refusal stops the command; an earlier reservation would leak until the watchdog.
3. Check `ClientRequestId` in the first validator. A retry of an ended run returns that run before any readiness check.
4. Call `status.update` at least once per minute; set `sila_server.default_lifetime` to `executionLifetime`.
5. While a cleanup runs, `InstrumentController.State` is `stopping`.
6. Write the command docstrings with `Args`, `Returns`, `Yields` and `Raises` in the CDK format. `Raises` lists only defined execution errors. Each description says "Protected by the workcell lock" or "Not protected", and states the SINGLE behavior (a repeat gets `InstrumentBusy`).

Every command that returns a large binary is unobservable (`@sila.UnobservableCommand()`). The CDK then creates the binary while the client waits.

## Step 8. Implement the lock

1. Subclass the CDK `LockIdentifier`. Override `intercept`: while `lock is None`, accept and return. Override the metadata parsing: while no client holds the lock, accept missing or empty bytes.
2. Replace `datetime.now()` in expiry and `last_usage` with `time.monotonic()`.
3. Declare the affects list from the "Lock" table of `DECISIONS.md`.
4. While a run that the lock holder started is active, set `last_usage` on each `status.update` through the public `LockController.lock` property. Stop when the run ends.
5. Add the `busy.py` `WorkcellLock` key when a client takes the lock, and remove it when the lock ends.
6. Publish `InstrumentController.LockRemainingTime`.
7. Register `LockController` last.

> To verify: the metadata override works for observable and unobservable commands on unitelabs-sila 0.14.2. Source to check: `sila/server/metadata.py` and a test server. If not, document that clients always send the identifier.

Tests:

- With no lock, a protected call without metadata succeeds.
- With a lock, a call with a wrong identifier fails.
- With a lock, `StopAll` succeeds with a wrong identifier.
- With a lock, an HTTP move gives 423.

## Step 9. Implement the standard features

1. `SimulationController`: subclass `SimulationControllerBase`. `simulation_mode` is true when every device of the setup is virtual. A call for the current mode returns. A call for the other mode raises `StartRealModeFailed` or `StartSimulationModeFailed` with the setup name. Never change the setup.
2. `CancelController`: write it from the XML. `CancelCommand(uuid)` finds the execution with `Context.find_command_execution` and calls the stop callback that each execution registered. `CancelAll` does this for every running execution.
3. `LabwareTransferSiteController`: the byte-identical standard v1. Refusals are `InvalidCommandSequence` with the cause as message prefix; `HandoverController.LastHandoverError` gets the typed cause.
4. `LockController`: step 8.

Check: `GetFeatureDefinition` of each standard feature equals the file in `fdl/` structurally.

## Step 10. Implement the custom features in this order

Test each feature on the virtual microscope before the next one.

| Order | Feature | Key points |
|---|---|---|
| 1 | `DeviceInformationProvider` | Static reads |
| 2 | `InstrumentController` | `State`, `BusyReasons`, `ReadinessIssues`, `ConstraintRevision`, `SessionId`, `LastError`, `LockRemainingTime`; `StopAll` with the subsystem list, never refused, idempotent |
| 3 | `StageController` | Device frame; startup bounds (5.3); `MoveBy` and `MoveFocusBy` validators read the position under the reservation; `FocusGuardNotSet`; `Stop` idempotent; one shared `Position` publisher, at most 10 values per second |
| 4 | `ObjectiveController` | `MoveToObjective`: light off, Z to safe, turret with `skipZ=True`, optional Z from the safe side; focus checks in a validator; `TurretPosition` |
| 5 | `CameraController` | Union constraints plus per-camera validators; `SetBinning`; `SnapPreview` with `stopLiveViewForLongExposure`; `CameraNotReady` for a placeholder |
| 6 | `IlluminationController` | Percent of the native range; per-source cap; automatic switch-off timer that runs also when the client is gone |
| 7 | `AutofocusController` | Sweep inside limits and reference + margin; light off in `finally` |
| 8 | `PlateController`, `TeachingService` | Placements converted with the live offset; teaching writes the setup |
| 9 | `HandoverController` + standard hand-over | State machine persisted in `<config>/sila2_handover.json`; Prepare stops live view, focus lock, scans, pumps, valves, switches all light off, retracts Z, moves to the loading position; `busy.py` `Handover` key; `ResetHandover` compare-and-set; `recovery required` until `Home` |
| 10 | `ImagingController` | Step 11 |
| 11 | `RunDataController` | Step 12 |
| 12 | `JobController` | `AufgabenController` calls; `AcknowledgedSteps` logged in `run.json`; `AbortJob` idempotent |

## Step 11. Implement acquisition

1. Validate at initiation: positions, converted plate targets and the labware footprint. Also check channel ranges per camera and source, Z, image count ≤ `maxImagesPerRun`, pixel size and placeholder cameras.
2. Create the run (index entry, `RunSequence`, `run.json`) before the first move, so `ActiveRun` gives the `RunId` at once.
3. Multi-position commands run `startWellplateExperiment` and receive frames through the listener registry (step 3.4). Move Z-safe between positions; apply `SettleTime` after each XY move and channel switch.
4. `AcquireImage` and `AcquireImageAt` write through `storage.NgffImage` directly.
5. After each flushed image, send one `AcquiredImage` with the record and, within the rate limit, a JPEG.
6. Build the response of `AcquireImage(At)`: add previews until the response holds 3 MiB. Then add records with `PreviewStatus` `budget exceeded`.
7. `CaptureImage` (unobservable): take the motion reservation, move when `Position` is given, take one frame with the light on only during the exposure, and return it through the shared output helper. Write no file.
8. In `finally`: light off, files closed, camera state restored, final state in `run.json`.
9. `StopRun`: stop after the current image; the run ends `stopped` and its images stay fetchable.

## Step 12. Implement the data commands

1. `FetchImages`: read the run index and build at most `Count` images in the requested direction. Stop when the inline images reach 3 MiB or the transferred images reach `maxBinaryBytes`. Return `NextOffset`, `ImagesStored` and `RunState`.
2. `FetchLastRunImages`: resolve `LastEndedRun` once, then do `FetchImages` for its `RunId`.
3. `FetchPositionStack`: one CZYX OME-TIFF with `PhysicalSizeZ` and per-plane `PositionZ`; `ResultTooLarge` above `maxBinaryBytes`.
4. `PrepareExport`, `PrepareStitchedImage`: write the files into the prepared store, return `PreparedId`, sizes and `ExpiresAt`. `FetchExportPart` and `FetchStitchedImage` only read prepared files.
5. `DeleteRun`: only runs that a SiLA client started; idempotent.
6. One output helper serves `CaptureImage` and every `Fetch*` image command. It reduces the image by the mean of n x n blocks to `MaximalEdgeLength`, multiplies the OME-XML pixel size by n, and for `OutputBitDepth` 8 scales linearly from the camera range. It checks the size against `maxBinaryBytes` before it reads pixels.
7. `Retention` `evictable`: the janitor deletes the images when a client fetched each image once, or after `evictableHours`. It never deletes them while a fetch of the run ran in the last 60 s. `GetRun` stays readable; image reads raise `RunEvicted`.

## Step 13. Add the definition snapshot test to CI

1. Start all features on the virtual setup without a network listener.
2. Call `GetFeatureDefinition` for every feature.
3. Compare each structurally (identifiers, types, constraints, Set values, errors, observability) with `fdl/*.sila.xml`. Ignore the startup values that differ by setup; compare those against the virtual setup values instead.
4. Fail the build on any difference.

A second CI test walks every observable command. It fails if a response type, at any depth, contains a Binary without a `MaximalLength` of at most 2 MiB.

## Step 14. Write the tests

Run `pytest imswitch/imcontrol/_test/unit` and `pytest imswitch/imcontrol/_test/api -m "not hardware"`. Add at least:

| Area | Test |
|---|---|
| Constraints | Bounds from the virtual setup; idempotent start; refresh after `setTravelLimits` on every copy; `ConstraintRevision` + 1 |
| Relative moves | The server refuses `MoveBy` with a non-zero offset near a limit at initiation |
| Z safety | Ceiling, reference focus + margin, `FocusGuardNotSet` |
| Exclusivity | Start `MoveTo` twice without an await between: the second gets `InstrumentBusy`; `MoveTo` during `ImagePositions` gets `InstrumentBusy`; the reservation is not leaked after a parameter refusal |
| Cancel | `CancelCommand` during `MoveTo`: `State` is `stopping` until the axes stand still; the body releases the reservation after the cleanup |
| Stop | `StopAll` during a run gives a `StopReport`; the run ends `stopped` and stays fetchable |
| Lock | The "Lock" table of `DECISIONS.md`, row by row |
| Hand-over | Motion and light refused from SiLA, HTTP and UI during a hand-over; `ResetHandover` compare-and-set; state after restart |
| Data | `AcquireImage` response under 4 MiB with 8 channels and a Z stack; `FetchImages` paging with a slow client; janitor eviction; `PreparedExpired`; `RunEvicted`; `GetRunByClientRequestId` after restart |
| Plates | UniteLabs library offsets for A1, A12, H1, H12 at rotation 0 and 180 |
| Enums | Wire values match the XML |

## Step 15. Verify on a FRAME (ask first)

These steps move real hardware. Get the operator's approval before each one. Use relative moves of a few µm first. Keep `StopAll` ready.

1. Measure `focusCeilingZ`, `focusMargin`, `maxObjectiveFocusDifference` and the unit of the A axis. Write them into the stand's setup.
2. Run the FRAME travel calibration and check that `TravelLimits`, the XML bounds and `ConstraintRevision` change while no command runs.
3. Check, through the UniteLabs cloud endpoint, that a `MoveTo` beyond a bound returns a `ValidationError` that names the parameter, and that the cloud UI shows the bounds.
4. Measure the p95 time of `FetchImage` for the largest frame and of a 10-image `FetchImages` page on the Raspberry Pi 5. Above about 1 s for one image, add a prepare step.
5. Download a 32 MiB export part through the UniteLabs cloud within 60 s. Raise `maxExportPartBytes` only after a larger part passes.
6. Check that the sila2 Python client and the SiLA Browser accept a defined error on `Command_Initiate` and the originator `com.openuc2`.

## Step 16. Release

1. Keep `MaturityLevel="Draft"` until steps 13 to 15 pass, then set `Verified` in `_gen/fdl.py` and rebuild.
2. Do all renames before v1.0. A later rename is a breaking feature version change.
3. Send the CDK change requests of `DECISIONS.md` to UniteLabs. When CDK 0.19 has a public `set_constraints` and binary hooks, replace the internal helpers of steps 5.3 and 5.6.
