# UniteLabs / SiLA 2 integration — work packages (SLAS 2027)

Goal: a FRAME running ImSwitch joins a UniteLabs workcell as a plain SiLA 2 server. The
workcell plugs the microscope into its switch, finds it, and calls it from a workflow
(pick-and-place a plate onto the stage, image it, hand it back). The same unit runs at
SLAS 2027 in San Diego.

How to use what exists: [SILA2.md](SILA2.md). Reference:
[Build a SiLA client](https://docs.unitelabs.io/connector-development/tutorial/build-a-sila-client/).

additional information after talking to Lukas:

- Coordinate-list acquisition ->  send stage coordinates from their own labware library @lukas => muss ich die Library kennen? 
--> Nein, we take care of calculating the correct coordinates, based on our coordinate system and labware definitions.
- 0 position must match your 0 position => do you happen to have a documented reference anywhere @Lukas? 
--> Our coordinate system is relative to the robot base that operates the device in this case. All we would need is A reliable reference point on your microscope that defines zero. Does this change? I assume this gets calibrated? What is the definition of zero right now?
- set unitelabs/sila parameters via user interface 
--> Yes, all the config, especially the local and cloud network config.


we should also add the calibration plate to the layouts in the multidimensional imaging  both the wellplate pcb and the two slide s with 3 pinholes 



## Starting point (2026-11-25)

- A CDK `Connector` in a daemon thread; three features with commands in two variants
  (plain and `_ul` with units); errors returned as `False` / `""`; blocking hardware calls on
  the SiLA event loop (a move stalled every other client).
- Hard-coded server UUID and UniteLabs dev cloud endpoint; `unitelabs-*` unpinned
  (installed: cdk 0.9 / sila 0.7, the tutorial needs sila >= 0.12).
- `sila.*` used at module level outside the import guard; widget key `SiLA2` vs `SiLa2`.

## Work packages

| WP | Title | Content | Status |
|---|---|---|---|
| S0 | Adapter hygiene | Stable UUID (host + port, or `serverUUID`); mDNS discovery; TLS; cloud endpoint from the setup; cdk 0.18 / sila 0.14 pinned; widget key; server reported running while the cloud connection retries | Done (virtual) |
| S1 | Features in CDK style | Stage, Imaging, Experiment features rewritten: one variant per command, µm / ms units, defined errors (StageLimitReached, InstrumentBusy, UnknownDevice, NotAvailable, PlateNotCalibrated), calls in worker threads through the controllers (travel limits, busy checks), observable Home / Autofocus / ImageWells | Done (virtual) |
| S2 | Hand-over + demo functions | SiLA standard `LabwareTransferSiteController` (passive side: light off, stage to loading position, sequence checks); `SetPlateOrigin`, `MoveToWell`, `ImageWells`, `SnapImage` (JPEG), `SaveImage` (OME-TIFF), `SwitchOffIllumination`, `Autofocus` | Done (virtual) |
| S3 | Check client + CI | `imswitch-sila-check`: every property and command, refusals, motion / light / homing behind flags, JSON report; pytest against the virtual microscope in `test.yml` | Done (virtual) |
| S4 | Unit for UniteLabs | Current FRAME instead of the old demo device; setup with `sila2` block and a taught `sampleLoadingPosition` the gripper can reach; DHCP + fixed host name; image with the CDK. Hand over in person (1–2 h) or ship | Open |
| S5 | SLAS demo | Their workcell: plate incubator → FRAME → image → back, run by their scheduler. Our Innovation Avenue table. Contacts and booth material | Open |
| S6 | Optional | AI lab-automation hackathon in Munich; self-assess ImSwitch against the "AI-ready instrument interface" scorecard preprint | Decide |

Added while building S0–S3 (missing from the first plan):

| WP | Title | Content | Status |
|---|---|---|---|
| S7 | Role in the workcell | Decided 2026-11-25: the microscope is a passive device in the UniteLabs workcell; their scheduler runs the workflow and calls our functions. So we expose them: objectives (Objectives, CurrentObjective, MoveToObjective) and saved Aufgaben jobs (Jobs, RunJob, AbortJob) added to the features. Still to confirm with UniteLabs: the hand-over feature identifier, cloud vs local network, TLS | Done (virtual); identifiers to confirm |
| S8 | Lock against the UI | SiLA standard Lock Controller; while locked, the HTTP API (UI) may read and stop but gets 423 for moves, light and starts, busy checks refuse other starters, the timeout runs from the workcell's last call, `releaseWorkcellLock` frees it by hand. Advisory between SiLA clients (the framework would require the lock id on every call) | Done (virtual) |
| S9 | Persist plate origin and loading position | `SetPlateOrigin` per labware into `sila2.plateOrigins`; `TeachLoadingPosition` / `PositionerController/setSampleLoadingPosition` into `sampleLoadingPosition{X,Y,Z}`; the virtual stage drives to its loading position too. A UI button for teaching is not built yet | Done (virtual) |
| S10 | Hardware run of the check | `imswitch-sila-check` without flags, then with `--motion --light`, then `--teach` and `--home`, on the FRAME that goes to UniteLabs; fix what it finds | Open (Bene) |
| S11 | Quieter error logs | Refusals (defined and validation errors) log one line with the error; real errors keep a plain traceback. Refusals answer in 1 ms instead of 0.1–0.3 s | Done (virtual) |
| S12 | Black-box client from the tutorial | A fresh coding agent built a client from the UniteLabs tutorial alone: discovery, all 85 elements, 8 server faults found and fixed, its checks folded into `imswitch-sila-check` (see SILA2.md). Library notes for UniteLabs listed there | Done (virtual) |

```mermaid
flowchart LR
  S0[S0 hygiene] --> S1[S1 features]
  S1 --> S2[S2 hand-over + demo]
  S1 --> S3[S3 check + CI]
  S2 --> S3
  S7[S7 role: exposed functions] --> S3
  S8 --> S3
  S9[S9 persist positions] --> S3
  S3 --> S10[S10 hardware check]
  S10 --> S4[S4 unit on site]
  S8[S8 lock] --> S5
  S4 --> S5[S5 SLAS demo]
  S6[S6 optional]
```

<<<<<<< Updated upstream
## Review and interface of 2026-12-03 (UniteLabs hand-over)

UniteLabs reviewed the server and handed over the final interface (13 `com.openuc2` features
and 4 SiLA standard ones, `imswitch/imcontrol/controller/controllers/sila2/fdl/`). Built on
branch `feat/sila2-interface`, virtual microscope only.

| Item | Content | Status |
|---|---|---|
| LIVE-D15 | JupyterLab ran without token on all interfaces: random token per start, passed to the UI | Done |
| LIVE-D1 | SaveImage wrote outside the data folder: name sanitised, then SaveImage removed (runs have no paths) | Done |
| M1 | The lock protected nothing; any read renewed it: LockController v2 enforced on the protected commands, optional while unlocked (D2), monotonic, renewed by the holder's calls and runs | Done |
| M2, M3 | Motion during a hand-over; diagonal XYZ to the loading position: HandoverInProgress / HTTP 423 / busy key; Z away, XY, then Z | Done |
| M4 | Failed or stopped runs returned success: runs end with their true state and defined error | Done |
| M5, M6 | Unobservable, parallel moves; no stop-everything: observable SINGLE moves with a motion reservation; InstrumentController.StopAll | Done |
| M7 | Results lost after 1 h: `sila2.executionLifetime` (50 h) | Done |
| M8 to M11 | Light off, autofocus, objective change, busy checks reported success on failure | Done |
| M13 | Bundled setups connected to one UniteLabs tenant: endpoint removed, test added | Done |
| Steps 1 to 14 of IMPLEMENTATION.md | Contract in the repo, setup keys, core hooks, io helpers, 17 features, lock, acquisition, data commands, snapshot test in CI | Done (virtual); deviations in DECISIONS.md "Implementation notes" |
| Step 15 | Measurements and checks on a FRAME | Open (hardware) |
| D6 to D8 | A is the turret; the Z direction is measured by the FRAME calibration (with the focus ceiling); originator `com.openuc2` (DECISIONS.md) | Decided 2026-12-05; D7 to verify on a FRAME |
| S20 | SiLA settings panel: System → Lab automation, on switch, sila2 block, live restart | Done (virtual) |

The interface also covers S13 to S17 of the session of 2026-12-02 (startup constraints with
in-place refresh, Set constraints, validation errors, one `Position` property, coordinate lists
with images).
=======
## After the on-site session (2026-12-02)

UniteLabs ran the square-plate FRAME from GroundControl and their platform. They found
the following, and our own run of the FRAME added the second table. More items from
UniteLabs are expected.

### SiLA features

| WP | Title | Content | Status |
|---|---|---|---|
| S13 | Travel limits as constraints | Read the travel limits when the server starts and attach them as `MinimalInclusive` / `MaximalInclusive` to `MoveTo` (x, y) and `MoveFocusTo` (z). A move that is too far is then refused before anything moves, and the generated client UI marks the value red. Today these parameters are plain `Micrometer`, and the refusal (`StageLimitReached`) only comes while the move runs. The constraints differ per instrument, so the features have to be built after the setup is loaded | Open |
| S14 | Set constraints for fixed choices | `MoveToObjective` slot: only the configured slots (today `>= 0`, so slot 3 fails while it runs). Detector names in `SnapImage`, `SaveImage` and `SetExposureTime`. Illumination sources in `SetIllumination` | Open |
| S15 | Validation errors reach the client | Send out-of-range values for every constrained parameter and check that the client receives a SiLA validation error, not an execution error. Add these cases to `imswitch-sila-check` | Open |
| S16 | One `Position` property | Rename `SubscribeLivePosition` to `Position` and remove the unobservable `GetPosition`: a client reads the observable property once. Check that the stream updates in GroundControl; it did not appear to during the session | Open |
| S17 | Images at a list of positions | UniteLabs keeps its own labware library and wants to send stage coordinates, not well names. Add an observable command that takes a list of XY(Z) positions and returns each image as an intermediate response (binary with a content-type constraint), plus a variant that saves to a path. Keep `SnapImage` as the slow, single-position path. Open question: backpressure on the Pi (SD card vs SSD); fallback is a "images of the last run" command | Open |
| S18 | Coordinate frame for external labware | Document where 0,0 is after homing and calibration, the axis directions, and the taught loading position as the shared reference point, so their labware coordinates can be transformed into stage µm | Open |
| S19 | Robust after network changes | After the network dropped and came back, the server stopped answering and was only visible locally, not in the cloud. Reproduce by switching Wi-Fi off and on. Look for a blocking sync call on the SiLA event loop and for a cloud connection that never reconnects (the cloud log lines and `getSiLA2Status` → `cloud` added on 2026-12-02 show the state) | Open |
| S20 | SiLA settings in the UI | A settings panel for the `sila2` block: server name, host, port, UUID, discovery, cloud endpoint (host name only) and TLS. It writes the setup JSON. Best case: the server restarts with the new settings at once; otherwise they apply at the next start, and the panel says so | Open |
| S21 | Deployment of the unit | Update the unit to the latest release tag (the session found `Home` missing, which master has). Set `cloudEndpoint` as a bare host name once UniteLabs gives it. The Docker image fails the build when the CDK does not import (done). Optional: remote access through the Machine Administration token, distinct server names for two microscopes | Open |
| S22 | 3D model with axes | A GLB of the outer shell with the moving parts linked to X, Y, Z and A, so their platform can animate it from the `Position` stream | Open |

### FRAME and UI

| WP | Title | Content | Status |
|---|---|---|---|
| F1 | Light at the start of the FRAME calibration | After homing, the stage sits over the metal rim of the holder and the first image is dark. Move to a position over the plate (e.g. X/Y = 20 mm / 20 mm on a well plate) before the first light check, so the check sees light | Open |
| F2 | Faster calibration moves | Every calibration move uses a fixed speed (`FrameCalibrationController._speed = 20000`). Make it a calibration setting, limited by the setup's tested stage speed | Open |
| F3 | Sub-steps in the calibration UI | Show the sub-steps of the running calibration step (e.g. "homing X", "searching via") in the frontend. Nice to have | Open |
| F4 | Live position during experiments | Question: can `ExperimentController` read the position from the hardware at 0.5–1 Hz while a scan runs, so the UI shows where the stage is, not only the last position? Position reads share the serial link with the moves, so a read must not interfere with waiting for a blocking move | Question |
| F5 | Central error bus | One controller that is always loaded and collects errors from all controllers and managers (end stop not reached in time, move out of range, camera stalled, ...), pushes them to the frontend as one signal, and keeps a short list of recent errors to read over HTTP | Open |
| F6 | App list in the backend | The list of apps visible in the frontend is stored in the setup (config JSON), so it is the same in every browser and survives a cache reset | Open |
| F7 | Missing-widget errors | Fix the errors when the frontend opens an app whose controller this setup does not load. The app is hidden or says "not available on this setup" | Open |
| F8 | Presets in the backend | Store the presets (Z, illumination, ...) in the backend, like the live-view presets (`LiveViewController/getLiveViewPresets`), so every browser sees the same ones | Open |
| F9 | Live stream after plate calibration | After the plate calibration, the live stream stays paused while the frontend shows it as running. Restart the stream at the end of the calibration (also when it fails or is cancelled), or make the frontend show the real state | Open |

```mermaid
flowchart LR
  S13[S13 limit constraints] --> S15[S15 validation errors]
  S14[S14 set constraints] --> S15
  S15 --> S10
  S16[S16 Position] --> S22[S22 GLB with axes]
  S17[S17 image list] --> S18[S18 coordinate frame]
  S19[S19 network robustness] --> S21[S21 deployment]
  S20[S20 SiLA settings UI] --> S21
  S21 --> S4
  F5[F5 error bus] --> F3[F3 calibration sub-steps]
  F1[F1 light after homing] --> S10[S10 hardware check]
  F9[F9 stream after calibration] --> S10
```
>>>>>>> Stashed changes

## Timeline

| When | What |
|---|---|
| Week 48 (now) | S0–S3, S7–S9 done on the virtual microscope; identifiers to confirm with UniteLabs |
| Early December | S10 on the FRAME; hand-over of the unit (S4) before the partner travels; after that, testing goes remote with `imswitch-sila-check` |
| Mid December – January | S4 fixes from their side; S5 dry runs |
| SLAS 2027, San Diego | S5 |

## Out of scope

- An MCP server on the device. The partner's view: an LLM needs the workcell context
  (devices, inventory, scheduler), which lives one layer above the device; SiLA plus the
  existing HTTP API is the device layer.
- Changing ImSwitch's HTTP API for SiLA. The SiLA features call the controllers.
