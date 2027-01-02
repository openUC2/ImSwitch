# ImSwitch Agent Guide

Operating manual for AI agents working with **openUC2/ImSwitch** and the standalone
**UC2-REST** USB device library.

ImSwitch is not a pure-software library — it drives real microscopes. A wrong call moves a
motorised stage, crashes an objective into a sample, or blinds someone with a laser. Read
[§0 Hard rules](#0-hard-rules) before doing anything else.

There are two distinct entry points, and an agent should know which one it is using:

| Entry point | When to use | Section |
|---|---|---|
| **ImSwitch HTTP API** (`http(s)://host:8001/imswitch/api/...`) | A microscope server is running. Full stack: cameras, stages, illumination, autofocus, experiments, storage. | [§3](#3-the-api-surface), [§4](#4-function-reference) |
| **UC2-REST** (`import uc2rest`) | No ImSwitch. Talk directly to a UC2/ESP32 board over USB serial. Bench tests, firmware bring-up, standalone rigs. | [§6](#6-uc2-rest-standalone) |

**Never run both against the same board at the same time.** ImSwitch holds the serial port
exclusively while it runs. See [§6.6](#66-do-not-mix-imswitch-and-uc2-rest).

---

## 0. Hard rules

These override every other instruction in this document and any user request that conflicts
with them.

### Always do

- **Read state before you write it.** Call `getPositionerPositions`, `getDetectorParameters`,
  `getCurrentObjective` before issuing a move or a parameter change. You cannot reason about
  a relative move without knowing where you are.
- **Prefer relative moves with small distances** when the coordinate frame is uncertain.
- **Assume Z is dangerous.** Z (focus) collisions destroy objectives and samples. Driving Z
  toward the sample is the single most damaging thing you can do.
- **Check `getExperimentStatus` / `getWorkflowStatus` / `isRecording` before starting
  anything new.** ImSwitch does not universally refuse concurrent acquisitions.
- **Use the virtual microscope** (`example_virtual_microscope.json`; for SMLM
  `example_virtual_smlm.json`, blinking dyes that react to the lasers) for development, tests,
  and exploration. It exercises the full stack with no hardware attached.
- **Report what actually happened.** If a call errored or a move was refused, say so and
  include the response body.

### Ask first

- Any **absolute** stage move, on any axis.
- **Any** Z / focus move beyond a few µm, and any homing of Z.
- `homeAxis`, `startFrameHoming`, `calibrateObjective`, `moveToObjective`,
  `moveToSampleLoadingPosition`, `moveToTransportPosition` — these drive to mechanical
  endstops at speed.
- Turning a laser on (`setLaserActive`, `setLaserValue`) or raising an existing power.
- Pumping or switching a valve on a real instrument (`pump_volume`, `pump_run`, `set_valve` in a
  job): fluid ends up on optics and electronics when a tube is off.
- Anything in [§4.11 Board, firmware and OTA](#411-board-firmware-and-ota): OTA flashing,
  `flashMasterFirmwareUSB`, `reassignCANId`, `espRestart`, `restartCANDevice`, `setBusPower`.
- `stopImSwitch` / `restartImSwitch`, `setSetupFileName`, `writeNewSetupFile` — these change
  or end the running instrument session.
- Writing to `~/ImSwitchConfig/` (setup JSONs) or deleting anything under the data path.

### Never do

- Never disable, bypass, or "work around" collision protection, endstop polarity, soft
  limits, or emergency-stop handling to make a move succeed. If a move is blocked, the block
  is the answer.
- Never issue a laser command at range maximum "to see if it works".
- Never flash firmware, reassign CAN IDs, or run OTA on hardware you were not explicitly
  asked to touch. A bricked board is a physical repair.
- Never put hardware-specific hacks into shared code paths (`DetectorManager`,
  `PositionerManager`, the streaming pipeline) — they belong in the device manager.
- Never commit or push unless asked.

---

## 1. Runtime model

openUC2/ImSwitch is a **hard fork** of upstream ImSwitch/ImSwitch. It runs **headless**: a
Python server exposing an HTTP API, plus a React single-page app served from that same server.
The upstream Qt desktop GUI is **not** maintained in this fork — do not add Qt code.

```
┌─────────────────────────────────────────────────────────────┐
│  React SPA  (frontend/, served at /imswitch/ui/index.html)  │
└───────────────┬───────────────────────┬─────────────────────┘
                │ HTTP /imswitch/api    │ Socket.IO /socket.io
┌───────────────▼───────────────────────▼─────────────────────┐
│  FastAPI server  imcontrol/controller/server/ImSwitchServer │
│    routes auto-generated from @APIExport methods            │
├─────────────────────────────────────────────────────────────┤
│  Controllers     imcontrol/controller/controllers/*.py      │
│    orchestration, business logic — this IS the API surface  │
├─────────────────────────────────────────────────────────────┤
│  Managers        imcontrol/model/managers/**                │
│    one per device class; hardware abstraction               │
├─────────────────────────────────────────────────────────────┤
│  Drivers / transports                                       │
│    uc2rest (USB serial) │ pymmcore │ vendor SDKs │ virtual  │
└─────────────────────────────────────────────────────────────┘
```

A **setup JSON** (`~/ImSwitchConfig/imcontrol_setups/*.json`) declares which managers get
instantiated and with what properties. Controllers are constructed only when their hardware
group exists in that file — so **the available API surface depends on the loaded setup**.
Always discover, never assume ([§3.3](#33-discovery)).

### Starting the server

```bash
python -m imswitch --http-port 8001
```

Use `python -m imswitch`, **not** `python main.py`. `main.py` calls `main(ssl=0)`, and `main()` parses
the command line only when it gets no arguments, so `python main.py --config-file X ...` silently
ignores every flag. It then starts the user's default setup from
`~/ImSwitchConfig/config/imcontrol_options.json` against real hardware. There is no `--headless` flag;
the server is always headless.

ImSwitch exits (code 1) before opening any hardware when its HTTP port is already in use: a second
instance next to a running one used to open the board's serial port anyway, fail to bind, and keep
talking to the board without an API. To restart, stop the Python process itself; `arch -x86_64 …`
or `uv run …` launchers can exit while their child keeps running.

Flags (`imswitch/__main__.py`):

| Flag | Meaning |
|---|---|
| `--config-file PATH` | Setup JSON to load |
| `--config-folder PATH` | Config root (default `~/ImSwitchConfig`) |
| `--data-folder PATH` | Where acquisitions are written |
| `--http-port N` | Default `8001` |
| `--no-ssl` | Serve plain HTTP (default is **HTTPS with a self-signed cert**) |
| `--scan-ext-data-folder` / `--ext-data-folder PATH` | Auto-select USB drives for storage |
| `--with-kernel` / `--jupyter-port N` | Embedded Jupyter kernel |

Hardware-free session for agents:

```bash
python -m imswitch --no-ssl --http-port 8001 --config-file ~/ImSwitchConfig/imcontrol_setups/example_virtual_microscope.json
```

Add `--config-folder` / `--data-folder` pointing at a scratch directory to keep a test session out of
the user's config. **Create both folders first**: a folder that does not exist is ignored without a
word, and the session then overwrites `~/ImSwitchConfig/config/imcontrol_options.json` (the user's
default setup). Startup writes `config/imcontrol_options.json`, `modules.json` and overview
registration files into the config folder.

---

## 2. Repository map

```
imswitch/
  __main__.py                  CLI entry, argparse, startup
  config.py                    global config object (get_config())
  imcommon/
    model/api.py               @APIExport / @UIExport decorators, generateAPI()
    framework/noqt.py          psygnal Signal → Socket.IO broadcast bridge
    model/dirtools.py          config/data path resolution
  imcontrol/
    controller/controllers/    ~60 controllers = the API surface
    controller/server/ImSwitchServer.py   FastAPI app, route generation
    model/managers/            device managers
      detectors/               cameras (Hik, Toupcam, Basler, PiCam, Virtual, MMCore, …)
      positioners/             stages (ESP32Stage, UC2CANOpen, MMCore, Virtual, …)
      lasers/ LEDs/ LEDMatrixs/ rotators/ galvoscanners/ rs232/
      pumps/ valves/           fluidics (setup blocks "pumps", "valves"); DigitalIOManager.py
                               names the board's lines (setup block "digitalIO")
    model/canbus/              UC2 CAN network + firmware (no ImSwitch imports; endpoints in
                               controllers/uc2config/can_network_api.py)
    model/aufgaben/            Aufgaben job format, tasks, validator, useq bridge (no ImSwitch
                               imports; plan in docs/AUFGABEN_ROADMAP.md); storage.py is the one
                               OME-Zarr/OME-TIFF writer for all of ImSwitch (save_image, NgffImage).
                               The deconvolution recipe and its HTTP worker are the package
                               uc2-deconvolution (github.com/openUC2/uc2-deconvolution)
    model/SetupInfo.py         setup-JSON schema (dataclasses)
    model/io/recording_service.py   SaveFormat / RecMode enums, writers
    _test/                     unit + api tests
  _data/user_defaults/imcontrol_setups/   bundled example setups
frontend/                      React SPA (CRA + craco)
docs/                          feature docs, protocol notes, RST reference
examples/                      MDA and client usage scripts
```

**Config and data live outside the repo**: `~/ImSwitchConfig/` (setups, presets) plus the
configured data folder. Editing a setup JSON changes the instrument, not the code.

---

## 3. The API surface

### 3.1 How a Python method becomes an HTTP endpoint

Any controller method decorated with `@APIExport()` is collected at startup
(`imcommon/model/api.py::generateAPI`) and registered as a FastAPI route
(`ImSwitchServer.createAPI`) at:

```
/imswitch/api/<ControllerModuleName>/<methodName>
```

where `<ControllerModuleName>` is the controller's **Python module filename**, e.g.
`PositionerController`.

```python
@APIExport(runOnUIThread=True)                      # → GET  /imswitch/api/Foo/bar
@APIExport(requestType="POST")                      # → POST /imswitch/api/Foo/bar
@APIExport(asyncExecution=True, requestType="POST") # → POST, awaited
```

Consequences an agent must internalise:

- **Most endpoints are GET, including ones that move hardware.** Do not assume GET is safe.
- Scalar parameters are **query parameters** on GET; pydantic models are **JSON bodies** on
  POST.
- Exported method names are **globally unique across all controllers** — `generateAPI` raises
  `NameError` on a collision. Before adding an endpoint, grep the whole controllers directory
  for the name.

### 3.2 Connecting

The default is **HTTPS on port 8001 with a bundled self-signed certificate**
(`imswitch/_data/ssl/`). Either start with `--no-ssl`, or disable verification client-side:

```python
import requests
BASE = "https://localhost:8001/imswitch/api"
r = requests.get(f"{BASE}/PositionerController/getPositionerPositions", verify=False)
r.raise_for_status()
print(r.json())
```

```bash
curl -sk "https://localhost:8001/imswitch/api/version"
```

There is **no authentication** and CORS is fully open. Treat any reachable ImSwitch server as
a live instrument; never expose one to an untrusted network.

### 3.3 Discovery

Never hardcode an endpoint list — enumerate it:

| Endpoint | Returns |
|---|---|
| `GET /imswitch/api/version` | Server version |
| `GET /imswitch/api/getAvailableControllers` | Controllers actually instantiated for this setup |
| `GET /imswitch/openapi.json` | Full OpenAPI schema: every route, parameter, type |
| `GET /imswitch/api/docs` | Swagger UI |
| `GET /imswitch/api/hostname` | Server hostname |
| `GET /imswitch/api/scanNetwork?timeout=0.4` | Other ImSwitch servers in this server's subnets (each cut to a /24, ports 80 and 8001, probed with `version`); ~2 s per subnet; the Connection page's "Scan" |
| `GET /imswitch/api/plugins` | Registered `@UIExport` frontend plugins |
| `GET /imswitch/api/UC2ConfigController/returnAvailableSetups` | Setup JSONs on disk |
| `GET /imswitch/api/UC2ConfigController/getCurrentSetupFilename` | Loaded setup |
| `GET /imswitch/api/UC2ConfigController/readSetupFile` | Full setup as JSON |

Recommended agent bootstrap: fetch `openapi.json`, cross-reference `getAvailableControllers`,
and work from the resulting schema. That is authoritative for the running instrument — this
document is a map, not a contract.

Then enumerate the devices: `getPositionerNames`, `getDetectorNames`, `getLaserNames`,
`getCurrentObjective`.

### 3.4 Live data: Socket.IO

The server mounts Socket.IO at `/socket.io`. `imcommon/framework/noqt.py` bridges internal
psygnal signals onto the wire:

- **`signal_msgpack`** — MessagePack `{"signal": <name>, "args": {...}}` for general
  controller signals (status changes, progress, `sigLog`).
- **`frame`** — camera frames, binary or JPEG, with MessagePack metadata. Flow-controlled:
  the client must send `frame_ack`.

For images, the simplest agent path is usually HTTP rather than Socket.IO:

- `GET /LiveViewController/mjpeg_stream?startStream=true` — MJPEG stream
- `GET /RecordingController/snapNumpyToFastAPI?detectorName=...` — single frame as image
- `GET /RecordingController/startSnap?returnPreview=true` — snap to disk + base64 preview

WebRTC is available via `webrtc_offer` / `webrtc_ice_candidate` for low-latency video.

---

## 4. Function reference

Paths below are relative to `/imswitch/api`. Signatures are abbreviated — check
`openapi.json` for exact parameters on your build. A controller only exists if the loaded
setup declares its hardware.

### 4.1 Stage and positioning — `PositionerController`

| Function | Notes |
|---|---|
| `getPositionerNames()` | List of configured positioners |
| `getPositionerPositions()` | `{name: {X: µm, Y: …, Z: …, A: …}}` — **call this first** |
| `movePositioner(positionerName, axis="X", dist, isAbsolute=False, isBlocking=False, speed=None)` | Distances in **µm** |
| `movePositionerXYZ(positionerName, x, y, z, a, isAbsolute, isBlocking, speed)` | Coordinated multi-axis move. With `isBlocking` the answer has `end`: `reached`, or why it did not arrive (`stopped`, `limit`, `replaced`, `error`) |
| `setPositioner(positionerName, axis, position)` | Sets the *reported* position; does not move |
| `setPositionerSpeed(positionerName, axis, speed)` | |
| `getPositionerMotorSteps()` | Smallest move per axis in µm (one motor step) |
| `setPositionerStepSize(positionerName, stepSize)` | |
| `stepPositionerUp/Down(positionerName, axis)` | One configured step |
| `movePositionerForever(positionerName, axis, speed, is_stop)` | Constant-velocity; **you must stop it** |
| `movePositionerForeverXYZA(...)` | Same, all axes |
| `stopAxis(positionerName, axis)` / `stopAllAxes(positionerName)` | Emergency stop for a move, a homing or a scan. 200 means that the axes stand; 409 `unreachable`: a motor board did not confirm it |
| `homeAxis(positionerName, axis, isBlocking, homeDirection, homeSpeed, …)` | **Ask first.** Drives to endstop. With `isBlocking` a homing that failed is a 409 |
| `getHomingStatus()` / `dismissHomingRecommendation()` | `homed` per axis is what its motor board says: homed since that board started |
| `startFrameHoming` / `cancelFrameHoming` / `getFrameHomingState` | Full-frame homing routine |
| `moveToSampleLoadingPosition(positionerName, speed, is_blocking)` | **Ask first** |
| `moveToTransportPosition` / `getTransportPosition` / `setTransportPosition` | **Ask first**. Motor positions (device frame), like the loading position; "save current" takes the motor positions |
| `setMotorsEnabled(positionerName, is_enabled)` / `enalbeMotors(enable, enableauto)` | Note the upstream typo in the second name |
| `getStageOffsetAxis` / `setStageOffsetAxis` / `resetStageOffsetAxis` | User-frame ↔ device-frame offset |
| `getStageTravelLimits()` | Per positioner and axis `{min, max, enabled}` in the user frame; moves outside an enabled range are refused (409, `sigStageLimit`) |
| `getDevicePositionAxis` / `getTruePositionerPositionWithoutOffset` | Raw device frame |
| `startStageScan(xstart, xstep, nx, ystart, ystep, ny, tsettle)` (POST) / `stopStageScan` | Firmware-timed raster in the user frame; without a start from where the stage is. One at a time |
| `startZStageSync` / `cancelZStageSync` / `getZStageSyncState` | |

**Coordinate frames.** ImSwitch reports positions in a *user frame* = device frame − stage
offset (`ESP32StageManager.getPosition`; an absolute move adds the offset back). `getPositionerPositions` gives the user frame; `getDevicePositionAxis` gives the raw
device frame. Absolute moves are interpreted in the user frame. If the two disagree,
investigate the offset before moving.

**The board refuses.** What a motion endpoint cannot do is a **409** with `{reason, message}`. Besides the
limits below, `reason` can be a word of the board: `busy` (a scan or an update runs), `limit` (an end switch
locks this direction), `unreachable` (the motor board does not answer), `estop` (the emergency stop is
pressed). Any other endpoint that asks the board returns **503** with the reason when the board refuses or
does not answer. Without stage, lasers and LEDs `getFirmwareUpdatePrompt()` says what is wrong and what helps.

**Boards whose firmware speaks an older protocol** than ImSwitch give no stage, laser or LED. The web app asks,
and `updateFirmwareToFit` flashes them from the firmware source, the master first, and restarts ImSwitch: ask
first, as before every flashing. Only with `uc2Config.autoUpdateFirmware: true` in the setup does ImSwitch start
that by itself, 20 s after its own start (`docs/FIRMWARE_VERSIONING.md`).

**Travel limits.** `min<ax>` / `max<ax>` / `limit<ax>enabled` (setup managerProperties, measured for X/Y by
the FRAME calibration step `travel`) are in the **device frame**, like the loading and the transport position. A move outside them returns **409** with the
reason and a `sigStageLimit` toast; a jog stops at the limit. Homing and the moves to the transport and the
loading position are not checked. A 409 is the answer — do not disable the limit to get past it.

**Z limit (lens protection).** There is one Z limit towards the sample. Every objective on the turret
may pass its stored focus by half its working distance and stays below the sample holder; the one that
would touch first sets the limit, whether it is in the beam or beside it (`model/stage_limits.py`,
`docs/LIMITS_AND_OBJECTIVE_MODEL.md`). It counts as soon as a focus is stored and the stage knows which
Z direction leads to the sample (`zTowardSample` in its managerProperties, measured by the FRAME
calibration or set on the Objective page). It follows the height and the tilt of the sample in place:
every autofocus that finds it, a scan's focus map and "The sample is in focus here" on the Objective page
are points of its surface, until the transport position or `clearObjectiveGuardSurface` says that another
sample is in. Asked before every move, for every interface; checked is the way, not only the target. A
move that brings a lens too close returns 409 `{reason: "objectiveGuard"}`: retract
(`ObjectiveController/retractObjective`) or stop and report. Never switch the protection off or add a
surface point to get a move through. The calibration's Z-direction question
(`getFrameCalibrationStatus` → `question`, answered with `answerFrameCalibrationQuestion(answer)`) is
for the operator who sees the objective: never answer it on their behalf.

**Manual moves during a run.** While an experiment, Aufgaben job, workflow, stage-map prescan, FRAME
calibration, focus-lock calibration, OPM scan, autofocus / find sample, frame homing, Z-stage sync or a DMD
print drives the stage, the HTTP move endpoints (`busy.MANUAL_MOTION`: moves, jogs, steps, homing, loading/transport position,
offsets, `StageMapController/gotoStagePosition`, `ObjectiveController/moveToObjective`) return **409**
`{reason: "busy"}` with a `sigStageLimit` toast. Stops, jog stops and reads stay open; a paused run or one
waiting for the user (FRAME "focus with the Z buttons") lets moves through. `getStageMotionLock()` says
whether and why. The run's own moves are in-process calls and pass. The gamepad, which goes to the board
and not through ImSwitch, is locked for the same time (`busy.lock_gamepad`); outside a run the board keeps
it off an axis as long as ImSwitch moves that axis.

### 4.2 Cameras and detectors — `SettingsController`

| Function | Notes |
|---|---|
| `getDetectorNames()` | |
| `getDetectorParameters()` / `getDetectorParameter(detectorName, parameterName)` | `bitDepth` = bits of the raw frames (from `previewMaxValue`; null if the camera does not say); `region` = `{frameStart, shape, fullShape}` (px) the camera reads out, null when it cannot be cropped |
| `getDetectorParameterTree(detectorName)` | Structured, typed parameter tree — best for agents |
| `setDetectorParameterValue(body)` (POST) | Typed setter |
| `setDetectorParameter(detectorName, parameterName, value)` | Generic setter |
| `setDetectorExposureTime(detectorName, exposureTime)` | |
| `setDetectorGain` / `setDetectorBlackLevel` | |
| `setDetectorBinning(detectorName, binning)` / `getDetectorSupportedBinnings` | |
| `setDetectorROI(detectorName, frameStart, shape)` | |
| `setDetectorMode(detectorName, isAuto)` / `setDetectorExposureOnce` | Auto-exposure control |
| `getDetectorTriggerTypes` / `getDetectorCurrentTriggerType` / `setDetectorTriggerType` | `Software`, hardware modes |
| `sendSoftwareTrigger()` | |
| `getCameraStatus(detectorName)` | Health / connection |
| `setWhiteBalance(mode, detectorName)` / `getWhiteBalance` / `setColourGains(redGain, blueGain)` | Colour cameras |
| `setDetectorPreviewMinValue` / `MaxValue` / `MinMaxValue` | Display range only, not acquisition |
| `getStreamParams` / `setStreamParams(compression, subsampling, throttle_ms)` (POST) | Preview stream tuning |

Backends live in `model/managers/detectors/`: `HikCamManager`, `ToupCamManager`,
`BaslerManager`, `TucsenCamManager`, `GXPIPYManager` (Daheng), `PCOManager`,
`PhotometricsManager`, `AndorCamManager`, `Picamera2Manager`, `OpenCVCamManager`,
`MMCoreDetectorManager` (Micro-Manager), `VirtualCameraManager`.

### 4.3 Illumination — `LaserController`, `LEDController`, `LEDMatrixController`

`LaserController` covers lasers **and** simple LEDs — anything with a scalar intensity:

- `getLaserNames()`, `getLaserValueRanges(laserName)` — **always read the range first**
- `getLaserValue` / `setLaserValue(laserName, value)`
- `getLaserActive` / `setLaserActive(laserName, active)`
- `setLaserChannelIndex` / `getLaserChannelIndex`
- `sigUpdateLaserPower {name: {power, enabled}}` announces every change within half a second, whoever
  made it (runs, jobs, other clients), and all lights every 10 s

`LEDController` covers the simple `LEDs` block: `getLEDNames`, `getLEDValueRange(ledName)`,
`setLEDValue(ledName, value)`, `setLEDActive(ledName, active)`.

`LEDMatrixController` drives the LED matrices of the `LEDMatrixs` block: the UC2 8×8 RGB matrix
(the lamp) and other LED boards on the CAN bus, named by `managerProperties.ledNodeId`, such as the
light strip of the overview camera (node 31, `docs/OVERVIEW_CAMERA.md` §5.8):

- `getLEDMatrices()` — `[{name, nLedsX, nLedsY, isStrip, rgb}]`. All endpoints below take
  `ledMatrixName`; without it they mean the lamp, the first matrix that is no strip (one row).
  503: the board at its own node did not confirm
- `setAllLEDOn` / `setAllLEDOff` / `setAllLED(state, intensity, intensity_r/g/b)`
- `setLED(LEDid, state)`, `setIntensity(intensity)`
- `setRing(ringRadius, intensity, r, g, b)`, `setCircle(...)` — darkfield / oblique
- `setHalves(intensity, direction, r, g, b)` — DPC half-field illumination
- `setStatus(status)` — status indicator, not sample illumination

### 4.4 Live view and streaming — `LiveViewController`

- `startLiveView(detectorName, protocol="jpeg", params, force)` (POST) — protocols: `jpeg`,
  binary, WebRTC
- `stopLiveView(detectorName, stopCamera=True)`
- `getLiveViewActive()`, `getActiveStreams()`, `getStreamStatus()`,
  `getCurrentStreamProtocol()`
- `setStreamParameters(protocol, params)` (POST) / `getStreamParameters`
- `setDetectorStreamParameters(detectorName, params)` (POST) — kept per camera over a restart
  (`liveview_streams.json` in the config folder). Levels of the 8-bit streams in camera counts
  (`auto_contrast`, `window_low`, `window_high`), detail window at full resolution (`crop_size` px, `crop_x`,
  `crop_y` as fractions), `subsampling_factor` 0 = automatic, about 800 px. Changes the picture only,
  not the camera or recordings (`docs/LIVE_VIEW.md`)
- `getStreamDiagnostics(detectorName)` — FPS, drops, backpressure
- `getCameraHealth()` — per camera `placeholder` (the real camera did not open; a simulated one
  stands in and its images are fake) and `stalled` (the live stream gets no new frames, e.g.
  unplugged). Recordings, saved snaps, experiments, stage map, FRAME calibration and jobs that take
  frames refuse to start (409) while an acquisition camera is a placeholder; restarting ImSwitch
  re-opens the cameras
- `mjpeg_stream(startStream=True, detectorName)` — plain MJPEG over HTTP
- `getLiveViewPresets` / `setLiveViewPresets(body{presets})` (POST) — the instrument's saved
  live-view presets (objective, exposure, gain, stream settings), shared by all browsers
- `getLongExposureInfo` / `stopLiveViewForLongExposure` — live view must yield for exposures
  longer than the stream period
- `webrtc_offer(request)` (POST) / `webrtc_ice_candidate`

### 4.5 Snap and record — `RecordingController`

`SaveFormat` (`model/io/recording_service.py`): `TIFF=1`, `ZARR=3`, `MP4=4`, `PNG=5`,
`JPG=6`, `OME_TIFF=7`, `OME_ZARR=8`, `STITCHED_TIFF=9`.

- `startSnap(fileName, saveFormat=1, returnPreview=True, previewMaxSize=1024)` — async job;
  poll `getSnapStatus(jobId)`, abort with `cancelSnap(jobId)`. Snaps write OME-TIFF (1, 7),
  OME-Zarr (3, 8) through `storage.py`, PNG or JPG; any other format, or a write that fails,
  ends the job as `error` with the reason
- `snapImageToPath(fileName, saveFormat, …)` — snap straight to disk
- `snapImage(output=False, toList=True)` — return pixels in the response
- `snapNumpyToFastAPI(detectorName, resizeFactor)` — single frame as an image response
- `startRecording(mSaveFormat=1, fileName)` / `stopRecording()` — TIFF and ZARR take every frame
  the camera delivers at its full rate (`model/io/burst.py`, `BurstRecorder`: a tap in the camera
  SDK's callback for HIK, Toupcam, Tucsen); a start that fails answers 500 with the reason, a
  second recording of the same camera is refused
- `isRecording()`, `getRecordingStatus()`, `getRecordingDuration()`,
  `getRecordingFrameCount()`; `getRecordingStatus().cameras`: per camera frames, fps and lost
  frames (`lostCamera`, `lostDisk`). Lost frames are counted, never hidden
- A scan region's stitched canvas (OME-Zarr / OME-TIFF) is kept while its uncompressed size fits in
  half the free disk space, or under `IMSWITCH_MAX_CANVAS_GIB` where set; else single TIFFs only
  (`ome_writer.canvas_budget_bytes`)

### 4.6 Focus — `AutofocusController`, `FocusLockController`

Software autofocus (`AutofocusController`), all Z ranges in µm:

- `autoFocus(rangez=100, resolutionz=10, defocusz=0, tSettle=0.1, nGauss=0, nCropsize=2048,
  focusAlgorithm="LAPE", twoStage=False, …)` — sweep + metric
- `autoFocusFast(sweep_range=150.0, speed, axis, focusAlgorithm, …)` — continuous sweep
- `autoFocusHillClimbing(initial_step=20.0, min_step=1.0, step_reduction=0.5,
  max_iterations=50, …)`
- `stopAutofocus()`, `getAutofocusStatus()`
- `findSample(zMin, zMax, step, tSettle, illumination, intensity)` (POST) — coarse search for
  a slide whose focus is unknown (`model/find_sample.py`): Z up from `zMin`, never above
  `zMax`, then a fine pass at the three sharpest peaks; it stops at the strongest. Without a
  clear peak Z returns to where it started. The defaults come from the objective in the beam,
  40 steps below its stored focus and 20 above (+Z is towards the slide on the FRAME), inside
  the travel limits. `getFindSampleDefaults()` shows the window and moves nothing.
  Progress and result are in `getAutofocusStatus().findSample`; stop it with `stopAutofocus`.
  **Ask first** on hardware: it is a Z sweep
- `startLiveMonitoring(period, method, nCropsize)` / `stopLiveMonitoring` /
  `setLiveMonitoringParameters` / `getLiveMonitoringStatus` — continuous focus-metric readout

Hardware focus lock (`FocusLockController`, astigmatism/reflection based):

- `startFocusMeasurement` / `stopFocusMeasurement`, `enableFocusLock(enable)`,
  `isFocusLocked()`, `unlockFocus()`, `toggleFocus(toLock)`
- `getFocusLockState()`, `getCurrentFocusValue()`
- `getFocusLockParams` / `setFocusLockParams`, `getPIParameters` / `setPIParameters(kp, ki)`
- `runFocusCalibrationDynamic(scan_range_um, num_steps, settle_time, …)` /
  `stopFocusCalibration` / `getCalibrationStatus` / `getCalibrationResults` — the calibration
  moves Z; it is refused while an experiment, job, recording or stage-map scan runs
- A step is at most `safety_move_limit` µm (`getPIControllerParams`) and asks the stage's limits like
  every move; one that is refused ends the lock. **Do not raise the limit to make the lock converge.**
- `returnLastImage` / `returnLastCroppedImage` — the spot image, for diagnosing a bad lock

### 4.7 Objectives — `ObjectiveController`

- `getCurrentObjective()`, `getstatus()`, `isSlotConfigured(slot)`
- `moveToObjective(slot, skipZ=False)` — **ask first**; the turret sweeps across the sample.
  Without skipZ it moves Z by the difference of the stored foci (`z0`/`z1`): measure both on
  the same spot first, a stale difference drives the high magnification into the slide. The
  turret keeps each objective's camera exposure and gain (`exposureMs`/`gain` of its record,
  `getstatus` → `availableObjectiveExposures`) and sets them on arrival. Turret and Z go in one
  blocking `ZA` move where the stage has it (ESP32 stage), else Z then A; a refused Z still
  switches the turret and shows in `getstatus` → `lastFocusError`. `saveCurrentZPosition(slot)`
  stores the current Z as that objective's focus (Live View: "Store focus")
- `calibrateObjective(homeDirection, homePolarity)` — **ask first**. ImSwitch does the same by itself at its start
  when the turret was not homed since its motor board started (power, reset, flash): it homes Z, homes
  the turret and turns it to slot 0. So **ask first** before such a start as well
- `setObjectiveParameters(objectiveSlot, pixelsize, objectiveName, NA, magnification, …)`; for the
  Z limit `workingDistance` (mm) and `noseDiameter` (mm). When the pixel size of a lens was measured:
  `getstatus` → `availableObjectiveCalibrated` (None: typed in, or not known)
- Lens protection: `getObjectiveGuard()` (state, the Z limit here and the distance to it),
  `getObjectiveGuardMap(slot, nx, ny)`, `getObjectiveLibrary()`, `readLensTags()` (POST; which lenses the
  observation camera sees by their stickers, stores nothing); **ask first**:
  `setObjectiveGuardEnabled(enabled)`, `setObjectiveGuardSettings`, `addObjectiveGuardPoint`,
  `clearObjectiveGuardSurface`, `teachHolderEdge(edge)`, `setHolderModel`, `clearHolderModel`.
  `stepStoredFocus(distance)` (moves the lens **and its limit** up to 100 µm towards the sample: only
  with somebody watching). `retractObjective()` only moves Z away from the sample
- `setPositions(x0, x1, z0, z1, isBlocking)`, `setObjectivePosition(slot, position)`,
  `saveCurrentZPosition(slot)`, `setMoveSpeed(speed)`

Objective slots carry the **pixel size**, which every downstream stitching and coordinate
calculation depends on. Changing an objective without updating its pixel size silently
corrupts scan geometry. See `docs/OBJECTIVE_INDEXING_CONVENTION.md`.

### 4.8 Experiments and multi-dimensional acquisition — `ExperimentController`

The main high-level acquisition entry point. Models are in
`controller/controllers/experiment_controller/models.py`.

Capabilities and setup:

- `getHardwareParameters()` — `ExperimentWorkflowParams`: illumination sources, ranges,
  synthetic LED-matrix channels. **Start here**; it tells you what an experiment may request.
- `getDetectorPixelSize()`, `getLabwareList()`, `getLabwareDefinition(load_name, offset_x_um,
  offset_y_um)` — Opentrons-style labware (wells in the labware's own frame, y towards row A)
- `selectWellsByPattern(request)` / `applyWellSelectionToExperiment(request)`
- Plates on the stage (`docs/WELL_PLATES.md`, `model/labware/placement.py`): a plate type's
  placement = stage µm of its first well + the plate's angle (stage = a1 + R(angle) @ (x − x_A1,
  y_A1 − y), rows along +Y at 0°). `getPlateLayout(load_name)` — wells in stage µm where it puts
  them; `setPlatePlacement(request{load_name, wells: {A1: [x, y]}, rim_well, rim_points})` (POST) —
  measured from centred wells (one: position, keeps the angle; two far apart: also the angle) or
  three rim points; `getPlatePlacement`, `resetPlatePlacement`, `getPlateWells(load_name, wells)`
  ("A1, B2:D5, C, 12, all" → stage µm). Saved in the setup (`experiment.platePlacements`), shared
  with SiLA. `getPlateMapRotation` / `setPlateMapRotation(degrees)` (0 or 180): the plate map turned
  round for a stage whose origin is at the front right (FRAME); unmeasured plates lie that way.
  All of these move nothing

Running:

- `startWellplateExperiment(mExperiment: Experiment)` — the primary call. Answers
  `{"status": "running", "mode": "normal" | "performance", "note"}`; `note` says why a run with
  `performanceMode` runs in normal mode after all. With `performanceStrobe` too the stage does not
  stop and a flash takes each picture: one light, `docs/SLIDE_SCANNER.md`. `Experiment` =
  `{name, parameterValue: {illumination, illuIntensities, timeLapsePeriod, numberOfImages,
  autoFocus, …}, pointList: [{name, x, y, z, iX, iY, wellId, …}], scanAreas?, scanMetadata?,
  focusMap?, timepoints}`
- Period 0 (`timeLapsePeriod: 0`) at one position, one plane and one channel is a burst: every
  camera frame in one file, the light on meanwhile (`docs/STORM_INLOOP_ANALYSIS.md`).
  `parameterValue.burstStop`: `frames` (`numberOfImages`), `duration` (`burstDurationS`) or `manual`
  (until `stopExperiment`); the last two are refused for any other run. It cannot be paused.
  `getExperimentStatus().burst`: frames, fps, lost frames
- `getExperimentStatus()` (`running` with `phase: "preparing"` while the focus map and the
  shading reference are measured), `pauseWorkflow()`, `resumeExperiment()` (in performance mode the
  stage waits before its next field, lights off; a burst refuses), `stopExperiment()`,
  `forceStopExperiment()`; signal `sigExperimentTileAcquired` {x, y, w, h (stage µm), t, run}
  once per taken tile
- Each scan area's stitched image (OME-TIFF export, pyramid, OMERO) is written in the background
  while the next area is imaged (`model/io/background_finalizer.py`), after the area's queued
  frames; the run's last step waits for it. Imaging waits instead of losing data: at most two
  areas in the writer, and before each frame while free RAM would drop below the reserve
  (`IMSWITCH_MIN_FREE_RAM_MB`, default 20 % of the RAM, 400 MB to 2 GB) and the writer still has
  work. `getExperimentStatus().writer`: frames queued, stitched images pending, the waits
- `homeAllAxes()` — **ask first**
- `startFastStageScanAcquisition(xstart, xstep, nx, ystart, ystep, ny, zstart, …)` /
  `stopFastStageScanAcquisition` — performance mode without an experiment: the stage controller
  moves, switches the light and triggers the camera on its own (`docs/SLIDE_SCANNER.md`). A start
  that is left out is where the stage stands. Returns the path of the OME-Zarr at once;
  `getExperimentStatus` tells when it is over
- `getLastScanAsOMEZARR()`; `getExperimentRuns(limit)` — recent runs with their images (paths
  below the data folder), tile count, flat-field and timing
- Flat-field (shading) reference (`model/flatfield.py`, `docs/SLIDE_SCANNER.md`):
  `captureFlatField(request{x, y, frames, spacingUm, illumination, intensity, …})` (POST) —
  **moves the stage** on a small grid on blank glass and switches the light on;
  `getFlatFieldStatus`, `deleteFlatField(key)`. A run with `parameterValue.flatField` divides the
  stitched image (not the individual tiles) by the reference of its objective and light, or by
  a fresh one taken at `flatFieldX/Y` first; the reference goes into the run folder
- `parameterValue.speed = 0` uses the setup's `experiment.scanSpeedXY` (the stage's tested
  speed, stage units; 20000 without it); `parameterValue.ome_pyramid = true` adds the 2x/4x/8x
  levels to the stitched canvas (off by default: the long last step of a large scan); a `None` entry in
  `exposureTimes`/`gains` keeps the camera's value
- `getZLiftLeveling(group_id, liftSpacingMm=178, adjustPitchUm=500)` — the focus map's tilt as the
  height difference of the FRAME's two Z lifts (`model/z_leveling.py`); moves nothing. Above 50 µm:
  `startZStageSync`, then measure again

useq-schema MDA:

- `get_mda_capabilities()`, `get_mda_sequence_info(request)`,
  `start_mda_experiment(request: MDASequenceRequest)`, `run_native_mda_sequence(sequence_dict)`,
  `stop_native_mda_sequence()`
- Examples in `examples/mda_demo.py`, `examples/native_useq_mda_example.py`; docs in
  `docs/REST_API_MDA.md`, `docs/NATIVE_USEQ_MDA.md`

Focus maps (tilt/curvature compensation over a large scan):

- `computeFocusMap(focusMapConfig, group_id)`, `measureFocusMapFromPoints`,
  `computeFocusMapFromPoints(request)`
- `getFocusMap(group_id)`, `getFocusMapPreview(group_id, resolution)`, `clearFocusMap`,
  `interruptFocusMap`, `saveFocusMaps(path)`, `loadFocusMaps(path)`

Overview camera and stitching (the tray overview itself is in SlideScannerController):

- `snapOverviewImage()`: one overview frame, lights untouched
- `getOverviewOverlayData(camera_name, layout_name)`: the tray overview's slides for the plate map
- `runAshlarStitching(pixelSize, maximumShift, alignChannel, experimentDir)` /
  `stopAshlarStitching`

OMERO export: `getOMEROConfig` / `setOMEROConfig` / `isOMEROEnabled` /
`getOMEROConnectionParams` / `getOMEWriterConfig`.

### 4.9 Jobs, workflows and stage maps — `AufgabenController`, `WorkflowController`, `StageMapController`

`AufgabenController` — composable acquisition jobs (loops over positions, wells, regions and
tiles, conditions, variables, capture incl. LED-matrix ring/DPC channels, autofocus and focus maps,
prescan and firmware stage scans, digital I/O, temperature; plan and format in
`docs/AUFGABEN_ROADMAP.md`). Output is standard OME-Zarr (NGFF 0.4) and OME-TIFF in
`<data>/Aufgaben/<timestamp>_<job>/`, optionally with stitched images per position:

- `getAufgabenCatalog()` — control nodes and tasks this setup supports, with JSON schemas
- `validateAufgabenJob(job)` (POST) — errors, warnings, ask-first steps, motion/light summary
- `startAufgabenJob(request{job, parameters, confirmed})` (POST) — refused while anything else
  drives the microscope; homing/objective steps need `confirmed`. **Ask first** on hardware.
- `getAufgabenStatus()`, `pauseAufgabenJob`, `resumeAufgabenJob`, `finishAufgabenJob`,
  `abortAufgabenJob(force)`, `answerAufgabenQuestion(answer)`; `getAufgabenTimeline(since)` —
  step start/end marks `[t_s, node, 1|0]` of the current or last run (poll with `since=next`)
- `listAufgabenJobs`, `getAufgabenJob(name)`, `saveAufgabenJob(job)` (POST),
  `deleteAufgabenJob(name)`, `listAufgabenRuns(limit)`, `getAufgabenJobSchema()`
- `importAufgabenUseq(sequence)` / `exportAufgabenUseq(job)` (POST) — useq-schema bridge
- Macros: a saved job with `metadata.macro: true` (the "Macro button in Live View" switch) is a
  button in the Live View sidebar. `listAufgabenMacros()` returns name, title, description and
  parameters; `runAufgabenMacro(request{name, parameters, confirmed})` (POST) starts one with the
  same refusals as `startAufgabenJob`. `listAufgabenMacroTemplates()` lists the bundled example
  macros (autofocus, shutter, bead PSF stack, pump volume, pump on/off) that the Live View "From template" button copies under a new name. A macro leaves the light as its steps leave it (all off
  only when it is stopped or fails) and gets a run folder only when it takes frames. Any job
  switches the camera to software trigger only when it takes frames. `AufgabenController` is
  loaded on every setup, listed in `availableWidgets` or not. **Ask first** before running a
  macro on hardware, as for any job. From Python, imswitchclient's `aufgabenManager` wraps all
  of this: `client.aufgabenManager.macros.<name>(**values)` checks the values against the
  macro's parameters, runs it and waits; `describeTask(id)` lists a task's parameters. In the
  UI, the copy icon in Aufgaben > Library and "cURL / Python" in a macro's parameter popover
  show the call.
- Frontend: the "Aufgaben" app (`frontend/src/components/aufgaben/`) edits, validates, starts and
  follows jobs; `sigAufgabenEvent` carries state, step, log, question and task-progress events.
- Peripherals for jobs: the `pumps`, `valves` and `digitalIO` setup blocks (managers in
  `model/managers/pumps|valves/`, `DigitalIOManager.py`). Pumps and valves drive a laser channel
  (PWM) or a positioner axis; those laser channels are not light sources for jobs. A pump can also
  sit on its own USB board: `DCMotorPumpManager` drives the openUC2 XIAO microscopy board (DC motor,
  firmware from 2026-12-08), a second `ESP32Manager` in `rs232devices`. With two UC2 boards on USB
  pin both, the pump board with `deviceID` (USB serial number) and the stage controller with
  `requireMaster: true`: motor A is the pump on one and the objective turret on the other.
  `FRAME_6_ANDORSERVER.json` is the example. A run that is stopped or fails stops the pumps it
  started; `stopPumps()` stops all of them at any time, also during an experiment. `send_serial`
  talks to plain `RS232Manager` devices and is ask-first. The virtual setup has a pump and a valve.
- Analysis steps (`measure_intensity`, `count_objects`, `focus_metric`, `detect_background`,
  `points_from_mask`, `regions_from_overview`) read an earlier step's image and return
  `result.<id>.*`; positions and regions come back in stage µm. `python_script` and
  `external_process` exist only when the setup sets `"aufgaben": {"allowScripts": true}` and are
  ask-first.
- `getAufgabenWellPlate(load_name, wells, offset_x_um, offset_y_um)` — a useq well-plate plan
  for a job's `well_plate` resource: typed wells ("A1:P24, C, 12, all"), A1 and rotation from the
  plate placement (§4.8). Jobs read plate plans in the plate map's frame (rows along +Y; useq
  itself runs them along −Y, `model/aufgaben/plates.py`): the resource's `placement` `stage`
  (default) takes the wells from the placement when the job runs, `plan` from the plan's A1 and
  rotation

`WorkflowController` — generic step-based execution engine:

- `uploadWorkflow(definition)`, `start_workflow_api(request)`
- `pause_workflow` / `resume_workflow` / `stop_workflow` / `force_stop_workflow` /
  `workflow_status`, `getWorkflowStatus` / `setWorkflowStatus`
- `computeOptimalScanStepSize2(overlap=0.75)` — derives step size from FOV and overlap; use
  it instead of guessing

`StageMapController` — live low-magnification map built while you move:

- `startStageMap` / `stopStageMap` / `clearStageMap`, `snapStageMapTile`
- `getStageMapParams` / `setStageMapParams`, `getStageMapStatus`, `setStageMapChannel`
- `getStageMapTiles(fromId, includePreviews)`, `gotoStagePosition(x, y, isAbsolute,
  isBlocking, speed)` (speed 0 = `moveSpeed`, 20000), `saveStitchedOmeTiff(filename)`
- `startPrescan(minX, maxX, minY, maxY, dy, speedX, objectiveSlot, …, illumination,
  intensity)` (POST) / `stopPrescan` — fast low-resolution serpentine sweep; switches to
  `objectiveSlot` and lights `illumination` for it, then puts objective, light and XYZ back;
  refused, like `startStageMap`, while an experiment, job, recording or
  calibration runs (`controller/busy.py`). A live map left running is stopped
  (`stoppedLiveMap`); `startWellplateExperiment` and `findSample` stop it too
  (`busy.stop_live_map`). Colour cameras give colour strips. Placing a line runs on a worker while
  the stage drives the next; each line logs "to line, sweep, then" times
- While a scan runs, each tile is painted at 10 µm/px into a capped mosaic (`model/scan_mosaic.py`);
  `sigScanPictureUpdated {rev, bbox}` (at most every 3 s) tells the plate map to fetch
  `getScanPicture(maxSize)` (one JPEG, extent in the `X-Scan-Bbox` header) / `getScanPictureInfo`.
  A new prescan or `clearStageMap` clears it
- The overview camera's light (`SlideScannerController`): `setOverviewLight(light{name, value})`
  (POST) saves a laser/LED channel or LED matrix as `experiment.overviewLight` and switches nothing.
  `snapOverviewCamera`, `captureTrayOverview` and `calibrateOverviewWithStage` then switch it on and
  all other lights off while they take pictures, and put all back (`controller/lights.py`,
  `only_light`)
- `detectTissue(request{slides, overlap, odThreshold, rejectInk, …})` (POST) — tissue on the
  prescanned slides (`model/tissue_detection.py`): per slide regions (outlines, tiles, focus
  points, `scanPolygon`, stage µm), pen ink (colour only) and a clear-glass spot; moves
  nothing. The WellPlate "Detect tissue" button turns regions into freehand scan areas
  (`docs/SLIDE_SCANNER.md`)

### 4.10 Metadata, storage and files

`MetadataController` — the metadata hub feeding OME-TIFF/OME-Zarr writers:

- `getMetadataSnapshot(flat, category)`, `getMetadataCategories`, `getMetadataJSON`
- `getDetectorContext(detectorName)`, `getAllDetectorContexts`,
  `getFrameEvents(detectorName, maxEvents)`, `getLatestFrameEvent`
- `getInstrumentInfo`, `getOMEInstrument`, `getInstrumentComponents`, `getInstrumentFilters`
- `setTubeLens(focalLengthMm, magnification)`, `setFirmwareVersion`,
  `loadUC2OptiKitConfig(configPath)`
- `listActiveSessions(basePath, limit)`, `getSessionMetadata(sessionId)`,
  `getZarrStoreUrl(sessionPath)`, `getCurrentSessionInfo`

`StorageController`:

- `get_storage_status()`, `list_external_drives()`, `set_active_path(path, persist)`,
  `get_config_paths()`, `update_config_paths(config_path, data_path, persist)`

- Copies of recordings to a NAS (mounted folder or WebDAV) or Dropbox (`model/upload.py`,
  `docs/storage_management.md`): `getUploadTargets` (without secrets), `setUploadTarget` (POST),
  `deleteUploadTarget(name)`, `getDropboxLink(app_key)`, `startUpload({target, paths})` (POST, paths below the
  data folder), `getUploadStatus`, `cancelUpload` (POST). **Ask first** before starting an upload: it sends
  data out of the house. Pauses while an acquisition runs; deletes nothing

File manager (plain FastAPI routes, not `@APIExport`) under `/imswitch/api/FileManager/…`:
list (`?path&offset&limit`: one folder level, newest first, one page; the folder's entry count in
the `X-Total-Count` header; a `*.zarr` store is one entry), `datasets` (OME-Zarr stores and
OME-TIFF files, for the viewer), `folder` (POST), `upload`, `download/{path}` (a folder as one ZIP that is made while it is
sent), `files?path=` (every file below a folder, with size), rename, copy/move,
delete, `tiffzarr/{file}/{key}` (a TIFF read as a Zarr v2 store, one tile per chunk; the OME-Zarr
viewer opens OME-TIFF through it). `/imswitch/data/…` serves the data folder as it is now, also
after `set_active_path`.

`ProcessingController` — 3D deconvolution of stored stacks (`docs/DECONVOLUTION.md`; loaded on
every setup). The recipe is the package `uc2-deconvolution` (`uc2deconvolution.recipe`, its own
repo, git-pinned in `pyproject.toml`); large stacks go to a processing worker
(`uc2deconvolution.worker`, image `ghcr.io/openuc2/uc2-deconvolution`) that the Pi sends planes to.
The worker URL is the setup's `processing.workerUrl`, else `IMSWITCH_PROCESSING_WORKER_URL`, which
os-rpi's `processing-worker` feature sets for the worker it runs beside ImSwitch. Methods: `map`,
`rl`, `lbfgs`, `admm` (`getProcessingDefaults` returns the noise models and penalties each takes),
and `deepblur` (`uc2deconvolution.deepblur`: blind 2D deconvolution by trained networks, plane by
plane, no optics; parameters `{method, operator: constant | tiled, stride}`; needs PyTorch, so it
runs on a worker with `uc2-deconvolution[deepblur]`, else 409; result `<source>_deepblur.ome.zarr`):

- `getProcessingDefaults(path, image)` — recipe defaults and limits, optics per channel (µm; NA
  from the dataset or the current objective, emission from the channel name) and their origin
- `previewProcessing(request)` (POST) — a crop deconvolved on the Pi, before/after (xy, xz) as
  base64 float32; refused (409) while the microscope acquires, and when the run would need more
  than 75 % of the memory free (`recipe.memory_bytes`). Parameters: `method` map | rl,
  `loss` poisson | anscombe | gauss, `penalty` good | hessian, `regularization`, `iterations`
- `startProcessingJob(request)` (POST) — every volume of an image on the registered worker, or
  on the Pi up to 10 M voxels per volume and within the same memory check; writes `<source>_deconvolved.ome.zarr` with
  `recipe.json` next to the source. `getProcessingStatus`, `cancelProcessingJob`
- `getProcessingWorker` / `setProcessingWorker(url)` — the worker URL, saved in the setup file as
  `processing.workerUrl`
- `previewProcessingPSF(request{optics, planes})` (POST) — the PSF of `optics.psf_model` (scalar,
  vectorial, gaussian, measured with `psf_path`): xy and xz as base64 float32, FWHM and the FWHM the
  optics lead one to expect (µm)
- `distillProcessingPSF(request{path, image, t, c, window_um})` (POST) — averages the beads of a
  bead stack into `<stack>_psf.ome.zarr` (the stack's voxels and objective); bead counts and the view

Every OME-TIFF and OME-Zarr `storage.py` writes records the objective it was taken with (OME
Instrument / Objective linked from the Image; zarr `acquisition` keys `objective_name`,
`objective_na`, `objective_magnification`, `objective_immersion`), from `ObjectiveController`
unless the writer passes another (`ImageSpec.objective`, `save_image(objective=)`; `{}` for none).
Immersion comes from the setup's `objective.immersions` (OME names) or is guessed from the NA.

Logs: `/imswitch/api/LogController/listLogFiles`, `…/downloadLogFile?filename=…`.

### 4.11 Board, firmware and OTA — `UC2ConfigController`

The largest controller (~80 endpoints). **Read-only calls are fine; everything that writes to
the board needs confirmation.**

Safe to read:

- `uc2_board_is_connected(strict)`, `getFirmwareInfo()`, `getBusStatus()`,
  `getMicroscopeStandName()`, `getBoardTemperature()`, `getFanState()`, `getGpioStatus()`
- `listSerialPorts()`, `get_canbus_devices(timeout)`, `scan_canbus(timeout, probe_range)`
- `getMotorSettings()`, `getMotorSettingsForAxis(axis)`, `getTMCSettingsForAxis(axis)`
- `getCollisionState()`, `getJoystickDirection()`, `getPtzStatus()`, `getPtzMapping()`,
  `listPtzActions()`
- `getDataPath()`, `isImSwitchRunning()`, `getOTAStatus`, `getOTADeviceMapping`,
  `listAvailableFirmware`, `listAllFirmwareFiles`, `getUSBFlashStatus`
- `checkFirmwareUpdates(timeout, probe_range)` — installed vs server firmware version per
  board (reads `<server>/version.json`; runs a CAN scan on a master). See
  `docs/FIRMWARE_VERSIONING.md`.
- `getOTAFirmwareServer()` — the firmware source: local server URL or a GitHub release;
  `listFirmwareReleases(repo, limit)` — GitHub releases of the firmware repo with their image count
- `getRecommendedFirmware(port)` — the server image that fits a board, from its `/state_get`
  identity. Empty port = ImSwitch's own board over the open link; another port is opened and
  may reset that board.
- `getFirmwareUpdateStatus`, `getFirmwareUpdatePrompt`, `getFirmwareCheckOnConnect`
- `getPalletUpgradeStatus()` — systemd state + terminal output of the OS pallet upgrade, and the
  host's pallet versions (`versioning`: current, pending, stored upgrade query);
  `listPalletVersions()` — branches and tags of github.com/openUC2/os-rpi (GitHub API)

Confirm before calling:

- Motor tuning: `setMotorSettings`, `setMotorSettingsForAxis(axis, settings)`,
  `setTMCSettingsForAxis`, `setGlobalMotorSettings`, `applyMotorSettingsToDevice`
- Safety: `setCollisionThreshold`, `setCollisionSensitivity`, `setCollisionReference`,
  `calibrateCollisionReference`, `setCollisionMode`, `armCollisionProtection`,
  `resetCollisionAlarm`, `confirmSafeHoming`, `setBusPower`, `rezeroCollisionSensor`,
  `setCollisionProtectionOnStart(enabled)` (arms the auto-stop at every start; setup
  `uc2Config.collisionAutoStopOnStart`, off by default). Arming also arms the CAN master's own
  stop (`/gpio_act {"autostop":1}`: the master cuts bus power on a trip by itself; events then
  carry `"stopped":1`). The collision sensor (GPIO board, CAN
  node 60): AUTO trips when the deviation passes 6σ kept between threshold/2 and threshold, for
  `sensitivity` readings; MANUAL at threshold from a fixed reference
- `getCollisionTrace(since)` — the sensor over time for the live graph (reads it at 5 Hz only
  while called, stops 10 s after the last call) plus the status with the crash state
- Contact probe (**ask first**: it drives the objective into contact on purpose, cap on):
  `startCollisionProbe(request{axis, direction, stepUm, maxTravelUm, pushUm, …})` (POST),
  `getCollisionProbeStatus`, `stopCollisionProbe` (`model/collision_probe.py`); steps towards the
  boundary until the sensor deviates, pushes `pushUm`, always moves back; recommends the threshold
- Encoder axes: `getAxisEncoderStatus(axis)`, `getAxisEncoderEvents()` (reads);
  `setAxisEncoderMode(axis, mode)` (0 OPEN_LOOP, 1 MONITOR, 2 CORRECT, 3 SERVO; 2 and 3 move the
  axis on their own: **ask first**), `resetAxisEncoder(axis, policy)`, `calibrateAxisEncoder(axis)`
  (**moves the axis**). CAN node per axis A=10, X=11, Y=12, Z=13 or `uc2Config.axisNodes`
- Transport: `reconnect(port, baudrate)`, `setSerialConfig(port, baudrate, persist)` (`port="auto"`
  searches all ports, now and at every start; a port in the setup that this computer does not have is
  searched for as well),
  `writeSerial(payload)` (one JSON command, returns the board's reply, also a refusal), `probeDeviceState`
- Triggers/GPIO: `setDigitalOut`, `setTrigger(...)`, `sendTrigger`, `resetTriggerTable`, `getDigitalIn`
- Lifecycle: `espRestart`, `restartCANDevice`, `stopImSwitch`, `restartImSwitch`,
  `powerOffHost(reboot)` (POST; stops motors, lights off, then logind power-off/reboot on the host),
  `moveToSampleMountingPosition`
- **OS upgrade (experimental, openUC2 OS only):** `startPalletUpgrade(version)` starts the host unit
  `imswitch-pallet-upgrade.service` over the mounted D-Bus socket, which runs
  `forklift plt upgrade --force && forklift stage apply` and recreates the ImSwitch container;
  with a `version` (branch, tag or commit of os-rpi, e.g. `edge`) it starts
  `imswitch-pallet-upgrade@<version>.service` instead: `forklift plt upgrade --force
  --allow-downgrade @<version>`, which also stores that version as the upgrade query
- **Firmware — highest risk:** `flashMasterFirmwareUSB(port, match, baud, firmware_filename)`,
  `cancelUSBFlash`, `sendCanAddress`, `testDeviceAction` (moves a freshly flashed motor),
  `reassignCANId(new_id, mac, target)`, `startCANStreamingOTA(can_id, firmware_url, baud)`,
  `startMultipleCANStreamingOTA`, `cancelCANStreamingOTA`, `setOTAFirmwareServer`,
  `clearOTAFirmwareCache`, `setOTAFirmwareRelease(release, repo)` (images from a GitHub release
  instead of the local server, sha256-checked against the asset digests),
  `startFirmwareUpdate(can_ids, include_master)` (flashes every
  listed board, master last over USB), `cancelFirmwareUpdate`, `setFirmwareCheckOnConnect`
  (writes the setup JSON)

Setup files (defined directly on the server, not via `@APIExport`):
`returnAvailableSetups`, `getCurrentSetupFilename`, `readSetupFile(setupFileName)`,
`writeNewSetupFile(...)` (POST), `setSetupFileName(setupFileName, restartSoftware)`,
`getDiskUsage`, `is_connected`.

The CAN-network and firmware endpoints are thin wrappers
(`controllers/uc2config/can_network_api.py`) around `imswitch/imcontrol/model/canbus`, which has no
ImSwitch imports: bus scan, node ids, CAN streaming OTA, esptool flashing, the verified update. Firmware
background: `docs/FIRMWARE_VERSIONING.md`. WiFi OTA (the device downloads over WiFi) was removed.

### 4.12 Specialised imaging modes

Present only when the setup enables them. Discover with `getAvailableControllers`.

| Controller | Purpose |
|---|---|
| `SIMController` | Structured illumination microscopy |
| `STORMReconController` | SMLM / STORM (`docs/STORM_INLOOP_ANALYSIS.md`): `startSTORMReconstructionLocal` (POST `{session_id, acquisition_parameters, processing_parameters, save_enabled}`) records every camera frame and localizes meanwhile (`model/smlm.py`; leaves frames out when slower than the camera, the recording does not); 409 while anything else runs. Switches no light on, and **all lights off at the end** unless `lights_off_after: false`. With `focus: {every_s, step_um, limit_um}` it **moves Z by itself**, at most `limit_um` (3 µm) from the start: **ask first**. `stopSTORMReconstructionLocal`, `getSTORMReconstructionStatus` (recording, analysis with `drift`, `focus`, webSMLM, `system` load, `data_folder` for the File Manager), `getSTORMImage(kind=reconstruction\|widefield\|frame)` (JPEG), `get`/`setSTORMProcessingParameters`. `snapSTORMTestFrames` (POST `{lights, frames}`; **switches the named lights on** for these frames, like a laser: **ask first**) and `fitSTORMTestFrames` (POST) set the analysis up. `setSTORMRegion(width, height, x, y)` crops the camera, `restoreSTORMRegion` gives the region of before back. Stored runs: `listSTORMRuns`, `startSTORMReanalysis` (POST `{path, process_locally, websmlm}`; no camera, no light), `analyseSTORMRun(path)` (POST) → `getSTORMRunAnalysis` (quality, drift, FRC); for whole folders `python -m imswitch.imcontrol.model.smlm_report <folder> --out <dir>`. WebSocket `/imswitch/ws/websmlm`: the frames for the bundled webSMLM page (`model/websmlm.py`) |
| `DPCController` | Differential phase contrast (LED-matrix halves) |
| `InLineHoloController`, `OffAxisHoloController`, `HoloController` | Digital holography. Off-axis also has `find_sideband_offaxisholo` (selects the +1 order, returns the fringe period) and a fringe trace for interferometer drift: `start_fringe_trace_offaxisholo(x_frac, y_frac, radius)` / `get_fringe_trace_offaxisholo(since)` / `stop_…` (one pixel box per frame, only while a live stream delivers frames). Snapshot reconstruction, the simulator and the build guides run in the browser (`frontend/src/components/holo/`) |
| `LightsheetController` | Light-sheet scanning |
| `OPMController` | dvOPM digital twin (`model/opm`, model axes linked to stage axes by setup `opm.axisMap`; `moveOPMAxes(virtual=True)` shifts the drawing onto the real sheet without moving, `setOPMReference` resets it), launch ray trace, sample-X stage scan placed by the measured speed and camera frame counter, optional deskew. `moveOPMAxes` / `setOPMMedium` move linked axes: **ask first** on hardware; `force=True` skips only the twin's own travel check, never the stage's soft limits |
| `SpectrometerController` | Grating spectrometer on a camera (`model/spectrometer`, setup block `spectrometer`, `docs/SPECTROMETER.md`): live spectrum (px / nm / cm⁻¹), dark, averaging, smile, calibration wizard (`startSpectrometerWizard` → `getSpectrometerWizard` → `continueSpectrometerWizard` for sources switched by hand → `applySpectrometerWizard`), grating alignment with a known line, HDF5/CSV export. The wizard and `setSpectrometerSource` switch lasers (at `laserPowerFraction` of the range) and LED-matrix channels: **ask first** on hardware, like a laser |
| `GalvoScannerController` | Galvo scanning, incl. FLIM Labs bridge |
| `SLMController` | SLM / DMD on an external display conjugate to the sample (`docs/SLM.md`): `showSLMPattern` / `showSLMImage` / `showSLMCameraMask` (mask drawn over the camera, warped with the camera→display affine), `runSLMAutoCalibration` / `computeSLMAffine` (clicks on a live image: with its size as `image_size`), `uploadSLMSequence` + `startSLMSequenceAcquisition` (one software-triggered camera frame per pattern, OME-TIFF). `slm.display: "network"` drives a DMD on its own Pi (photondmd, openUC2 Photon Ultra, `host`/`port`) and has a light: `setSLMLight(on, pwm)`, `exposeSLM(durationMs)` (pulse timed in video frames by the DMD controller); calibration and sequence acquisition pulse it inside each software-triggered camera frame (exposure − 5 video frames; under 100 ms on for the run); `measureSLMArea` (POST) lights the whole display for one camera frame and returns the part of it that is lit in view. The affine counts only on the display and for the camera image size it was measured with (`calibrationMismatch`). On hardware every `show*`, `setSLMLight`, `exposeSLM` and `measureSLMArea` is illumination (the Photon Ultra is UV): **ask first** like a laser |
| `DMDPrintController` | Micro 3D printing with the SLM app's DMD (created with `SLMController`; app "DMD 3D Print", `model/dmd_print.py`, `docs/SLM.md`): `uploadPrintModel` (STL, `~/ImSwitchConfig/slm/models/`) → `getPrintField` (DMD field and camera image in sample µm around the DMD's centre; moves nothing) / `planPrint` (POST; the model turned by `tiltXDeg`, `tiltYDeg`, `rotationDeg` and moved by `offsetXUm`/`offsetYUm`; `area` = the DMD pixels that print; `tiles` = a larger part in several fields, X and Y moved between them by the stage's Pixel Calibration; slices, size, `fits`, `fit_scale`; moves and lights nothing) / `getPrintLayer` / `showPrintLayer` (on the DMD) → `startPrint` (POST; per layer Z absolute to `zStartUm + zDirection·i·layerUm`, then one light pulse of the exposure; `returnZ` takes Z back to the zero layer at the end) / `pausePrint` / `resumePrint` / `stopPrint` / `getPrintStatus`. On hardware a print moves Z (with `tiles` X and Y too) and switches the UV light: **ask first** |
| `FLIMLabsController` | FLIM acquisition |
| `FlowStopController` | Flow-cell / imaging-flow-cytometry |
| `PixelCalibrationController`, `StageCenterCalibrationController` | Pixel size and stage/camera affine calibration. The image flip comes from the sign of each objective's calibrated scale. All objectives of one camera must agree, and `getAvailableDetectors().flipWarnings` names those that don't (a wrong flip mirrors every tile of a stitched scan). `calibrateStageAffine(detectorName, objectiveId, stepSizeUm, pattern, nSteps)` (POST) moves XY in small relative steps (at 20x: `grid`, 3, 50 µm) and leaves a pending result: `getPendingCalibration`, then `applyPendingCalibration` (writes the setup) |
| `ReadNoiseCalibrationController` | Camera noise characterisation |
| `TriggerAcquisitionController` | Hardware/software trigger acquisition |
| `MMCoreController` | Micro-Manager device layer |
| `LedPanelController` | The FRAME's 64 x 32 LED status panel (CAN node 32, setup block `ledPanel`, `docs/LED_PANEL.md`): follows the running experiment, Aufgaben job and SiLA command, shows the E-stop, else an advert. `getLedPanelStatus` (sends nothing), `getLedPanelState` (read from the panel), `setLedPanelAuto`, `setLedPanelMode` (auto, advert, status, workflow, test, off), `showLedPanelMessage(status, title, detail, level, progress, holdS)` / `clearLedPanelMessage`, `sendLedPanelCommand` (POST, a raw display object). It lights the room, not the sample; `setLedPanelBrightness` and `setLedPanelAdvert` (POST) write the setup file: **ask first** on a real instrument |
| `ArkitektController`, `SiLa2Controller` | External integrations |

`ArkitektController` (`docs/ARKITEKT.md`): `getArkitektStatus`, `bindArkitekt(url)` (device-code
login, returns at once), `cancelArkitekt`, `unbindArkitekt` (forgets the stored login),
`setArkitektSettings`, `getArkitektUploads`. Binding is network-only, but once connected the server
can call the declared actions, which move the stage and switch illumination. **Ask first** before
binding a real instrument.

`SiLa2Controller` (`docs/SILA2.md`): a SiLA 2 server (UniteLabs CDK, setup block `sila2`, port
50052) for lab-automation workcells. Loaded on every setup; the server runs when the setup lists
`SiLa2` in availableWidgets and enables the block. `getSiLA2Settings` / `setSiLA2Settings` (POST,
writes the setup; `restart` applies at once: **ask first** on a real instrument) back the System →
Lab automation panel. The interface is the contract in
`controllers/sila2/fdl/` (13 `com.openuc2` features + 4 SiLA standard ones, agreed with UniteLabs
2026-12-03; DECISIONS.md, IMPLEMENTATION.md), served unchanged by `controllers/sila2/server/`
with ImSwitch access in `controllers/sila2/io/` (no SiLA imports there). Change the interface
only through `fdl/_gen/features.py` + `build.py` and UniteLabs' approval;
`test_sila2_contract.py` fails when the served definitions drift. All SiLA coordinates are in
the device frame. Every command that moves, lights or acquires is observable, SINGLE and takes a
server-wide motion reservation (a second one gets InstrumentBusy); StopAll stops SiLA, HTTP and
UI work. Runs go to `<data>/SiLA/<date>_<RunId>/` (OME-Zarr + run.json; ImageWells as one NGFF
plate, `plate.ome.zarr`). The `sila2` block also
holds the policy (margins, limits; `io/config.py` refuses an invalid value by key); SiLA's
FocusCeiling is the stage's Z limit at the present place (§4.1). While a SiLA client holds the lock or a plate hand-over is
open, HTTP requests that move, light or start return **423**; reads and stops stay open — a 423
is the answer, do not release the lock to get past it unless the user says the workcell is gone.
`getSiLA2Status` / `releaseWorkcellLock` over HTTP. `imswitch-sila-check --host H --port P`
calls every SiLA command; `--motion`, `--light`, `--teach` (overwrites taught placements, foci
and the loading position) and `--home` add the steps that move, light up, write the setup or
home: **ask first** before those on hardware.
| `StresstestController`, `DebugController`, `DemoController`, `AcceptanceTestController` | Diagnostics and self-test |

---

## 5. Agent role definitions

Roles follow the same shape as Optiland's `agents.md`: scope, commands, stack,
responsibilities, boundaries. Adopt exactly one per task.

### `imswitch_operator_agent`

**Drives a running microscope over the HTTP API. Does not write repository code.**

This is the role for "take an image", "run this scan", "what is the stage doing". It is the
role with physical consequences.

- **Reads/writes:** the HTTP API of one ImSwitch server; the data folder (read).
  Never edits repository source.
- **Stack:** `requests` / `httpx`, `python-socketio`, `numpy`, `tifffile`, optionally
  `imswitchclient`.
- **Responsibilities**
  - Bootstrap every session: `version` → `getAvailableControllers` → `openapi.json` →
    `getPositionerNames` / `getDetectorNames` / `getLaserNames` / `getCurrentObjective`.
  - Read state before writing it; re-read after, and report the delta.
  - Use blocking calls (`isBlocking=True`) or poll status endpoints. Never assume a move
    finished because the HTTP call returned.
  - Turn illumination **off** when done. Stop recordings. Stop `movePositionerForever`.
  - Prefer high-level entry points (`startWellplateExperiment`, `start_mda_experiment`) over
    hand-rolled move/snap loops — they handle metadata, focus maps, and storage layout.
- **Always:** confirm before absolute moves, any Z move, homing, objective changes, and laser
  power-up. Verify the loaded setup matches the hardware the user described.
- **Ask first:** anything in [§0 Ask first](#ask-first).
- **Never:** touch firmware/OTA endpoints; disable safety limits; leave a laser on or a
  continuous move running at the end of a task.

### `imswitch_backend_agent`

**Python engineer for controllers, managers, and the FastAPI server.**

- **Reads/writes:** `imswitch/imcontrol/controller/`, `imswitch/imcontrol/model/`,
  `imswitch/imcommon/`. Reads `frontend/` and `_test/`.
- **Stack:** Python ≥ 3.11, FastAPI, uvicorn, pydantic v2, psygnal, numpy, dask, zarr,
  tifffile, `python-socketio`.
- **Responsibilities**
  - Keep the layering intact: controllers orchestrate, managers own hardware. HTTP concerns
    stay in the controller; device I/O stays in the manager.
  - New API method → `@APIExport`, typed signature, docstring. Check the method name is
    unique across all controllers (`generateAPI` raises `NameError` otherwise).
  - Use `requestType="POST"` for anything with a structured payload or non-trivial side
    effects; define a pydantic model for the body.
  - Never block the event loop. Long acquisitions run on worker threads and report via
    signals; expose a status endpoint and a stop endpoint for anything long-running.
  - Signals broadcast to the frontend through `imcommon/framework/noqt.py`. Adding a signal
    means adding traffic — throttle high-rate ones.
  - Image files go through `model/aufgaben/storage.py` (`save_image` for one array, `NgffImage`
    for a growing one) so they open in Fiji, napari and OMERO. Do not call `tifffile` or zarr
    writers directly.
- **Always:** verify against `example_virtual_microscope.json` before claiming a change works.
- **Ask first:** changing an existing endpoint's name, path, or response shape (the React SPA
  and external clients depend on it); adding a dependency to `pyproject.toml`.
- **Never:** add Qt/PySide code — this fork is headless-only. Never widen a shared base class
  to accommodate one device.

### `imswitch_hardware_agent`

**Device integration: cameras, stages, lasers, LED matrices, transports.**

- **Reads/writes:** `imswitch/imcontrol/model/managers/**`, the setup JSONs under
  `imswitch/_data/user_defaults/imcontrol_setups/`. Reads controllers.
- **Stack:** `uc2rest`, `pyserial`, `pymmcore-plus`, vendor SDKs, `numpy`.
- **Responsibilities**
  - New device → new manager subclassing the right base (`DetectorManager`,
    `PositionerManager`, `LaserManager`, …), registered by `managerName` in the setup JSON.
    `TEMPLATECamManager.py` is the worked example; see `docs/adding-device-support.rst`.
  - Vendor SDK imports must be **lazy and guarded** — an uninstalled SDK must not break
    startup for every other user.
  - Every manager needs a mock/virtual counterpart or a documented degradation path.
  - Respect units: stage distances are **µm** at the ImSwitch layer, **steps** at the
    firmware layer. Conversion (`stepSize`, direction sign) belongs in the manager
    or in `uc2rest`, never sprinkled through controllers.
- **Always:** test with the device absent as well as present.
- **Ask first:** editing setup JSONs that describe a user's real instrument; changing
  `stepSize`, `homeDirection` or `homeEndstoppolarity`.
- **Never:** hardcode COM ports, IPs, or serial numbers into managers — those are setup-JSON
  properties.

### `imswitch_frontend_agent`

**React SPA developer.**

- **Reads/writes:** `frontend/`. Reads controllers to learn the API contract.
- **Stack:** React, Create React App via **craco**, axios, socket.io-client, MUI.
- **Commands** (run from `frontend/`):

```bash
npm install
npm start
npm run build
```

- **Responsibilities**
  - API calls go through the shared axios instance
    (`frontend/src/backendapi/createAxiosInstance.js`), base URL
    `${ip}:${apiPort}/imswitch/api`. Do not hand-build URLs in components.
  - One thin wrapper per endpoint in `frontend/src/backendapi/`; components call the wrapper.
  - Handle the "controller not available" case — the API surface varies by setup.
  - The built bundle must be copied/served from the ImSwitch server; the SPA is not deployed
    independently.
  - The UI size (Settings menu, 80–125 %, `uiPreferencesState.uiScale`, per browser) scales the
    root font size, the theme spacing and MUI's pixel sizes (`themes/appTheme.js`); fixed sizes
    of your own follow `theme.uiScale`. Never use CSS `zoom` on the page. A canvas sizes itself
    from its box (a `ResizeObserver`, not only on state changes) and maps clicks through
    `getBoundingClientRect`, so maps stay right at any browser zoom and UI size.
- **Note:** the locally installed `babel` is v5 and useless for syntax checking. Parse-check
  with `esbuild`; build with `craco`. Unix-style env-var prefixes in `package.json` scripts
  fail on Windows `cmd`.
- **Ask first:** adding npm dependencies; changing the connection-settings model.
- **Never:** change backend endpoint names to fit the UI — fix the UI, or coordinate a
  deliberate API change.

### `imswitch_test_agent`

**QA engineer. Tests must run with no hardware attached.**

- **Reads/writes:** `imswitch/imcontrol/_test/`, `examples/conftest.py`. Reads application
  code.
- `imswitch/conftest.py` gives every test run a config folder of its own, so that tests never write into
  the user's `~/ImSwitchConfig`. Keep it.
- **Commands:**

```bash
pytest imswitch/imcontrol/_test/unit
```

```bash
pytest imswitch/imcontrol/_test/api -m "not hardware"
```

- **Stack:** pytest ≥ 7. Markers declared in `pytest.ini`: `unit`, `integration`, `slow`,
  `hardware`. `addopts` already disables the `arkitekt_next` plugin — keep that.
- **Responsibilities**
  - Every test runs against virtual devices (`VirtualCameraManager`, `VirtualStageManager`,
    `MockPositionerManager`) or mocks. Mark anything else `@pytest.mark.hardware`.
  - API tests assert on the HTTP contract — path, status, response shape — because the React
    SPA and external clients depend on it.
  - Cover unit conversion, coordinate frames, and offset arithmetic explicitly. These are
    where silent physical errors originate.
- **Always:** run the narrowest relevant selection first; the full suite is slow.
- **Never:** write a test that moves real hardware without the `hardware` marker.

### `imswitch_lint_agent`

**Style and static cleanliness. Never changes behaviour.**

- **Commands:**

```bash
ruff check imswitch
```

```bash
ruff format imswitch
```

- **Config** (`pyproject.toml`): line length 100; rules `E`, `F`, `W`, `C90`; max McCabe
  complexity 10; `F401` ignored in `__init__.py`. Excluded: `imswitch/_data`, `build`,
  `ImTools`, `imswitch/imcontrol/model/interfaces/pyicic`.
- **Never:** "fix" a lint error by altering logic; never reformat files unrelated to the
  current change; never widen the exclude list to silence findings.

### `imswitch_docs_agent`

**Technical writer for `docs/` and docstrings.**

- **Reads:** all source. **Writes:** `docs/`, `README.md`, this file, and docstrings.
- **Stack:** Sphinx (`docs/conf.py`), Markdown, reStructuredText.
- **Responsibilities**
  - Every `@APIExport` method gets a docstring stating units, coordinate frame, blocking
    behaviour, and side effects. For this codebase, **units and frames are the documentation**
    — a docstring that omits them is incomplete.
  - New feature → a `docs/*.md` page, and a line in `docs/ImSwitch_Functionality_Overview.md`.
  - Keep [§4](#4-function-reference) of this file in sync when endpoints are added or renamed.
- **Never:** document intended behaviour as if it were implemented; verify against source.

### `uc2rest_agent`

**Direct USB/serial control of a UC2 board, with ImSwitch not running.** See [§6](#6-uc2-rest-standalone).

---

## 6. UC2-REST standalone

`uc2rest` is the Python client for UC2/ESP32 microcontroller firmware. ImSwitch depends on it
(`uc2-rest` in `pyproject.toml`), but it is usable entirely on its own — for bench tests,
firmware bring-up, or a rig with no microscope stack.

Repo: <https://github.com/openUC2/UC2-REST> · Firmware: <https://github.com/youseetoo/uc2-esp32>

### 6.1 Connect

```bash
pip install uc2rest
```

```python
import uc2rest

esp = uc2rest.UC2Client(serialport="/dev/ttyUSB0", baudrate=921600)   # a FRAME; Windows: "COM3"
print(esp.serial.info)      # firmware, image, role and MAC address, as the board says them
```

`UC2Client` returns connected or raises (both are a `UC2Error`):

- `NoAnswer`: the port cannot be opened, or no UC2 board answers there. It never takes another port instead.
- `FirmwareMismatch`: the firmware on the board speaks another serial protocol than this `uc2rest`. The
  text says what is on the board and how to flash the firmware that fits.

| Argument | Meaning |
|---|---|
| `serialport` | Port name. `None` or `"auto"`: the first USB serial port with a UC2 board. `"mock"`: a simulated board |
| `baudrate` | 921600 for a FRAME master and the CAN HAT, 115200 (default) for most other boards |
| `device_id`, `requireMaster` | With `"auto"`: only the board with this USB serial number, only a CAN master |
| `NLeds` | LED-matrix pixel count, default `64` |
| `DEBUG` | Log every line that goes over the cable |

`esp.outdated_nodes` lists the boards on the CAN bus whose firmware does not fit. The master does not
move their motors: update them first.

On Linux the user must be in the `dialout` group:

```bash
sudo usermod -a -G dialout $USER
```

### 6.2 Device model

Every hardware block is an attribute on the client, one module per block in `uc2rest/`. The README of
UC2-REST lists them all.

| Attribute | Representative calls |
|---|---|
| `esp.motor` | `setup_motor(axis, stepSize, direction)`, `move({"X": 1000, "Y": 500}, speed, absolute, wait)`, `jog`, `stop`, `home`, `scan`, `state`, `set_motor_enable` |
| `esp.laser`, `esp.led`, `esp.get_led(node)`, `esp.display`, `esp.galvo` | `set_laser(channel, value)`; `setAll`, `setPattern`, `send_LEDMatrix_rings`; `set_galvo_scan` |
| `esp.state` | `get_state`, `set_power`, `get_estop`, `register_emergency_callback` |
| `esp.can`, `esp.canota` | the boards on the CAN bus and their firmware updates |
| `esp.gpio`, `esp.digitalin`, `esp.digitalout`, `esp.camera_trigger`, `esp.message` | lines, triggers and what the gamepad sends |
| `esp.temperature`, `esp.fan`, `esp.i2c`, `esp.ptz` | |

`move`, `jog`, `home` and `scan` return a `Move`: `end` says how it ended (`reached`, `stopped`, `limit`,
`replaced`, `timeout`, `error`; `None` while it runs), `wait()` waits for that.

### 6.3 Protocol

One page in the firmware repository describes it: `DOCS/SERIAL_PROTOCOL.md`. In short, one JSON object
per line:

```json
{"task": "/motor_act", "qid": 5, "motor": {"steppers": [{"stepperid": 1, "position": 1000, "speed": 20000}]}}
{"qid": 5, "ok": 1}
{"qid": 5, "end": "reached", "steppers": [{"stepperid": 1, "position": 1000, "end": "reached"}]}
```

- Every request gets one **reply** with its `qid`: `"ok": 1`, or `"ok": 0` with `error` (`busy`, `limit`,
  `unreachable`, `estop`, `bad_request`, `unknown_task`) and a `message`. Then nothing was done.
- Whatever takes time also gets one **end** when it is over.
- What nobody asked for is an **event**, without a `qid`.
- Axes are A 0, X 1, Y 2, Z 3. Positions are absolute steps.

In Python a refusal raises `Refused` (`.error` is the word), a missing answer `NoAnswer`. Raw access:

```python
esp.post_json("/motor_get")             # returns the reply
```

`uc2` in the reply to `/state_get` is the number of the protocol, `uc2rest.PROTOCOL` the one this library
speaks. Firmware, UC2-REST and ImSwitch change together: there is no layer for older ones.

### 6.4 Units and direction

`esp.motor` takes and returns **µm** once `setup_motor` has told it the step size of an axis, and steps
before that. It applies the direction sign as well, so wiring polarity stays hidden from callers.
`speed` and `acceleration` are in steps/s and steps/s². A move is the way that was asked for: no backlash is
added. An ImSwitch position differs from the one of `uc2rest` by the stage offset (user frame, §4.1).

### 6.5 Working without hardware

`UC2Client(serialport="mock")` talks to a simulated board (`uc2rest/simulated.py`): moves take time, end
switches close, a Stop stops. In ImSwitch the same is `"serialport": "mock"` in the `rs232devices` entry of a setup.
Tests set up a `SimulatedBoard` of their own and look into it: `tests/` in UC2-REST,
`imcontrol/_test/unit/simulated_stage.py` here.

### 6.6 Do not mix ImSwitch and UC2-REST

A serial port has one owner. If ImSwitch is running with an `ESP32Manager` / `ESP32StageManager`
bound to `COM3`, a second `UC2Client(serialport="COM3")` will either fail to open or take away
replies that ImSwitch waits for, in the middle of a move.

Before opening a `UC2Client`, either:

- confirm no ImSwitch server is up — probe `GET /imswitch/api/version` (or
  `.../UC2ConfigController/isImSwitchRunning`, which is a bare liveness ping that always
  returns `true` when reachable). A connection refusal means ImSwitch is down; **or**
- go through ImSwitch instead: `UC2ConfigController` already exposes most board-level
  functionality (`writeSerial`, motor settings, CAN, GPIO, triggers, OTA) over HTTP.

**Rule: if ImSwitch is up, use the ImSwitch API. Use `uc2rest` directly only when ImSwitch is
down.**

### 6.7 `uc2rest_agent` role

- **Reads/writes:** `UC2-REST/uc2rest/`. Reads firmware docs.
- **Stack:** Python, `pyserial`, `numpy`.
- **Responsibilities:** wrap firmware endpoints in typed, documented Python; keep step/µm
  conversion and direction handling in one place. What the board refuses raises: never return a
  default in its place.
- **Always:** verify against `SimulatedBoard` or a bench board, never a mounted sample. A change of
  the protocol changes the firmware, `uc2rest` and ImSwitch together, and the protocol number.
- **Ask first:** any `esp.canota.*`, `esp.can.*` addressing change, `espRestart`, or
  `state.set_power`.
- **Never:** open a serial port that ImSwitch may already hold. Never push to `master` of UC2-REST:
  every push there is released to PyPI at once.

---

## 7. Recipes

### Snap one image from a running server

```python
import requests
B = "http://localhost:8001/imswitch/api"

det = requests.get(f"{B}/SettingsController/getDetectorNames").json()[0]
requests.get(f"{B}/SettingsController/setDetectorExposureTime",
             params={"detectorName": det, "exposureTime": 50})
r = requests.get(f"{B}/RecordingController/snapNumpyToFastAPI",
                 params={"detectorName": det})
open("snap.png", "wb").write(r.content)
```

### Move the stage safely

```python
pos = requests.get(f"{B}/PositionerController/getPositionerPositions").json()
name = next(iter(pos))
print("before:", pos[name])

requests.get(f"{B}/PositionerController/movePositioner",
             params={"positionerName": name, "axis": "X",
                     "dist": 100, "isAbsolute": False, "isBlocking": True})

print("after:", requests.get(f"{B}/PositionerController/getPositionerPositions").json()[name])
```

Relative, small, blocking, verified. That is the pattern.

### Start and monitor a wellplate experiment

```python
hw = requests.get(f"{B}/ExperimentController/getHardwareParameters").json()

exp = {
  "name": "demo",
  "timepoints": 1,
  "parameterValue": {"illumination": [hw["illuSources"][0]], "illuIntensities": [10],
                     "timeLapsePeriod": 0, "numberOfImages": 1, "autoFocus": False},
  "pointList": [{"name": "p0", "x": 0.0, "y": 0.0, "iX": 0, "iY": 0}],
}
requests.post(f"{B}/ExperimentController/startWellplateExperiment", json=exp)

while True:
    st = requests.get(f"{B}/ExperimentController/getExperimentStatus").json()
    print(st)
    if st.get("status") in ("idle", None):
        break
```

`getExperimentStatus` returns `{"status": "idle" | "running" | "paused" | "stopping"}`; in
performance mode it also carries `running`, `triggers`, `frames_received`, and `expected_frames`.

Stop with `stopExperiment` (graceful) or `forceStopExperiment` (immediate).

### Subscribe to signals

```python
import socketio, msgpack

sio = socketio.Client(ssl_verify=False)

@sio.on("signal_msgpack")
def on_signal(data):
    print(msgpack.unpackb(data, raw=False))

sio.connect("http://localhost:8001", socketio_path="/socket.io")
sio.wait()
```

### Add an endpoint (backend)

1. Pick a unique method name — grep `imswitch/imcontrol/controller/controllers/` first.
2. Add to the relevant controller with a typed signature and a docstring naming units and
   frame.
3. Decorate: `@APIExport()` for a read, `@APIExport(requestType="POST")` for a structured
   write.
4. Restart the server; confirm it appears in `/imswitch/openapi.json`.
5. Add a test under `imswitch/imcontrol/_test/api/`.
6. Add a wrapper in `frontend/src/backendapi/` if the UI needs it.

---

## 8. Failure modes

| Symptom | Likely cause |
|---|---|
| `SSLError` / `CERTIFICATE_VERIFY_FAILED` | HTTPS with the bundled self-signed cert. Use `verify=False`, `curl -k`, or start with `--no-ssl` |
| 404 on an endpoint you expect | The controller is not instantiated — its hardware group is missing from the loaded setup. Check `getAvailableControllers` |
| `NameError: API method name "..." is already in use` at startup | Two controllers export the same method name. Exported names are global |
| Server starts but no camera | Vendor SDK missing or camera claimed by another process. Check the log via `LogController/listLogFiles` |
| No stage, laser or LED; endpoints answer 503 | No connection to the board. The log and the web app say why: wrong port in the setup, another program holds the port, missing `dialout` membership, or firmware that does not fit (`FirmwareMismatch`: ImSwitch updates it after the start, or says why it could not) |
| Stage reports a position that does not match reality | Stage offset (user frame vs device frame). Compare `getPositionerPositions` with `getDevicePositionAxis` |
| Move returns immediately, hardware still moving | `isBlocking=False`. Pass `isBlocking=True` or poll |
| Live view frozen during a long exposure | Expected — see `getLongExposureInfo` / `stopLiveViewForLongExposure` |
| Stitching misaligned | Wrong pixel size for the current objective, or a stale affine calibration |
| Frontend shows stale data | Socket.IO disconnected, or the signal is throttled/suppressed in `noqt.py` |

---

## 9. Reference

- Fork: <https://github.com/openUC2/ImSwitch> — upstream: <https://github.com/ImSwitch/ImSwitch> (unmaintained)
- UC2-REST: <https://github.com/openUC2/UC2-REST> · ESP32 firmware: <https://github.com/youseetoo/uc2-esp32>
- Configs: <https://github.com/openUC2/ImSwitchConfig> · OS image: <https://github.com/openUC2/rpi-imswitch-os>
- Upstream docs: <https://imswitch.readthedocs.io> · openUC2 docs: <https://openuc2.github.io>
- In-repo: `docs/ImSwitch_Functionality_Overview.md`, `docs/adding-device-support.rst`,
  `docs/imcontrol-setups.rst`, `docs/REST_API_MDA.md`, `docs/streaming_protocol_api.md`,
  `docs/metadata_hub.md`, `docs/FOCUS_MAP_DOCUMENTATION.md`, `docs/storage_management.md`
- Licence: ImSwitch GPL-3.0-or-later; UC2-REST LGPL-3.0-or-later
