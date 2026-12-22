# SLM / DMD display

A spatial light modulator or digital micromirror device (DMD) driven as a plain
**display** (HDMI, or a DMD with its own Raspberry Pi on the network) sitting in a
plane conjugate to the sample. ImSwitch puts
patterns on that display, maps the camera image onto it, runs pattern
sequences in lock-step with the camera, and prints small 3D structures layer by
layer ([Printing](#printing-micro-3d-printing)).

Backend: `SLMManager` (`imswitch/imcontrol/model/managers/SLMManager.py`) owns the
output, the camera→display affine and the sequences; `SLMController` is the HTTP
API; the React app is "SLM / DMD" (`frontend/src/components/SLMController.jsx`).
The old Hamamatsu phase-mask code that lived under the same name is gone.

## Setup

```json
"availableWidgets": [..., "SLM"],
"slm": {
    "display": "framebuffer",
    "displayIndex": 0,
    "width": 1920,
    "height": 1080,
    "settleTimeMs": 50,
    "calibrationDetector": null
}
```

for a printer (e.g. DLP )

```json
"availableWidgets": [..., "SLM"],
"slm": {
    "display": "network",
    "host": "192.168.9.2",
    "port": 8000,
    "settleTimeMs": 50,
}
```


| Key | Meaning |
|---|---|
| `display` | `virtual` (nothing shown; tests, the virtual microscope), `framebuffer` (Linux `/dev/fb<displayIndex>`: the Raspberry Pi HDMI output, no X/Wayland needed), `window` (fullscreen window on monitor `displayIndex`, `pip install pygame-ce` / `imswitch[slm]`), `network` (a DMD on its own Pi running photondmd, see below) |
| `host`, `port` | `network` only: the DMD's address and HTTP port (`192.168.9.2`, `8000` over USB) |
| `displayIndex` | framebuffer number or monitor index (0 = primary, 1 = first external) |
| `width`, `height` | pattern size; once the output is open its real size wins |
| `settleTimeMs` | wait after a new frame before the camera is triggered: display latency + DMD refresh. Too short and the previous pattern is imaged. Tune per device |
| `calibrationDetector` | camera for the automatic calibration; `null` = the current one |

The `window` backend runs the window in a **subprocess**
(`slm_display.py --window`), so the server never hosts SDL and macOS' main-thread
rule does not apply. Every `show` blocks until the subprocess flipped the frame
(vsync) and then waits the settle time. Backends that fail to open fall back to a
virtual display of the configured size and `getSLMStatus().error` says why.

### Raspberry Pi (openUC2 OS)

The container reaches `/dev/fb0` through the `a 29:* rwm` device rule in the
`imswitch.pkg` deployment. For a dedicated DMD output enable the pallet feature
`slm-display` (`imswitch.deploy.yml`): its systemd unit adds
`consoleblank=0 vt.global_cursor_default=0 fbcon=map:1` to
`/boot/firmware/cmdline.txt` (no blanking, no cursor, the text console stays off
`/dev/fb0` so it never overwrites a pattern; serial console and SSH remain). A
DMD without usable EDID gets its mode from `/etc/imswitch-slm-display.conf`:
`SLM_VIDEO_MODE=HDMI-A-1:1920x1080@60D`. Reboot once after enabling.

Pi framebuffers are usually 16 bpp (RGB565): grey levels are quantised to 5/6
bits, binary patterns are unaffected. A Wayland/X compositor on the same GPU
(the DSI kiosk) and the framebuffer path cannot share the device.

### Network DMD (openUC2 Photon Ultra)

The Photon Ultra (DLPC1438 + 1280×720 DMD, UV LED) sits on a Raspberry Pi Zero 2 W
that runs **photondmd** (github.com/openUC2/openUC2-Photon-Ultra-DLP-Driver, SD
image from its releases). Plug the Pi's USB data port into the ImSwitch computer:
it appears as a USB network adapter, the Pi is `192.168.9.2` and hands the
computer an address by DHCP (no internet route, no DNS). Then:

```json
"slm": {"display": "network", "host": "192.168.9.2", "port": 8000, "settleTimeMs": 50}
```

The display size comes from the device. A frame goes as raw 8-bit grey,
zlib-compressed (a binary pattern is a few kB), in one HTTP request; `show`
returns once the Pi has it in its framebuffer and the next vertical blank (60 Hz)
has passed, then the settle time runs. The DMD shows the pattern only while its
**light** is on (the DLPC1438 "exposes"):

* `setSLMLight(on, pwm)`: continuous light on/off and the LED PWM (0..1023,
  capped by `DMD_PWM_MAX` on the Pi). Off is always allowed.
* `exposeSLM(durationMs, darkFrames)`: one pulse, rounded to whole video frames
  (16.7 ms) and timed by the DLPC1438; returns at once with `frames`, `ms`,
  `ends_in_ms`. Photostimulation: draw on the camera (`showSLMCameraMask`), then
  expose.
* The light is off when the Pi starts and goes off when ImSwitch closes or
  reopens the output.
* Automatic calibration and sequence acquisition light the sample only while the
  camera records: with a software-triggered camera every frame gets its own pulse,
  `exposeSLM(exposure − 5 video frames, darkFrames=3)` just before the trigger. The
  3 dark frames (50 ms) let the camera start first, the 2 spare frames cover the
  start jitter and the controller pipeline, and the light is off between frames
  (show, settle, readout, saving). An exposure of 200 ms gives 117 ms of light per
  frame. Below 100 ms, or with a free-running camera, the light is on for the run
  instead. Either way it is left as it was (`light_ms` in the acquisition status,
  `light_ms_per_frame` in the OME-TIFF).
* `getSLMStatus().device` is the Pi's own status: light, controller, errors,
  `mock` when it runs without hardware.
* Was the Pi not up yet when ImSwitch started, the SLM runs on the virtual
  fallback: press "Reopen output" (`openSLMDisplay`) once it is.

The Pi serves a debug page on `http://192.168.9.2:8000/` (patterns, image upload,
light, the frame on the DMD, log). The device also works without ImSwitch.

## Coordinates

Display pixels: x right, y down, origin top-left. Camera pixels: those of the whole
camera image as it is set (ROI, binning). The live stream may be smaller: clicks and
drawings come with the size of the image they were made on, and the backend scales
them (a cropped stream is refused, it does not show the whole image). The affine maps
**camera → display**:

```
x' = a11·x + a12·y + tx
y' = a21·x + a22·y + ty
```

It reuses `AffineTransform` from the galvo scanner and is saved in
`~/ImSwitchConfig/slm/slm_affine_<name>.json` with the backend and size of the
display and the size of the camera image (`camera_px`) it was measured on. On another
display (an HDMI projector before, the DMD now) or with another binning or ROI it does
not count: `calibrated` is false, `calibrationMismatch` says why, and drawings map
camera pixels 1:1 until it is calibrated again. The same goes for a file without
`camera_px`, from before 2026-12-10: clicks on a subsampled live image then counted as
camera pixels, so its scale may be off by the subsampling (4 on a JPEG stream).

## Calibration

* **Automatic** (`runSLMAutoCalibration(nPoints, spotRadius, detectorName)`): a
  dark frame with the display blank, then one spot per point; the spot is found
  by background subtraction, blur and a half-maximum threshold around the peak
  (`spot_centroid`, needs SNR > 5). Three found spots are enough; the result
  carries the RMS residual in display pixels. The display is blanked afterwards.
* **Manual**: `getSLMCalibrationPoints` → `showSLMPattern(kind=disk, cx, cy)` per
  point, click the spot on the camera, then `computeSLMAffine` with the pairs and
  `image_size`, the [width, height] of the image the clicks count in (none = camera
  pixels). The app's Calibrate tab does this.

## Patterns, images, drawing

* `showSLMPattern(kind, …)`: `blank`, `checkerboard`, `grating` (period, angle,
  duty, phase, sinusoidal), `disk`, `grid`.
* `showSLMImage` (POST, base64 file): `fit=center` keeps 1:1 pixels, `stretch`
  resizes with nearest neighbour.
* `showSLMCameraMask` (POST): a mask drawn over the whole camera image, at any
  resolution; it is warped with the affine (`cv2.warpAffine`, nearest) so the light
  lands where the mask is. The Draw tab
  rasterises brush, rectangle, ellipse and eraser strokes into that mask and can
  project on every change.
* `getSLMPreview` returns the frame currently on the display as PNG.

## Sequences and synchronised acquisition

`uploadSLMSequence` (POST, named list of base64 images) stores
`~/ImSwitchConfig/slm/sequences/<name>/NNNN_<frame>.png`; `listSLMSequences`,
`getSLMSequenceFrame`, `showSLMSequenceFrame`, `deleteSLMSequence`.
`playSLMSequence(name, intervalMs, loop)` shows it without the camera.

`startSLMSequenceAcquisition` (POST `{sequence, detectorName, settleMs, repeats,
save, fileName}`) does, per frame: show → settle → **one** camera frame. When the
camera supports it the frame is taken with a software trigger
(`setTriggerSource("software")` + `snapSync`, the ExperimentController's
deterministic grab: no buffered pre-pattern frame can slip through); otherwise
the buffer is flushed and the second new free-run frame is used. The stack is
saved as OME-TIFF under `<data>/SLM/` with one channel per pattern (and T =
repeats) through the shared `storage.save_image`. Progress: `getSLMAcquisitionStatus`
(`done/total`, `fps`, `triggered`, `light_ms`, `path`) and `sigSLMSequenceProgress`.
Refused while an experiment, job, recording, stage map or focus calibration runs,
and those refuse while it runs (`busy.py`).

## Printing (micro 3D printing)

Projection micro-stereolithography through the objective: an STL model is cut into
layers, and the DMD exposes one layer after the other while Z steps by the layer
thickness, an inverse z-stack. `DMDPrintController` (created with the SLM app, it
prints with the same `SLMManager`) and the "DMD 3D Print" app
(`frontend/src/components/dmdprint/`); the geometry is `model/dmd_print.py` (no
ImSwitch imports).

The app leads through four steps: calibrate the camera to the DMD (the SLM app's
calibration, in a dialog), the part, layers and exposure, and the zero layer. The bar on
top says what would be printed and has Print, Pause and Stop. The part stands on the
print field: a 3D view with µm axes around the DMD's centre, a grid and a Z ruler, the
DMD field (orange, its build volume up to the part's height) and the camera image
(dashed), and the orthographic projections Top (XY), Front (XZ) and Side (YZ). There it
is moved (arrows, or a click on the live camera image), turned (rings, 5° steps) or laid
flat (click the face it should stand on); every value also has a field. "Fit to field"
takes the suggested scale, "Centre on DMD" puts the part back. A layer slider shows the
layer as a plane in the part, as the DMD frame and, when the camera is calibrated to the
DMD, tinted on the live image where its light will fall, with the DMD's edge dashed (a
switch below the image hides this).

What is set in the app (and in the SLM app) is kept in the browser while another app is
open, and after a reload (`hooks/useStoredState.js`). Only the zero layer's Z is
forgotten when the browser tab closes: an old absolute Z is dangerous.

* **Models**: `uploadPrintModel` (POST `{name, data_b64}`, binary or ASCII STL)
  stores `~/ImSwitchConfig/slm/models/<name>.stl`; `listPrintModels` (triangles,
  size in the file's unit), `getPrintModelFile`, `deletePrintModel`. The app draws a
  text and the test squares itself (`drawnParts.js`) and uploads them as `drawn_text`
  and `test_squares`. Layers sliced elsewhere: an SLM sequence with one frame per layer
  (`sequence` instead of `model`).
* **Scale and placement**: STL has no unit, so `unitUm` (1000 for mm files, 1 for µm)
  × `scale` makes µm. The model is mirrored in x (`mirror`), turned about x
  (`tiltXDeg`), then y (`tiltYDeg`), then z (`rotationDeg`, counter-clockwise from
  above), and stands on its lowest point. The centre of its footprint goes
  `offsetXUm`/`offsetYUm` from the DMD's centre, x right and y up as the camera shows
  it. µm → DMD pixels come from the camera→display affine and the camera's pixel size,
  so calibrate on the DMD first. Or set `pixelSizeUm` (µm per DMD pixel in the sample
  plane) by hand.
* **Field**: `getPrintField(pixelSizeUm, detectorName)` moves and lights nothing: the
  DMD corners (`dmd_um`) and the camera image corners (`camera_um`, calibrated only)
  in µm around the DMD's centre, µm per DMD and per camera pixel, the display→camera
  affine (for drawing a layer on the camera image), the largest rectangle of the DMD that
  the camera sees (`camera_area`, DMD px), the calibration state, and `error` when neither a
  calibration nor `pixelSizeUm` gives a scale.
* **Print area**: `area` = [x0, y0, x1, y1] DMD px, x1 and y1 exclusive (none = the whole
  DMD): only these pixels are lit, and the fit and the tiles go by it. The DMD and the
  camera image rarely match: "Camera view" in the app takes `camera_area`, "Measure…" calls
  `measureSLMArea` (POST, `SLMController`), which lights the whole DMD for one camera frame
  and returns the largest rectangle lit to at least 30 % (`threshold`) of its brightest part.
  That needs something that shows the light, such as a fluorescent slide, in focus.
* **Tiles**: with `tiles`, a part that reaches past the print area is printed in several
  (at most 100), `overlapUm` (20) shared by neighbours: Z back to the zero layer, X and Y to
  the tile, all its layers, and so on; after the last one X and Y go back to where they
  were. So the resin has to travel with the part. The stage move of a tile comes from two
  calibrations, the DMD's and the stage's (Pixel Calibration); without them the plan says
  "no tiles" and the part is cut. A stage calibration from before the camera was turned
  gives a step at every seam: 3° are 5 % of the tile's length.
* **Layers**: layer i is the cross-section at bottom + (i + ½)·`layerUm`, filled
  even-odd along each DMD row (holes and several bodies work; an open mesh shows as
  streaks), grey level `value` (255). It is exposed with Z at
  `zStartUm + zDirection·i·layerUm` (µm, user frame; no `zStartUm` = Z now): the zero
  layer is the focus on the surface the part grows from, and `zDirection` (+1/−1) is
  the direction that takes the focus from there into the fresh resin. The first
  `baseLayers` get `baseExposureMs` (adhesion), the others `exposureMs`; `waitMs`
  after each Z step lets the resin settle; `pwm` sets the LED (none = keep).
* `planPrint` (POST, the same body as the print) slices and checks, and moves and
  lights nothing: layers, size in µm (x, y, z) and DMD px, µm per DMD px, Z now and
  the Z range, light and total time, warnings (cut off by the print area, under 3 px, Z
  outside the travel limits), and the fit: `fits` is false where the print area cuts the
  part off, `fit_scale` is the `scale` at which it takes 90 % of the room around the
  area's middle (`centre_um`), in the area and, when calibrated, in the camera image. The
  `tiles` are their shifts in DMD px (`tiles_um`: their corners), `canvas` (x, y, w, h DMD
  px) is the print area or all tiles together: `getPrintLayer(layer, maxSize)` returns one
  layer of the last plan over it as PNG (`maxSize` 0 = full size); while a print runs that
  is the print's plan, and `planPrint` is refused (409). `showPrintLayer(layer)` puts what
  lies in the print area now on the DMD (the light stays as it is), to find the zero layer
  with.
* `startPrint` (POST), per layer: Z to the layer (absolute, blocking), the layer
  on the DMD (dark), `waitMs`, then one light pulse of the exposure, timed by the
  DLPC1438 in video frames (16.7 ms steps). A display without a light of its own
  (HDMI) shows the layer for the exposure and black otherwise. A layer with nothing in
  it is skipped. The print ends with the light off, the display blank and Z at the last
  layer, or with `returnZ` back at the zero layer (not after a stop or an error). In a vat
  it goes differently, see [below](#printing-in-a-vat-with-a-film-lift). Refused
  when Z, or X and Y of a tile, leave the travel limits, while anything else drives the
  microscope and while the SLM app plays a sequence; manual stage moves are refused (409)
  and the SLM app's display calls too while it prints.
* `pausePrint` holds after the layer being exposed (an exposure is never cut
  short); the stage may be moved then, and `resumePrint` puts X and Y back first.
  `stopPrint` switches the light off at once and leaves the stage where it is.
  `getPrintStatus`: phase, tile and the layer in it, layers done/total, z, remaining_s,
  paused, stopped, error, finished, and the print's `plan` and `request` (a page opened
  during a print shows that print).

The exposure depends on resin, LED power and objective. Nothing confines the light of a
layer in Z: it passes through all of the resin, so the layers add up, and the total
light at a spot decides how high it cures. The test squares (1 to 32 layers of light)
show how much that should be. The app's buttons Z + and Z − make the step from layer to
layer by hand (`PositionerController/movePositionerXYZ`), to see which way `zDirection` is.

### Printing in a vat with a film (`lift`)

The resin is in a small vat with a clear FEP film as its floor; the DMD shines through the
film from below. The part hangs upside down from a coverslip, and Z moves it away from the
objective. A layer hardens in the gap between the film and the part and sticks to both, so
after every layer Z lifts the part off the film, lets resin flow in and comes back one layer
higher. In the app: "Vat with film (lift between layers)" under *Layers and exposure*. It keeps
its own layer settings, and the zero layer is forgotten when the mode changes. The values
below are starting points; none has been tried with resin yet (2026-12-15).

The **zero layer** (`zStartUm`) is the Z at which the coverslip touches the film, and
`zDirection` points away from it (`-1` on a FRAME). Layer i is exposed one layer higher than on
a glass slide, at `z_i = zStartUm + zDirection·(i + 1)·layerUm`. The plan has `z_start` (zero
layer), `z_first`, `z_end` (last layer) and `z_top` (where Z ends). "Up" is away from the film:

1. Z to zero layer + `liftUm`.
2. Per layer (`phase`): down to `z_i` + `approachUm` at `returnSpeedUmS`, the rest at
   `approachSpeedUmS` (`lowering`); `waitMs`, for base layers `baseWaitMs` (`waiting`); the light
   pulse (`exposing`); `restMs` in the dark; up to `z_i` + `liftUm` at `liftSpeedUmS` (`lifting`).
3. Up to `z_top`: `endLiftUm` above the last layer, less if home is nearer, at least `liftUm`.
   Z never goes back down.

The zero layer is the only position to set. Home Z first (homing moves the plate all the way up),
then lower the plate until it is in focus at the film and take that Z. The print runs between
these two: never below its first layer, and up to home (motor position 0) at most. Z limits are
not needed; if the motor settings have them, they apply as well, the upper one instead of home.
A part so high that the last lift ends past home gives a warning, not a refusal: ImSwitch
cannot tell whether Z was homed.

"Move refused ... past the focus ceiling" on the way down to the film is another software limit:
the FRAME calibration stores the focus nearest the objective plus 300 µm as `focusCeilingZ`,
measured with a slide, and a printing plate may have to go further. Raise it under *Motor
Settings*, Z, *Limit Settings* ("Change limit" in the message leads there). It counts at once and
stays in the setup until the next FRAME calibration; jogging and the gamepad ignore it. Check the
gap to the objective first, and do not switch objectives then: the switch also moves Z by the
difference of their focus positions.

| Field | Default | Meaning |
|---|---|---|
| `lift` | `false` | this mode; off = the print above, unchanged |
| `liftUm` | 1000 | lift after each layer |
| `liftSpeedUmS` | 500 | its speed (peels the layer off) |
| `returnSpeedUmS` | 1000 | speed on the way down |
| `approachUm` | 200 | the last stretch down, done slowly |
| `approachSpeedUmS` | 20 | its speed |
| `restMs` | 500 | light off, before the lift |
| `baseWaitMs` | 15000 | wait before the exposure of the first `baseLayers` |
| `endLiftUm` | 5000 | lift after the last layer |
| `testGapUm` | 0 | test squares: all layers at this one height above the zero layer, one lift at the end |

The app starts with `layerUm` 50, `baseLayers` 3 and `waitMs` 2000. Close to the film the resin
has to flow out from under the whole coverslip, which takes much longer for thin layers
(estimated for 0.3 Pa·s: 2 s at 100 µm, 15 s at 50 µm, 4 min at 20 µm).

* **Exposure**: every layer needs its full exposure, the light of the others does not add to
  it. The test squares show all 32 pictures at one height, `layerUm` above the film, and lift
  once: the first firm square gives the exposure of one layer. Do not divide it by the layers.
* **Refused**, because it would press the part through the film: `returnZ`, `tiles` (400 from
  `planPrint`), and a `zDirection` that the setup's `zTowardSample` says goes to the objective
  (409 from `startPrint`, a warning in the plan).
* **Speeds** are in µm/s and go to the stage in motor steps/s (`stepSizes`), no faster than its
  `maxSpeed`. Every Z move is checked: the next one waits until the stage reads its target and
  stands still, and a move that does not arrive (lost steps, a tripped sensor) ends the print
  with an error, light off.
* **Pause** holds in the lifted position. Z and X/Y may be moved meanwhile: on resume Z goes up
  first, then X and Y back, then down as usual. The test squares cannot be paused (409).
* **Stop** switches the light off and halts Z where it is, also on its way down. The part may
  still stick to the film: "Lift the part" (`liftPart`, only after a stop or an error) lifts it
  by `liftUm` at `liftSpeedUmS`, again with every click.
* **While the vat is in**: no homing, no objective change, X and Y within ±7 mm. ImSwitch shows
  this but only blocks manual moves during a print.

## Status and safety

`getSLMStatus` = display, affine, calibration, acquisition/calibration/play
states in one call (the print: `DMDPrintController/getPrintStatus`). On a real instrument the display *is* illumination: treat
`showSLM*`, `setSLMLight`, `exposeSLM`, the sequence calls and a print like
switching a light source on; a print also moves Z. The Photon Ultra's LED is UV.
