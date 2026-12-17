# Overview camera on the FRAME: requirements, calibration, capture and the Pi session

Status 2026-12-13. This is the one document for the overview camera. It replaces
`OVERVIEW_CAMERA_REQUIREMENTS.md` (what the slide scanner needs) and
`OVERVIEW_CAMERA_HANDOVER.md` (FR110 CAD study). It is also the brief for a Claude Code
session on the FRAME's Raspberry Pi (§0, §6), which writes its results into §7.

Sources are marked: **CAD** = FRAME #0008 model (FR110); **rig** = measured on a FRAME,
with the date; **code** = `feat/slide-scanner` at `b91352e5`; **est.** = worked out here,
not measured.

## Contents

0. Brief for the Pi session
1. Goal
2. The two set-ups
3. What exists, and what was never checked on a FRAME
4. Requirements
5. Target design (software)
6. Session plan on the Pi
7. Results
8. Decisions and open points

Appendices: A. FR110 study (room under the slides, straight-down camera, backlight) ·
B. Cameras · C. Gotchas from earlier Pi runs

## 0. Brief for the Pi session

Paste this into Claude Code on the FRAME's Raspberry Pi:

```text
You are on the Raspberry Pi of a FRAME, with the microscope attached. Its overview camera
is a USB webcam tilted 15° in the lamp head, looking down onto the slides; below the
slides the stage is dark. The job: measure and improve the overview camera - its
calibration, a one-button tray overview, a live overview, and selecting what to scan -
first as it is (dark background), then with white sections that we put under the slides.
The software must work with both.

Read AGENTS.md (§0, hard rules), then docs/OVERVIEW_CAMERA.md: §1-§5 for what exists and
the design, §6 for your plan. docs/SLIDE_SCANNER.md describes the Slide Scanner app.

Work through §6 in its order: measure before you change code. Before each block, tell me
what moves (axes, range, speed, and the Z it runs at), what lights up and how bright, and
wait for my yes. Physical changes (slides, marks, white sections, tape, the enclosure) are
mine: ask and wait. Keep raw data in the data folder under overview-session-<date>/, not
in the repo. Write results with numbers into §7. Test code with the unit tests and the
virtual microscope before the FRAME. Commit only when I ask.
When you stop: lights as you found them, stage at rest, ImSwitch running as you found it,
and a short report: what was measured, what changed, what is still open.
```

## 1. Goal

One button takes a new picture of the slide tray. The software stitches it from as many
overview frames as it needs, takes out lens distortion and the camera's orientation to the
stage, finds the tissue on it, and the user selects what to scan. A live overview helps
to steer. The calibration behind it is a step of the FRAME calibration whenever an
overview camera is present.

1. **Calibration** in the FRAME calibration (step `overview`, and on its own): lens
   distortion and the camera-to-stage mapping over the whole usable field, at one fixed Z,
   stored with the light, exposure and masks it was taken with. The error at the slide is
   measured and reported (G2).
2. **One button**, *New overview* (the Slide Scanner's *Take overview*, and the same in the
   WellPlate plate map): Z to the overview height, the overview light on, frames placed in
   stage µm and stitched, shown while they arrive, handed to the tissue finder; light, Z
   and stage back as they were.
3. **Live overview**: the current frame placed in stage µm under the tray map, about twice
   a second, with the objective's position marked. A double-click goes there.
4. **Selection**: the tissue is found for both backgrounds. Drawing and the brush work as
   now.
5. **Both set-ups** (§2) run the same code; the setup says which background and light.

## 2. The two set-ups

### A. Today: tilted camera, dark background

| Item | Today | Source |
|---|---|---|
| Camera | HBVCAM W202012HD V33 USB module with LEDs beside the lens, in SUB-0081 USBCAMLGT15° (printed insert PRT-2078 INSCAM15°) | CAD |
| Place | lamp head FRAME-6102, second cube (centre y = +50 mm), lens ≈ 75 mm above the slide, tilted 15° towards the objective axis; view centre on the slide at y ≈ +25 | CAD |
| Blocked | the height-adjustable diffuser FRAME-6150 hid the slide more than ~17 mm in front of the axis (the black knurled cylinder in the live picture); removed on 2026-12-14 | CAD, live 2026-12-13/14 |
| Background | below the slides: the dark inside of the stage, 60–70 mm down, so the glass looks black | CAD, live |
| Glare | the lamp's diffuser is mirrored in the slides at y ≈ +10…+25 near x = 0; the module's LEDs, if on, at y ≈ +50 (below the lens); 9.6 % of the pixels saturated in a live frame | est., live |
| Picture | 1280 × 800 MJPEG at most (UVC "Suyin HD Camera"); the driver asked for no size until W1 and got 640 × 480, the same field scaled by 0.6 with 8.5 % cut off left and right. Auto exposure and white balance until the setup fixes them (W1). On a Mac the webcam gave 1920 × 1080, ~80 µm/px, the ⌀6 mm plate hole 69 × 47 px | live 2026-12-13; rig 2026-10-29 |
| Light | in the dark enclosure the brightfield LED is off up to ~100 and nearly full from ~120; auto exposure saturates its cone; the plate holes were found with the LED on and 10 ms manual exposure | rig 2026-11-02 |
| Calibration | none: the FRAME calibration of 2026-12-08 skipped the overview step | live |

Against §4 it fails P1, P5 (MJPEG gamma), P6 (15°), G3/G4 (wide lens at 75 mm), L1–L5
(no backlight, glare) and M3 (printed insert). It meets G1, C1, C2, C4 and M1/M2, and P4
and C3 once the setup fixes the white balance and names the camera (W1, §5.8).

### B. White background (next)

White surfaces under the slides make the glass bright and the tissue dark, as in
transmitted light, so the tissue finder can work on optical density as it does on
prescans. First with the tilted camera of set-up A and white sections put in by hand;
later perhaps with the straight-down camera of Appendix A.

The camera sees through a slide onto whatever its line of sight hits below. With the lens
≈ 75 mm above the slide at y ≈ +50, a slide point (x, y) is backed, at depth d below the
slide, by the point (x, y) + (d / 75 mm) · ((x, y) − (0, +50)) (est.):

| Slide area (y from the objective axis, + towards the arm) | What is behind it, seen from the camera |
|---|---|
| −17 … 0 mm | the floor in front of the objective slider, y ≈ −80 … −48, ~72 mm down |
| 0 … +25 mm, near x = 0 and x ≈ ±24 | the objective on the axis and the parked one: dark barrels, 18 mm and more down |
| +10 … +40 mm, elsewhere | the top of the objective slider (x −46…+50, y −20…+28), ~60 mm down |
| +40 … +90 mm | the floor behind the slider and the base-plate openings over the A drive, ~72 mm down |

So:

- White on the slider around the objectives backs the slide ~10–40 mm behind the axis.
  For the area around the axis, white also has to lie on the floor in front of the slider.
  The free floor there (CAD) is x ±45, y −78…−22, up to 14 mm high.
- The white needs light of its own. The brightfield lamp lights only a cone around the axis
  and puts its glare in the same place (slide y ≈ +10…+25). Candidates:
  - room light with the enclosure open;
  - an LED strip low inside the stand;
  - the camera module's own LEDs: they light what the camera sees, and their mirror image
    sits under the lens, at y ≈ +50.

  M1 decides between them.
- White on the slider moves with the A axis: masks hold for one objective on the axis.
- §6.5 lists the safety points for placing the white sections.

### Later: straight-down camera with a backlight

The FR110 study in Appendix A: the camera in cube 2 looking straight down, an 8 MP UVC
module, and a flat LED panel on the floor behind the slider. It is not part of this
session, but the software for B covers it: it is set-up B with a better camera.

## 3. What exists, and what was never checked on a FRAME

### 3.1 Code (`feat/slide-scanner` at `b91352e5`)

| Where | What | Missing |
|---|---|---|
| `controller/controllers/SlideScannerController.py` | `snapOverviewCamera` (:261); `calibrateOverviewCamera` (:276): a homography from ≥ 4 clicked points; `captureTrayOverview` (:299) and `_shoot` (:336): the stage moves only when one frame does not show the ticked slots, frames stitched at 50 µm/px, handed to the StageMap as its prescan; `_mapping` (:142): the newer of the FRAME calibration's and the clicked mapping | fixed Z, distortion, masks; the light came on 2026-12-16 (§5.8) |
| `model/overview_stitch.py` | `fit_homography`, `at_stage`, `capture_positions`, `stitch` (feathered overlaps); `tile`, `canvas_size`, `compose`, shared with the camera model | distortion, masks (in `overview_camera.py`) |
| `model/overview_camera.py` (W2) | `CameraModel` (H, k1, k2; `to_pixel`, `to_offset`, `to_dict`), `fit` (joint robust fit, errors in µm), `masks_from_sweep`, `usable_box`, `capture_positions`, `stitch` through the full model | used by no controller yet (W3, W4) |
| `controller/controllers/FrameCalibrationController.py` | settings `overviewCamera`, `overviewIlluminationValue`, `overviewExposureMs` (:49–56); step `axes` (:562): motion directions from the plate's round hole; step `overview` (:959–999): the round hole on a 3 × 3 grid of ±4 mm at the homed top Z, `fit_overview_homography`, stored as `frameCalibration.result.overview` {camera, H, rmsPx, nPoints, opticalAxisPx}; both steps skipped with the `slides` target; `startFrameCalibration()` (:216) always runs all steps | the field beyond ±4 mm, distortion, a run of the overview step alone |
| `controller/controllers/frame_calibration_tools.py` | `glare_center`, `find_plate_holes`, `track_round_hole`, `fit_overview_homography`, `plate_to_overview_px`, `overview_px_to_plate` (:429–525) | |
| `experiment_controller/overview_api.py`, `model/overview_registration.py`; WellPlate app `axon/OverviewRegistrationWizard.js`, `axon/OverviewScanTab.js` | older per-slide registration: one snapshot per slot, 4 slide corners clicked, a homography per slide that warps an overlay; `runAutonomousOverviewScan` visits each slot's saved position | not combined with stage motion (FRAME_AUTOCALIBRATION_PLAN.md §2) |
| `model/tissue_detection.py` | `detect_slide` (:636); `_locate_glass` (:400) takes the largest lit blob in a slot as the glass; `_optical_density` (:302) against it | dark glass |
| `StageMapController.setPrescanPicture` (:1939) | the tray picture becomes the prescan that the plate map and `detectTissue` use | |
| `model/managers/detectors/OpenCVCamManager.py`, `model/interfaces/opencvcam.py`, `model/interfaces/v4l2_controls.py` | UVC webcam (W1, 2026-12-13): the camera by `cameraDevicePath`, size and format, exposure, white balance and V4L2 controls from the setup, set again at every reopen; RGB frames | the MJPEG gamma (P5) |
| `frontend/src/components/slidescanner/` | Tray tab (*Take overview*, sections, plan, scan); `OverviewCameraDialog.jsx` (click calibration); `TrayMap.jsx` (stage µm, Y down; turned round with `plateMapRotationDeg` 180, W7); Microscope tab (tray as navigator) | live overview |
| Setup JSON | `experiment.overviewCameraName` (else `ObservationCamera`), `experiment.plateMapRotationDeg` (0 or 180), `experiment.scanSpeedXY`, `frameCalibration.result.overview`, `experiment.overviewLight` (§5.8) | background |

`docs/overview_calibration_api.md` and `docs/APRILTAG_*.md` describe AprilTag endpoints
that `d0b194126` removed; do not use them (roadmap item `DOCX-apriltag-docs`).

### 3.2 The mapping and what follows from it

The camera is fixed to the stand; the slides move with the stage. After the FRAME
calibration, stage coordinates are plate coordinates: with the stage at S, the objective
looks at the sample point s = S. A sample point s is seen at pixel p:

    p = H · (s − S)        FRAME calibration's H (homogeneous), H(0) = the objective's pixel
    s = H⁻¹(p) + S         SlideScannerController (M = H⁻¹, ORIGIN = 0, 0)

- **Relative.** H maps offsets from the stage position. It holds in the user and the device
  frame alike and does not change when the stage is re-homed.
- **One Z.** H describes one plane at one height. A slide at another height is seen
  elsewhere (parallax). Every overview frame must be taken at the Z of the calibration.
- **One plane.** The overview sees the calibration plate's top (label side). That is about
  one PCB thickness (≈1.6 mm, check) above the plane the objective focuses on. Tissue under
  a 1 mm slide (coverslip-down) appears 0.66 mm below the slide's top. A mapping fitted on
  the plate is off on slides unless the Z difference is applied (M5).
- **Distortion** of the wide webcam lens is not modelled. Errors grow towards the edges of
  the field, and the FRAME calibration samples only its middle (±4 mm).
- **Clicked calibrations** take the stage µm of the slot corners from the nominal tray
  layout (`slide_scan.SLOTS`). How far the real holder sits from that layout (0.1–0.5 mm,
  FRAME_CALIBRATION_HANDOVER_PI.md §4) goes straight into the mapping.

### 3.3 Not checked on the FRAME

From the slide-scanner work, tested only in Jest and on the virtual microscope:

| # | Question | Answered by |
|---|---|---|
| Q1 | Does the tissue finder work on overview-camera pictures? It was tuned on transmitted-light prescans, and in set-up A the glass is black. | M6 |
| Q2 | How accurate is the clicked calibration? | M3 |
| Q3 | Which light does the overview camera need, and how bright? (The capture switches on the one the setup names, §5.8.) | M1 |
| Q4 | Does re-homing the stage keep the calibration valid? | M4 |
| Q5 | The tray map ignores `plateMapRotationDeg`. | M7 |
| Q6 | The focus map: the virtual camera cannot focus, so autofocus always failed there and the run went on without one. Does it work in a slide scan on the FRAME? | M8 |

## 4. Requirements

MUST: the app does not work well without it. SHOULD: wanted, can come later. The last
column is set-up A today. P, G, L, C, M and S are hardware; R is software.

| # | | Requirement | Target | Why | A today |
|---|---|---|---|---|---|
| | | **Picture** | | | |
| P1 | MUST | Pixel size at the slide, everywhere in the field | ≤ 30 µm | sharp 50 µm tray picture; pieces of 0.5 mm² | ✗ 80–380 µm |
| P2 | MUST | Resolution, centre and corners | 10 lp/mm (USAF 3-3) | matches P1 | ✗ |
| P3 | MUST | Depth of field | ≤ 50 µm blur over ±0.5 mm | slide, coverslip and holder tolerances | ? |
| P4 | MUST | Colour sensor, white balance fixed | | eosin vs glass, ink vs tissue | colour; WB auto (W1) |
| P5 | MUST | Linear signal: manual exposure, gain, WB; no auto modes, gamma, sharpening | 8 bit or more | the finder works on log ratios | ✗ auto; MJPEG gamma |
| P6 | MUST | Looks straight onto the slide | ≤ 5° tilt | an angled view changes the pixel size across the field | ✗ 15° |
| | | **Position** | | | |
| G1 | MUST | Every part of the tray can be brought into view | view centre ≤ ½ field from the objective axis, in X and Y | the tray fills the stage travel | ✓ |
| G2 | MUST | Error from overview pixel to stage, anywhere on the tray | ≤ 100 µm rms, ≤ 200 µm max | the scan adds 0.4 mm around each section | ? (M3) |
| G3 | MUST | Lens distortion left after the fit | ≤ 50 µm rms | | ✓ no region of the picture is off by more than ~40 µm (median of the pairs; 2026-12-15) |
| G4 | MUST | Parallax for a slide 0.15 mm higher or lower | ≤ 50 µm | a non-telecentric lens sees a higher slide larger | ✗ up to ~0.15 mm at the edges (est.) |
| G5 | MUST | Camera stays put: 8 h (room ±3 K), after refitting it or moving the lamp arm | ≤ 30 µm at the slide | else recalibrate | ? (T3) |
| G6 | MUST | Focus and aperture locked | no ring a user can turn | refocusing changes the scale | ? |
| | | **Light** | | | |
| L1 | MUST | Diffuse light behind the slide, filling the field as the camera sees it | | bright glass behind the tissue | ✗ (B: white sections) |
| L2 | MUST | Evenness over any one slide, after the reference | ±3 % | the tissue threshold is 7 % | ✗ |
| L3 | MUST | White LED, CRI ≥ 80, DC or PWM ≥ 20 kHz | ±1 % during a capture | H&E colours; PWM bands with a rolling shutter | ? |
| L4 | MUST | Switched and dimmed from ImSwitch | | the capture switches it | ✗ (W4) |
| L5 | MUST | No light source or its mirror image in the field; little room light | room light ≤ 2 % of the glass signal | glare hides tissue | ✗ glare |
| L6 | SHOULD | Light on the label side | | a label picture, barcodes later | ✗ |
| | | **Camera** | | | |
| C1 | MUST | A driver ImSwitch has, on the Pi 5 | | | ✓ OpenCV |
| C2 | MUST | Live stream at full resolution | ≥ 2 fps | the stage stops for each frame | ? (W1) |
| C3 | MUST | Told apart from other cameras | serial or by-id path | cameras must not swap at boot | ✗ index (W1) |
| C4 | MUST | Heat | ≤ 2 W, not on the stage, plate or objective | focus moves ~1.7 µm/K (model) | ✓ |
| | | **Mechanics** | | | |
| M1 | MUST | Fixed to the stand, not on the stage or in the drawer | | the mapping's model | ✓ |
| M2 | MUST | Clear of the light path and the full XYZ travel, with slide holder (12.5 mm) and laser lid (23 mm) | | the FRAME stays a general microscope | ✓ |
| M3 | MUST | Parts that hold the alignment are metal | | printed parts creep | ✗ printed |
| M4 | MUST | Locking connector, cable clear of moving parts | | | ? |
| M5 | SHOULD | Cleanable window if the lens faces up | | dust | – |
| | | **Speed** | | | |
| S1 | SHOULD | 4-slide tray, click to picture | ≤ 15 s (about 6 frames) | | ? |
| | | **Software** | | | |
| R1 | MUST | One button for a new overview: Z, light, frames, distortion, stitching, tissue | | §1 | partly: no Z, light, distortion |
| R2 | MUST | Overview calibration in the FRAME calibration when an overview camera is present, and on its own | | §1 | partly: 3 × 3 at ±4 mm, skipped on slides |
| R3 | MUST | The calibration names camera identity, size, Z, light, exposure, gain, WB; a capture that does not match warns or refuses | | wrong pictures look right | ✗ |
| R4 | SHOULD | Live overview in stage µm | ≥ 2 Hz | steering, quick check | ✗ |
| R5 | MUST | Tissue finder for dark and white background, chosen by the setup | | both set-ups | white only |
| R6 | MUST | Tray map, plate map and overview agree with the tray as seen from the front | | | ✗ tray map |
| R7 | SHOULD | Each capture checks the mapping without a target (slot edges against the mapped outlines) | warn above 0.3 mm | a knocked camera | ✗ |

Besides HIK, ImSwitch drives ToupTek, Basler, Allied Vision, Daheng, The Imaging Source,
Raspberry Pi CSI cameras and UVC webcams. UVC works only if exposure and white balance can
be fixed.

## 5. Target design (software)

### 5.1 Camera model and stored calibration

A pixel p goes through the model:

1. undistort it: radial k1, k2 about the image centre;
2. map it with the homography H to an offset s − S in µm.

The fit:

- **Points.** One mark in the tissue plane is moved by the stage across the whole usable
  field: the stage is the ruler. That gives the pairs (pixel, offset).
- **Fit.** k1, k2 and H together, least squares with a robust loss.
- **Report.** rms and max at the slide in µm over the field, not in px.
- **Convention.** H keeps today's direction (offset → pixel, H(0) = the objective's pixel),
  so `_mapping()` and the `axes` step keep working.

Stored in `frameCalibration.result.overview` (proposal):

```json
{"version": 2, "camera": "ObservationCamera", "device": "/dev/v4l/by-id/...",
 "size": [1920, 1080], "zDevice": 0.0, "objectiveSlot": 0,
 "light": {"name": "LED", "value": 255}, "exposureMs": 10, "gain": 0, "wbK": 4600,
 "background": "dark", "k": [0.0, 0.0], "center": [960, 540], "H": [[]],
 "rmsUm": 0, "maxUm": 0, "nPoints": 35, "anchor": "round hole",
 "masks": "overview/ObservationCamera/", "timestamp": ""}
```

Masks and reference frames are PNG files in that folder (below the config folder). The
click dialog stays as a fallback and writes the same record with `"source": "clicked"` and
`k` = 0.

### 5.2 Masks and references: one code path for both backgrounds

These properties stay put in camera pixels for a given light and objective:

- **blocked:** never shows a slide (6150, lamp head, objective barrels);
- **glare:** saturated or mirror-bright, and it stays put while the stage moves;
- **white-backed** (set-up B): an empty slot shows the lit white background there;
- **reference frames:** per pixel, the maximum over a sweep of an empty slot (white level,
  B) or the minimum (dark level, A).

How the capture uses them:

- They are measured by sweeping an empty slot across the field (M2) and stored with the
  calibration.
- The capture picks stage positions so that every point of the ticked slots falls on a
  usable pixel at least once: white-backed first, else dark-backed.
- The stitcher weights only usable pixels.
- Normalising in camera pixels before warping (I / I_white for optical density,
  I − I_dark for scatter) also takes out uneven light and vignetting (L2).

### 5.3 Calibration as a FRAME calibration step

- **When.** It runs when an overview camera is configured and sends frames; otherwise
  "skipped (no overview camera)". It also runs with the `slides` target.
- **Camera.** Full size; exposure, gain and white balance fixed.
- **Z.** The homed top (`zTop`, the Z the step uses today), stored as Z_ov in the device
  frame. Z_ov is at the top of the range, so the move goes away from the objective (check
  the sign with `zTowardSample`).
- **Light.** The setup's overview light (M1), on for the step, restored afterwards. Today
  only the slide scanner's own captures and its calibration switch it (§5.8), not this step.
- **Mark.** It must be in the tissue plane:
  - plate target: the round hole, if the field is lit beyond the LED cone;
  - slides target: a mark on the underside of a slide (white dot for A, black for B), or
    the pinhole slides' vias against a lit white background.

  The mark is tracked on a grid that spans the usable field, e.g. 7 × 5 within the travel.
  The `axes` step's J predicts where it appears.
- **Anchor.** The mark's stage µm comes from earlier steps: the round hole's plate
  coordinates, or the slide mark found with the first objective.
- **Fit and masks** as in 5.1 and 5.2. The report adds figures: residual vectors over the
  field, and the masks. It passes on G2.
- **On its own.** A new entry, e.g. `startOverviewCalibration`, runs preflight and this
  step with the stored stage offset. For example after the white sections are added, or
  the camera was touched.

### 5.4 One button: new overview

`captureTrayOverview`, or a neutral `captureOverview(area)` that the WellPlate plate map
also calls:

1. Refuse when busy (as now), when not calibrated, or when the camera's identity or size
   differ from the calibration (R3).
2. Stop the live map. Note Z, move Z to Z_ov.
3. Switch the calibration's light on and the others off. Set exposure, gain and WB as
   stored.
4. Choose positions from the masks and the travel limits; drive a serpentine at
   `experiment.scanSpeedXY`.
5. At each position: take the second new frame, normalise, undistort, and warp into the
   50 µm/px canvas. Publish each frame as it is placed (like `sigScanPictureUpdated`), so
   the map fills.
6. Put the light, XY and Z back. Z returns from above, as the FRAME calibration does.
7. Hand the canvas and its coverage to the StageMap (`setPrescanPicture`). Save it as
   OME-TIFF through `storage.py` with its stage µm. Optionally run `detectTissue` straight
   away.

### 5.5 Live overview

- An endpoint, e.g. `getOverviewLive(maxSize)`: the latest frame, undistorted, warped into
  stage µm at the current stage position, sent as JPEG with its bbox (as `getScanPicture`
  does with `X-Scan-Bbox`).
- The tray map polls it about twice a second while it is open, draws it under the slots,
  and marks H(0), the objective's position.
- On a Pi 5 at 1920 × 1080, undistort and warp take ~20–40 ms (est.; W5 measures it).

### 5.6 Tissue finder for both backgrounds

- `background: "white"`: as today, on white-backed pixels. The finder takes the glass as
  bright and even; tissue is darker by an optical density above 0.03 (about 7 %), stained
  tissue is coloured; it keeps pieces from 0.5 mm² and adds 0.4 mm around each section.
  Here the glass level is the white reference.
- `background: "dark"`: tissue is brighter and coloured above the dark glass level. Labels,
  coverslip edges and dust are bright too, so the finder also needs:
  - the slot geometry;
  - colour (eosin and haematoxylin hues);
  - size and shape.

  Tune it on the pictures from M6.
- If dark detection stays unreliable, the overview only shows. The user draws, or a 4x
  prescan runs over the chosen slots.
- The mode comes from the calibration record. `detectTissue` gets the masks.

### 5.7 Orientation

`TrayMap.jsx` applies `plateMapRotationDeg` as the WellPlate map does
(`axon/WellSelectorComponent.js`):

- one rotation of the whole drawing about the tray centre;
- text kept upright;
- clicks mapped back to stage µm.

The overview picture is in stage µm, so it turns with the drawing.

### 5.8 Setup entries

The camera (W1, in `OpenCVCamManager`), with the FRAME's webcam:

```json
"detectors": {"ObservationCamera": {"managerName": "OpenCVCamManager", "forAcquisition": false,
  "managerProperties": {"cameraListIndex": 0,
    "cameraDevicePath": "/dev/v4l/by-id/usb-Suyin_HD_Camera_200910120001-video-index0",
    "isRGB": 1, "captureWidth": 1280, "captureHeight": 800, "fourcc": "MJPG",
    "exposureMode": "manual", "exposureMs": 10, "gain": 0, "whiteBalanceTemperature": 4600,
    "v4l2Controls": {"power_line_frequency": 1, "exposure_dynamic_framerate": 0,
                     "backlight_compensation": 0, "sharpness": 0}}}}
```

- `cameraDevicePath`: a `/dev/v4l/by-id/` or `/dev/v4l/by-path/` name. When it is missing,
  no other camera is opened in its place: the detector becomes a stand-in and the camera
  health says so. Without it, `cameraListIndex` counts the `/dev/video*` nodes.
- `v4l2Controls`: names as `v4l2-ctl --list-ctrls` prints them, set through ioctl (the
  image has no `v4l2-ctl`). `powerLineFrequency` is short for `power_line_frequency`.
- `whiteBalanceTemperature` switches the white balance to manual. Exposure and white
  balance are also detector parameters (`exposure_mode`, `exposure`, `awb_mode`,
  `white_balance_temperature`); `getCameraStatus().device` lists device, size, format and
  the control values.

The light for the overview camera, here a NeoPixel strip on its own CAN board (2026-12-16):

```json
"LEDMatrixs": {
  "ESP32 LEDMatrix": {"...": "the lamp, as before"},
  "Overview strip": {"analogChannel": null, "digitalLine": null,
    "managerName": "ESP32LEDMatrixManager",
    "managerProperties": {"rs232device": "ESP32", "ledNodeId": 31, "Nx": 41, "Ny": 1}}},
"experiment": {"overviewCameraName": "ObservationCamera",
  "overviewLight": {"name": "Overview strip", "value": 255}}
```

- `ledNodeId` is the board's CAN node id. A matrix without it is the lamp, which the firmware
  finds by itself (node 30). `Nx` is the number of LEDs and `Ny` 1: a matrix of one row is a
  strip, with one colour and a brightness but no rings or halves.
- `overviewLight` names a laser or LED channel, or an LED matrix (white, 0 to 255). The Slide
  Scanner's *Overview* section sets it too (`setOverviewLight`). Without it the lights stay as
  they were set by hand.
- It is switched by `snapOverviewCamera`, `captureTrayOverview` and
  `calibrateOverviewWithStage`: this light on, all others off, then all as before. If it does
  not switch on, no picture is taken (503). The WellPlate app's per-slide registration and the
  FRAME calibration do not switch it yet.
- **After a change of the light, calibrate with the stage again:** exposure and white reference
  belong to the light they were taken in. The app says so until that is done.
- The board is the GPIO XIAO with the firmware image `UC2_canopen_slave_gpio_led`: strip on
  GPIO 1, node 31. It needs a CAN master with firmware from 2026-12 and uc2-rest 0.2.0.52. With
  an older master the strip stays dark and ImSwitch says why.
- 255 is the brightest the firmware allows, not the LEDs' maximum: it keeps 41 LEDs below
  0.9 A, what one plug of the board carries.

Still a proposal: `"overviewBackground": "dark"`. Z_ov, the model and the masks belong to the
calibration result, not to these entries.

### 5.9 The older paths

- The WellPlate app's per-slide registration (clicked corners per slide, its snapshots and the
  "autonomous overview scan" of the registered slots) was removed on 2026-12-17. The plate
  map's overview layer (`getOverviewOverlayData`) now shows only the tray overview.
- The FRAME calibration's `axes` step stays as it is.

## 6. Session plan on the Pi

If time runs short, use this order: 6.1, 6.2 (W1), M1, M2, M7, M3, M4, M8; then W3 and
W4; then set-up B (6.5); then W5, W6, M5, M6.

### 6.0 Rules for this session

- **AGENTS.md §0 holds.** Ask first, once per block, and say what it involves:
  - stage moves: axes, range, speed and the Z they run at;
  - any Z move, and homing;
  - lights switched on or made brighter;
  - objective changes;
  - runs: slide scan, prescan, FRAME calibration;
  - stopping or restarting ImSwitch;
  - writing the setup JSON.
- **Physical changes are the user's:** slides, marks, white sections, tape, the enclosure.
- **Never work around a refusal:** a 409, a travel limit, the focus ceiling or the
  collision alarm is the answer.
- **One Z for overview frames:** the calibration's Z_ov. Note every Z you use.
- **At the end of each block:** lights as they were, stage at rest.
- **Code:** pull before code work; keep each W-step to its files, and name the changed files
  to the user (the software is also developed on another computer). Commit only when asked.
- **The repo is public:** no IP addresses, host names, or customer or user names in files.

### 6.1 Start: nothing moves

1. **Code.**
   - `git status` and `git log --oneline -3`, on `feat/slide-scanner` (`b91352e5` or later).
   - Unit tests:

     ```bash
     python -m pytest -q imswitch/imcontrol/_test/unit/test_overview_stitch.py imswitch/imcontrol/_test/unit/test_slide_scan.py imswitch/imcontrol/_test/unit/test_slide_scanner_controller.py
     ```

   - Then `test_frame_calibration.py` (slow), and Jest in `frontend/`:
     `CI=true npm test -- --watchAll=false SlideScanner slideScanner`.
2. **How ImSwitch runs here.**
   - Look: `docker ps`, `ps aux | grep -i imswitch`, `GET /imswitch/api/version`,
     `UC2ConfigController/getCurrentSetupFilename`.
   - The installed version (v26.1.0-beta.0 on 2026-12-13) has no SlideScannerController, so
     this branch has to run against the hardware. That means the same setup, config and data
     folders, and a frontend built from this branch.
   - Propose how, and wait for a yes. Put the original back at the end.
3. **Setup JSON.** Copy it (`readSetupFile`) into the session folder before anything changes.
4. **Note the state:**
   - positions (`getPositionerPositions`, `getDevicePositionAxis`), the stage offsets,
     `getStageTravelLimits`;
   - the objective in use and each slot's stored focus Z (`ObjectiveController/getstatus`);
   - the lights (`getLaserNames`, `getLaserValueRanges`, LED matrix if any);
   - the detectors and the overview camera's parameters;
   - `getSlideScannerInfo`;
   - the setup blocks `experiment` and `frameCalibration.result` (overview, offset, the Z
     values it stored).
5. **The webcam, read-only.**
   - `v4l2-ctl --list-devices`; on its node, `--list-formats-ext` and `--list-ctrls-menus`;
     `ls -l /dev/v4l/by-id/`.
   - Note: the largest MJPEG size and its frame rate; the controls (exposure, gain, white
     balance, power line, sharpness, gamma, backlight compensation, LED control if any);
     whether the by-id name carries a serial.

### 6.2 First code change: the webcam driver (W1)

In `OpenCVCamManager.py` and `opencvcam.py`:

- **Size.** Take it from managerProperties (`captureWidth`, `captureHeight`); set FOURCC
  MJPG first, then the size. Log the size the camera actually gives.
- **Fixed picture.** Manual exposure (exists), gain, white balance
  (`white_balance_automatic=0`, `white_balance_temperature`), `power_line_frequency=1`, and
  where present low sharpness and `backlight_compensation=0`. Apply them at every open and
  offer them as detector parameters. `v4l2-ctl` through subprocess is often more reliable
  than `CAP_PROP_*`.
- **Identity.** Use `cameraDevicePath` (by-id) first, the index as the fallback.

Check on the webcam: the size, ≥ 2 frames/s at full size, and that the controls survive a
reopen. Nothing moves or lights up. Undoing the MJPEG gamma comes later, and only if
optical density on the white background needs it (M1 shows that): an exposure series on
the white reference (e.g. `cv2.createCalibrateDebevec`), stored with the camera's identity.

### 6.3 Measurements with set-up A

**M1. Light and exposure (Q3)**

- **Needs:** the tray with 2 H&E slides (one faint), 1 blank, 1 with pen marks; the
  enclosure as it is normally used.
- **Moves and light:** no XY; the lights one at a time, each value announced.
- **Do:** for each option, fix the exposure (the brightest usable area ≤ 90 % of full
  scale), the lowest gain and a fixed WB, then take 3 frames. The options:
  - room light only, enclosure closed and open;
  - the brightfield LED at 2–3 values;
  - LED-matrix patterns if there is a matrix (ring, outer LEDs);
  - the module's LEDs on, and taped over (by hand, if they cannot be switched);
  - a torch held low beside the stage (dark-field test).
- **Record for each:** saturated %, glare area, the glass level and its spread per slot, the
  tissue contrast (H&E piece against the glass next to it), and the change over 10 frames.
- **Result:** the overview light for A (name, value, exposure, gain, WB), written to §7.

**M2. Usable field and masks**

- **Needs:** one empty slot (a blank slide).
- **Moves:** an XY grid (e.g. 7 × 5) over the travel at Z_ov, slow.
- **Do:** frames with the M1 light. Per pixel, take the minimum, maximum and mean over the
  grid, and derive the masks of §5.2.
- **Record:**
  - blocked pixels and glare spots;
  - the slide area the camera sees at each position;
  - the pixel size across the field (px per mm from the moves, centre and corners);
  - the time per position.
- **Also:** take a blank-field frame with the main camera, with the overview light on and
  off. Does light get into the microscope?

**M3. Mapping accuracy (Q2)**

- **Needs:** blank slides with marks on the underside (the tissue plane), 5 along each
  slide. White opaque dots (~0.5 mm, paint marker) for A; black dots for B.
- **Moves and light:**
  - XY to each mark;
  - Z to the slides' stored 4x focus, with the 4x objective;
  - the brightfield LED for the 4x;
  - overview frames at Z_ov.
- **Do:**
  1. Take one overview capture and find each mark in it.
  2. Use these mappings:
     - (a) the click calibration, as the app does it (8 slot corners);
     - (b) the FRAME calibration's, if stored;
     - (c) later, the one from W3.
  3. For each mark and mapping:
     - take the predicted stage µm and move there;
     - take a 4x frame and find the mark's centroid;
     - convert it to the true stage µm: the image centre is the stage position after the
       FRAME calibration, and the 4x affine comes from the pixel calibration;
     - note the error. If the mark is not in the 4x field, search the 3 × 3 neighbouring
       fields.
- **Record:** the error vectors; rms and max per mapping and slot; a vector plot over the
  tray.
- **Expect:**
  - (a) mostly the tray's placement against the nominal layout (0.1–0.5 mm), plus click
    error (≥ 1 px = 80–380 µm);
  - (b) good near the round hole, worse outwards, and shifted by the plate-to-slide plane
    difference (M5);
  - G2 asks for ≤ 100 µm rms and ≤ 200 µm max.

**M4. Re-homing (Q4)**

- **Moves:** home X and Y (to the end switches); XY to 3 marks; the 4x.
- **Do:**
  1. Measure 3 marks with the 4x (as in M3) and take one overview capture.
  2. Home X and Y.
  3. Measure the same 3 stage positions with the 4x again, and take an overview again.
  4. Compare the stage offsets before and after.
- **Expect:**
  - the mapping is relative (§3.2), so it does not change;
  - the stage frame moves by the home repeatability (µm to tens of µm). That matters only
    when an overview taken before homing is used after it;
  - above 50 µm: store the homing time with each capture and warn when they differ.

**M5. Z and plane**

- **Moves:** Z at Z_ov, then 0.5, 1 and 2 mm from it towards the objective (direction from
  `zTowardSample`; never closer than 1 mm to the slides' 4x focus); no XY.
- **Do:** overview frames of the marks at each Z. Find the 4x focus Z on the plate (from a
  stored FRAME calibration result) and on the slides.
- **Record:** the mark shift in µm per mm of Z across the field, and the plate-to-slide
  focus difference δ.
- **Use:**
  - can a plate-fitted mapping serve slides when they are captured at Z_ov shifted by δ (sign
    from `zTowardSample`)?
  - it also shows how much the fixed Z matters.

**M6. Tissue finder on overview pictures (Q1)**

- **Needs:** the H&E slides of M1 (needle biopsy, faint section, pen marks).
- **Moves and light:** an overview capture (XY at Z_ov, the M1 light); then, as the
  reference, a 4x prescan of the same slots (`startPrescan`, minutes, brightfield LED).
- **Do:**
  1. `captureTrayOverview`, then `detectTissue`. Save the picture (PNG and bounds JSON) and
     the result.
  2. The prescan, then `detectTissue`, and save again: the prescan replaces the overview in
     the StageMap.
- **Record:** per piece: found, missed, or false (glass edge, label, dust, ink); the outline
  overlap with the prescan's.
- **Expect for A:** no lit glass, so `_locate_glass` finds nothing. The pictures become
  test data for W6; small, downsampled copies may go into `_test/`.

**M7. Orientation (Q5)**

- **Moves:** +2 mm in X and back, then the same in Y.
- **Do:** read `getPlateMapRotation`. Compare the WellPlate plate map, the Slide Scanner
  tray map and the tray as seen from the front: is slot 1 on the left or the right, and
  which way does the position marker move? The user looks; use a browser too if this
  session has one.
- **Expect:** the plate map is right; the tray map is turned when the rotation is 180°. The
  fix is W7.

**M8. Focus map in a slide scan (Q6)**

- **Needs:** one H&E slide, and a small section (a few mm²).
- **Moves and light:** a full run: objective switch, XY, Z at the focus points, the
  brightfield LED. It stays inside the focus guard.
- **Do:**
  1. In the Slide Scanner: overview or prescan, then detect, then a plan with the focus map
     on (20x, small area), then *Scan*.
  2. Watch `getExperimentStatus` (phase `preparing`), the log (each focus point: the Z found
     and the metric) and `getFocusMap(group_id)`.
- **Record:** points measured against planned; the fitted Z range and residual; the time;
  the sharpness of the tiles across the area (a Laplacian per tile).
- **Expect:** no failed points. If some fail, record what the run did (skipped them, or fell
  back to a plane).

### 6.4 Build

| # | Work | Files | Done when |
|---|---|---|---|
| W2 | Camera model and fit (§5.1, §5.2): undistort, homography, joint robust fit, error in µm, masks, coverage planning; `stitch` takes the model and the masks | a pure module, e.g. `model/overview_camera.py`; `overview_stitch.py`; unit tests | a synthetic tilted, distorted camera is recovered to < 0.2 px; the old tests pass |
| W3 | The FRAME calibration step `overview` (§5.3), and running it on its own | `FrameCalibrationController.py`, `frame_calibration_tools.py`, `FrameCalibrationApp.jsx`, `test_frame_calibration.py` (simulated rig with a tilted, distorted overview camera) | the simulated rig passes; on the FRAME, M3 (c) meets G2 or the reason is known |
| W4 | One button (§5.4) | `SlideScannerController.py`, `overview_stitch.py`, Tray tab, WellPlate plate map | light, Z and XY restored; refuses on a camera mismatch; click-to-picture time measured |
| W5 | Live overview (§5.5) | controller, `TrayMap.jsx` | ≥ 2 Hz on the Pi; the objective mark lies on the 4x field (checked on a mark) |
| W6 | Tissue finder background modes (§5.6) | `tissue_detection.py`, `StageMapController.detectTissue` | M6's slides: every piece ≥ 0.5 mm² found in B; in A, the rate stated |
| W7 | Tray map orientation (§5.7) | `TrayMap.jsx`, Jest | M7 agrees |
| W8 | Older paths (§5.9) | – | decision taken (§8) |

Update `docs/SLIDE_SCANNER.md`, AGENTS.md §4.8 (new endpoints) and §7 here with every
W-step that lands.

### 6.5 Set-up B: white sections

1. **Where:** see the table in §2 B. M2's masks show the effect at once (frames with an
   empty slot).
2. **Safety:**
   - flat (≤ 1 mm), fixed and matte;
   - within the free areas (Appendix A);
   - nothing that can reach a lead screw, the slider's rail or an objective's front lens;
   - white on the slider moves with A: take overviews with the calibration's objective on
     the axis.
3. **Repeat** M1 (light for the white), M2 (white-backed mask, white reference and the
   main-camera stray-light check), the calibration (W3), M3 and M6 (white mode).

### 6.6 Acceptance, per set-up

| # | Test | Pass |
|---|---|---|
| T2 | M3 with the W3 calibration, ≥ 20 points over the tray | ≤ 100 µm rms, ≤ 200 µm max, or the number and the reason |
| T3 | T2's marks again after homing, after 8 h, and after touching the lamp head | shift ≤ 30 µm |
| T4 | B: blank slides in all slots | glass level ±3 % per slide after the white reference; ±1 % between two captures |
| T5 | H&E slides (needle biopsy, faint section, pen marks) | B: every piece ≥ 0.5 mm² found, ink marked as ink, no glass edge or label as tissue; A: the rate stated |
| T6 | Tray overview, click to picture | measured (S1: ≤ 15 s, for the straight-down camera) |
| T8 | Live overview | ≥ 2 Hz; the objective mark within 0.3 mm of the 4x field centre |
| T9 | Two calibrations in a row | mapping difference ≤ 50 µm over the field |

T1 (USAF target, P2) and T7 (DataMatrix label) need the new camera (Appendix B).

## 7. Results (filled in on the Pi)

| # | Question or step | Set-up | Result (numbers) | Pass | Date, data folder |
|---|---|---|---|---|---|
| W1 | Webcam: largest size, fps, controls, by-id path | A | 1280 × 800 MJPEG (30 fps nominal); 14–16 frames/s through the driver on the Pi 5 (CPU busy with a build); auto exposure in the dark ~7 frames/s (`exposure_dynamic_framerate` was on). Controls: `auto_exposure` (manual, aperture priority), `exposure_time_absolute` 50–10000 × 100 µs (5 ms–1 s), `white_balance_temperature` 2800–6500 K, `gamma` 100–500 (400), `sharpness` (93), `backlight_compensation` (1), `power_line_frequency` (was off); no gain. by-id `usb-Suyin_HD_Camera_200910120001-video-index0`: the serial looks generic, so a second module of the same kind would take the same name (then use by-path). Settings came back after a reset to auto | ✓ C2, C3; P5 except the gamma | 2026-12-13, `overview-session-2026-12-13/` |
| W2 | Camera model and fit, synthetic camera (1280 × 800, tilted 15°, k1 −0.18, k2 0.03, ~100 µm/px) | – | marks on a 9 × 7 grid over the image, two found 6–8 px off: recovered to 0.001 px over the whole image, corners included, both wrong marks left out. With 0.1 px noise: 0.02–0.07 px rms over the image for k1 from −0.35 to +0.2 (7 × 5 or 9 × 7 marks). A plain homography leaves > 2 px. Stitch through the model with the lower part blocked: < 4 grey levels from the truth. 8 new tests; 49 with the old ones | ✓ | 2026-12-13, `test_overview_camera.py` |
| W7 | Tray map orientation in code (§5.7) | – | with `plateMapRotationDeg` 180 the drawing and the overview picture turn about the tray centre, labels stay upright above the top left corner as seen, a double-click goes back to stage µm; the Slide Scanner reads the setting when it opens. Jest: 14 passed (2 new) | code ✓; M7 on the FRAME open | 2026-12-13 |
| – | Stage position readings | – | 2 of 204 readings after a move gave the A axis' position as Y (24 807.8 = 30 992.2 − 6184.4 µm). The overview reads again until the stage is where it was sent, within 50 µm, else it refuses | fixed for the overview | 2026-12-15, day3 |
| – | Fewest positions | B | Planned on the recorded mask of 2026-12-15 with the true shape of the white instead of its largest rectangle: 11 positions instead of 16. With white everywhere but at the two objectives 6, with nothing in front of it 4 (one picture shows 85–97 × 59 mm). Planning takes 3–6 s on the Pi | computed; measured: row above | 2026-12-17 |
| – | **End to end on the FRAME** | B (new white sheet, 41-LED strip at 255, daylight) | Calibration with the stage: 30 positions in 77 s at 60 000 steps/s, 65 µm rms, exposure found by itself (5.2 ms). Tray picture of all four slides: **8 positions, 25 s** (16 positions, 28 s before the changes of this day). Anchored on the three pinholes of the calibration slide in slot 4: they then lie within 0.1 mm of their stage positions. Details picked on the picture on slides 1, 2 and 3, up to 90 mm away, were all in the 4x field. Two calibrations 20 min apart place the pinholes within 45 µm | ✓ | 2026-12-17, `overview-session-2026-12-17/e2e` |
| – | What the positions cost | B | The white sheet fills the picture's lower 40 % (90 × 21 mm at the slide). Labels and tape left gaps in the usable pixels after 30 frames: 16–18 positions; gaps closed: 10; 1 mm instead of 2 mm margin around the slots: 8. The sheet 50 px (about 3 mm) further up: 6; to a quarter of the picture's height from the top, if nothing stood in front of it: 4 | – | 2026-12-17 |
| – | Brightness bands | B | The holder's edges shade the sheet differently at every stage position. The light is now taken per frame and picture row from the clear glass. Good to look at; the tissue finder still takes the rest of the shading and labels for tissue in the lower half of the slides | W6 open | 2026-12-17 |
| – | Stage position readings (2) | – | The board itself sends them: 5 of about 170 `/motor_get` replies (and 2 move reports) gave A's steps as X or Y. `ESP32StageManager.getPosition` now asks again when two axes have the same step count. The cause is in the firmware: [FIRMWARE_HANDOVER_CAN_POSITIONS.md](FIRMWARE_HANDOVER_CAN_POSITIONS.md) | hidden in ImSwitch | 2026-12-17 |
| Q4 / M4 | Home position after homing | B | X and Y: the pinholes lie 0.28 / 0.23 mm (X / Y) from where the FRAME calibration of 2026-12-08 found them, the slide taken out in between. **Z is not where it was:** the 4x sees the specimens nearly sharp at Z 0, the calibration had its focus at 8121; the slides stood about 1.5 mm lower at Z 0 than on 2026-12-15. The stored focus positions and the focus ceiling do not hold until Z is homed and checked | X, Y ✓; **Z ✗** | 2026-12-17 |
| M5 | Z scale | B | Z moved by 3699 "µm" lowers the slides by 1.2–1.7 mm in the overview picture (its focal length is only known roughly), and back at Z 0 the picture is the same to 0.25 px: no steps lost. The Z motors make 2.5 µm per full step by the drawings, the setup counts 5 µm (`stepsizeZ` 0.3125, as X and Y): Z numbers are probably twice the real distance. Check with a dial gauge; changing it means halving every stored Z | **open** | 2026-12-17 |
| – | Z stopped early | B | A move from 2000 to 4000 ended at 3699, reported as done by the board; the collision sensor was not armed and had not tripped. Perhaps the lower end of the travel, since Z 0 lies too low | open | 2026-12-17 |
| – | Overlay beside the lens on the plate map | – | The tray picture was taken with a setup whose Y offset is 6184 µm and shown with one whose offset is 1156 µm: 5.03 mm apart in Y, 0.30 mm in X. The second setup's turret position for the 4x is 2.0 mm off as well. The prescan shows the sections about 5 mm below the overlay. The picture now keeps the stage offset it was taken with and moves along; the turret position has to be right in the setup | offset fixed in code; on the FRAME open | 2026-12-17, `evening` |
| – | Prescan with repeated frames | – | The first half of every line showed the start position. Turning the colour picture took 63 ms of the camera callback's 70 ms, so 14 of 60 frames/s got through and the rest waited in the camera: 616 ms late by the driver's own count, against 60 ms assumed. The prescan measures lags up to 500 ms only. The raw frame is turned now, and the camera's rate is capped when the host falls behind | fixed in code; on the FRAME open | 2026-12-17, `evening` |
| Q4 / M4 | Z homed again | B | Homed upwards from the 4x focus of the evening (−3050): Z 0 is now about 12 400 units higher than before. The pinhole of slot 4 was still not sharp at 8400, the limit agreed for this run (sharpest at 8300 of the steps tried); its centre then lies within 0.33 mm (X) and 0.02 mm (Y) of the place the calibration of 2026-12-08 found. The overview pictures put the remaining distance to the tissue focus at 800–1200 units. The axis stalled for a moment between 8250 and 8300 (the pinhole jumped by 17 px) | Z better, not settled | 2026-12-17, `evening` |
| T6 | Tray picture against the 4x, 27 places | B (no daylight) | 3 × 3 mosaics of the 4x at 27 places on slides 1–3 (Z 8300), each matched against the tray picture blurred to its resolution. Matched one by one within ±5 mm they found as many wrong places as right ones; the sum of all correlation maps gives one shift, each place is then refined within ±0.6 mm. Before anchoring, 16 of 23 places agree on X −118, Y +2902 µm (the old anchor, from before Z was homed again, 6 mm lower). After anchoring: median −22 / −36 µm, scatter 0.2–0.3 mm rms, 0.56 mm at 90 %. Detail at different heights (top and bottom of 1 mm glass, a thicker chip) is seen by the tilted camera up to ~0.4 mm apart: enough to find something with the 4x, not with the 20x | ✓ 4x | 2026-12-17, `evening/map` |
| – | Overview calibration without daylight | B | 30 frames, 60 µm rms; usable white 82 × 17 mm instead of 87 × 23 mm with daylight, so 10 positions instead of 8. The opaque slide in slot 4 is black, its pinholes barely show | – | 2026-12-17 |
| – | Prescan after the camera fixes | – | The repeat of the user's prescan (slide 3, 80 000 steps/s, 0.4 ms): callback 12 ms instead of 70, 46–55 frames/s, the camera capped by itself, lag measured from 21–27 neighbouring lines (56–72 ms; before: none). Sections, coverslip and glass edges line up across the lines, also straight after a start; only the second line can be off, before the cap takes hold | ✓ | 2026-12-17, `evening/prescan_run*.png` |
| – | Fewest calibration frames | B | From the sweep of 2026-12-15: 5 × 4 = 20 positions give the model of all 204 within 18 µm rms, 43 µm max; 4 × 4 and 3 × 4 find too few details and fail. Default now 6 × 5 | replayed | 2026-12-17 |
| – | Combined XY moves at 60 000 steps/s | – | `stage.move(…, "XY", is_blocking=True)` came back with X (0.5 mm) done and Y (87 mm) still running. The way back, sent 0.4 s later, met the running Y motor: about 54 mm of steps lost, position reading wrong since, shown by comparing a frame with the recorded sweep; a later move ran onto the Y end stop and ended there. The overview now waits until the stage reads its target or stands still for 1.5 s before any further move; not yet run on the FRAME. Y needs homing | fix tested on fakes only | 2026-12-15, day3 |
| – | Calibration mark on the holder | A | AprilTag 36h11 id 100 at the holder's lowest X/Y corner; fully in the picture with the stage at X 6 / Y 0 mm (user frame), ≈ 250 px wide, top left. Decoded only with `perspectiveRemovePixelPerCell = 8` (blurred, large). Within the travel it reaches only the picture's top-left corner: an anchor and a re-homing check, not a field-wide calibration | – | 2026-12-13, `overview-session-2026-12-13/apriltag/` |
| Q3 / M1 | Overview light (name, value, exposure, gain, WB) | A | | | |
| M2 | Usable field, masks, px size centre/corners, s per position | B (prototype: white tape and paper under the stage, NeoPixel strip around the chamber) | Pixel at the slide 63 × 71 µm in the picture's centre, 74 × 99 µm at the bottom edge. The white fills the lower half of the picture but for a seam and the two objectives; the largest clear rectangle is 84 × 12.5 mm at the slide, so 16 frames cover the tray within the travel. At 10 ms nearly only the edge-lit plastic slide clips, at 20 ms the blue channel clips on a quarter of the picture. About 1 s per position (8 mm steps, 60 000 steps/s) | P1 ✗ (63–99 µm) | 2026-12-15, overview-session-2026-12-13/day3 |
| Q2 / M3 | Click calibration error, rms / max (µm) | A | | | |
| Q2 / M3 | FRAME calibration mapping error | A | | | |
| Q4 / M4 | Shift after re-homing: 4x / overview (µm) | A | | | |
| M5 | Overview shift per mm Z; plate-to-slide δ | A | | | |
| Q1 / M6 | Tissue finder on the overview | A | | | |
| Q5 / M7 | Tray map orientation | – | | | |
| Q6 / M8 | Focus map in a slide scan | – | | | |
| T2 | W3 calibration error | A | | | |
| Q3 / M1 | Light for the white sections | B | | | |
| T2 | W3 calibration error | B | Calibrated from stage motion (`calibrateOverviewWithStage`: details on the slides seen again after known stage steps; no mark, no size put in), replayed on a recorded sweep of 17 × 12 positions at Z 0: 55 µm rms per view with all 204 frames and with 54 of them. Two fits from separate frames differ by 16 µm rms, 62 µm max over the white part. k1 −0.037, k2 0.019. The slide in slot 2 reads 0.3 % larger than that in slot 3 (a few 0.1 mm of height). Only relative: the pixel under the objective still needs a point found with the 4x (`anchorOverviewCamera`), then M3 | relative ✓, absolute open | 2026-12-15, day3 |
| T2 | Tray picture, tissue finder | B | 18 recorded frames divided by the white reference and stitched in 5 s: labels, print and the sections of slot 3 are clear, details join without offsets, but brightness steps show in the lower half and at the left. The tissue finder is not usable on it: the light on the white probably changes as the holder moves over the strip: the glass level varies by more than the finder's 7 %, and it marks most of each slide (W6, or steadier light) | overlay ✓, finder ✗ | 2026-12-15, day3 |
| Q1 / M6 | Tissue finder, white mode | B | | | |
| T6 / T8 | Click to picture; live overview rate | A, B | | | |

## 8. Decisions and open points

For the user:

1. **Coordination:** which computer changes which files while the Pi session runs
   (`SlideScannerController.py`, `overview_stitch.py`, `FrameCalibrationController.py`,
   `TrayMap.jsx`).
2. **Calibration mark:** the plate's round hole (the field must be lit), marked slides
   (white or black dots on the underside), or a printed card glued under a slide.
3. **Z for overviews:** may the capture move Z to Z_ov by itself? It moves away from the
   objective. Proposed: yes.
4. **Lights:** the overview light for A and for B (after M1), and whether the module's LEDs
   stay.
5. **White sections:** where (after M2), the material (matte), and how they are fixed.
6. **The WellPlate app's per-slide registration:** removed (2026-12-17).
7. **Dark background:** if tissue detection stays unreliable, accept "the overview shows,
   the user draws"?
8. **Hardware:** the straight-down camera and an 8 MP module (Appendix A), and the
   background (display, LED panel or LED strip with white surfaces). The CAD is in
   openUC2-CAD-new, after the measurements here; the questions for the CAD session, for the
   FRAME and the FRAME-OPM: [OVERVIEW_CAMERA_CAD_HANDOVER.md](OVERVIEW_CAMERA_CAD_HANDOVER.md).

Open from the earlier documents:

- **Slide orientation:** do the slides lie coverslip-down in the holder (tissue and label
  facing down), and at which end is the label?
- **The 0.15 mm in G4** is an estimate (holder, slide, coverslip); the drawings may give a
  better number.
- **The floor in the CAD:** the dump could not read 108 of 1409 occurrences. Look at the
  floor in front of and behind the slider on a real FRAME before fixing anything there.
- **Backlight as diffuser:** could an overview backlight double as the brightfield
  diffuser? A larger diffuser raises the illumination NA.
- **The HBVCAM module:** no vendor data on its field of view and sensor.

## Appendix A. FR110 study: room under the slides, straight-down camera, backlight

Coordinates: FRAME #0008 CAD (FR110), x across the slides, +y towards the arm (back),
0 = objective axis; heights are CAD z, the slide (4x focus) at z ≈ 254.5.

![FR110 side and top view](images/overview_camera_fr110.png)

*Section at x = 0 and top view, from the FRAME #0008 CAD. The slides are drawn moved 44 mm
back, the position for imaging their front part. Red is today's camera, green the
proposed straight-down one, yellow the floor backlight, gold the part of the slide it
backlights.*

**Room.** The stage plates move with the slides, so their openings move too. What stays
free at every XY position (travel ±64 mm in X, ±44 mm in Y):

| Level | Opening (moves with) | Free at every XY | Taken by |
|---|---|---|---|
| Cover plate 0204, just under the slides (z 250–258) | 160.6 × 120.6 mm (XY) | ±16.3 × ±16.3 mm around the axis | objective column |
| Y plate 0203 and inner Z cover 0217 (z 198–248) | 223 × 126 mm (XY) | ±47.5 × ±19 mm | objective slider, 4x and 20x |
| X plate 0202 (z 182.5–197.5) | 227 × 165 mm (X only; y −80…+85) | x ±49.5, y −80…+85 | slider and carriage (x −46…+50, y −20…+28.5) |
| Base plate 0201 (fixed, top z 182) | through-openings at y 28.5–38.5 (x ±30) and y 45–88 (x −84…+104), over the A-axis drive | – | hold-down clamps 0285, 2.6 mm high, at (±28.5, ±45) |

- Directly under the slides there is no fixed room, so a camera or backlight "below the
  slide, beside the objective" is not possible on FR110. A third slider position would need
  a longer slider and a new base plate, and the parked 20x would hit the Y plate.
- On the floor beside the slider there are two free areas, each up to 14 mm high (the Y
  plate is 16 mm above the base plate): behind it (x ±45, y +30…+82) and in front of it
  (x ±45, y −78…−22).
- Above: the lamp cube on the axis, the camera cube behind it, the 6150 diffuser down to
  ~42 mm above the slides. Anything fixed stays ≥ 23 mm above the slides (laser lid, M2).

**Straight-down camera.** Cube 2, looking straight down, lens centre at y ≈ +40 (x = 0),
lens front just below the head floor (≈ 77 mm above the slide). If the board does not fit
that close to the cube wall: lens at y ≈ +45, tilted ≤ 5° towards the axis.

- **Field:** half the field in Y ≥ view centre − 5 mm, so ≥ 72 mm along Y (this FRAME's Y
  travel is 41–47 mm either way of the slot centre); ≥ 54 mm in X keeps it to 3 columns.
- **Lens and pixel:** ≈ 5 mm focal length on a 1/3" 8 MP sensor (long side along Y),
  ~60° diagonal, M12, focus locked. At the slide: 22 µm/px at 8 MP, 28 at 5 MP, 45 at 2 MP.
- **Frames:** 2 rows × 3 columns for the tray. The field's front edge clears the 6150
  holder by ≈ 2 mm.
- **Not met by the hardware:** G4 (0.15 mm of slide height moves the corners ≈ 90 µm; 1 mm
  of Z ≈ 0.6 mm, so one fixed Z is a must) and G3 (no affordable M12 lens over this field).
  Both go to software (W2).
- **Lamp and module LEDs:** the lamp's diffuser is mirrored into the field at
  y ≈ +6…+22: lamp off for the overview. The module's own LEDs are mirrored into the middle
  of the field: remove them or tape them over.
- **The insert:** it replaces PRT-2078, and per M3 its alignment parts are metal, or the
  drift test T3 checks it.

**Floor backlight behind the slider.**

- **Size and place:** a flat white LED panel, about 90 × 52 mm (x ±45, y +30…+82),
  ≤ 10 mm high, top at z ≤ 192. It bridges the two base-plate openings, so it needs a
  carrier.
- **Light:** edge-lit light guide or LEDs behind opal; white phosphor, CRI ≥ 80, DC.
- **Switching:** a free pin on the XIAO of the X or A stepper backpack, under the base plate
  close by (x 48…108, y −8…+21), driving a MOSFET. That is an open point.
- **Coverage:** it backlights y +34…+64, x ±25 on the slide. With the tray moved back,
  that covers the back 45–50 mm of every 74 mm slot; the front part is seen in reflected
  light only.
- **During microscopy:** off.

**Field size and the number of frames:**

| Field at the slide (X × Y) | Frames per tray / slide | Pixels at 30 µm | View centre from the axis (X / Y) | Working distance for G4 |
|---|---|---|---|---|
| 45 × 43 mm | 6 / 2 | 1500 × 1430 (2.1 MP) | ≤ 22 / 21 mm | ≥ 95 mm |
| 66 × 86 mm (two slides) | 2 / 1 | 2200 × 2870 (6.3 MP) | ≤ 33 / 43 mm | ≥ 165 mm |
| 125 × 82 mm (whole tray) | 1 / 1 | 4170 × 2730 (11.4 MP) | ≤ 62 / 41 mm | ≥ 225 mm |

The tray (four slides, 121 × 78 mm with margins) nearly fills the stage travel
(127.9 × 88.0 mm, CAD): 3.5 mm (X) and 5 mm (Y) are left on each side.

## Appendix B. Cameras

| | Pixel on a 72 mm field | Linear, manual (P5) | Driver (C1) | Identity (C3) | Work |
|---|---|---|---|---|---|
| HBVCAM W202012HD (today) | ≥ 45 µm at full size; its wide lens gives > 0.1 mm per pixel at this distance | auto so far; its UVC controls: see 6.1 | OpenCV, after W1 | only if it reports a USB serial | none, but fails P1 and G3 |
| **UVC module, 8 MP (IMX179 / IMX258 class), M12 ≈ 5 mm** | 22 µm | manual exposure, gain, WB over UVC; MJPEG gamma | OpenCV, after W1 | choose one with a serial | new insert; **recommended** |
| Pi CSI camera (IMX219 / IMX477 / IMX708, M12) | 15–22 µm | raw, linear, fully manual | `Picamera2Manager` | the CSI port | ~0.5 m ribbon from the head to the Pi 5 |
| XIAO ESP32-S3 Sense as UVC webcam | 45 µm (OV2640); 28 µm with a 5 MP sensor if one fits | JPEG from the sensor, gamma; exposure and WB through firmware registers | OpenCV, once it runs UVC firmware (Espressif `usb_device_uvc`) | set by the firmware | firmware; USB full speed limits it to ~2–5 frames/s; worth it only as one node for camera and light |

`ESP32SerialCamManager` (base64 over serial, 320 × 240) and `ESP32CamManager` (HTTP over
WiFi) are too slow or too fragile for this.

## Appendix C. Gotchas from earlier Pi runs

- **The LED** is nonlinear: off up to ~100, nearly full from ~120. Auto exposure saturates
  its cone (rig 2026-11-02).
- **Phase correlation** sees the fixed glare, not the motion: track a mark (rig 2026-10-29).
- **Through the plate's rect hole** the camera sees the objective turret, whose
  reflections change with the stage position. At focus, the objective under the holes
  shifted the round hole by ~6 px, so hole frames are taken at the top Z.
- **In daylight**, silkscreen wells looked like a hole pair, so room light is tried last.
- **Stage reads:** the UC2 firmware sometimes reports another axis's position (A under
  X). Use verified move targets, not fresh reads.
- **`snapNumpyToFastAPI`** clips frames to 8 bit, and it returned 503 for the
  ObservationCamera (2026-12-13). Use the detector, or the stream.
- **The Hik main camera** hung after ~185 ms exposures; the calibration caps it at 100 ms.
- **Webcam colours:** OpenCV delivers BGR and the driver passed it on until 2026-12-13, so the
  webcam's live view and tray picture had red and blue swapped. Its frames are RGB now, as
  from every other camera.
