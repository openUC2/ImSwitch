# Slide scanning (histology)

Whole-slide scanning of histology slides runs on the ExperimentController, from
two apps: the **Slide Scanner** app (tray first, see [below](#slide-scanner-app))
and the **WellPlate** (Multi-dimensional acquisition) app, which takes the steps
one by one. Both use the tissue finder on the prescan, shading correction, and
the instrument's tested scan speed.

```mermaid
flowchart LR
  A[Slides<br/>WELL or AREA tool on the slide layout] --> B[Prescan<br/>colour overview]
  B --> C[Detect tissue<br/>one freehand area per section]
  C --> D[START<br/>focus points on the tissue,<br/>shading reference on clear glass]
  D --> E[Open in viewer<br/>OME-TIFF for QuPath]
```

| Step | In the WellPlate app | Backend |
|---|---|---|
| Slides | Layout "4 Slide Heidstar"; select the slides with the WELL tool (or draw an AREA over them). | – |
| Prescan | PRESCAN sweeps the bounding box of the selection with the objective chosen in *Prescan with* (default: the lowest magnification), lines one field of that objective apart, and the run's first lit channel switched on. Objective, light, X, Y and Z are put back afterwards; the live view keeps running. Colour cameras give colour strips. | `StageMapController.startPrescan(objectiveSlot, illumination, intensity)` |
| Detect tissue | Button next to PRESCAN. Searches the slide slots the prescan covers; each tissue region becomes a freehand area (outline kept, re-tiled when the objective changes, with the run's tile overlap) with its autofocus points, and the focus map is switched on; the slide-wide selection and earlier tissue areas are replaced; pen marks are left out (colour prescans); the clear-glass spot becomes the shading reference and shading correction is switched on. Says so when no light is set under Channels. | `StageMapController.detectTissue` |
| Scan | START as usual. With the focus map on, the areas' own focus points are measured instead of a grid over their bounds (also in the plate-map preview). Output → *Shading Correction (flat-field)*. XY speed "This instrument" = `experiment.scanSpeedXY`. | `ExperimentController.startWellplateExperiment` |
| Results | One OME-Zarr (and stitched OME-TIFF) per section; *Open image*. Recent runs with their images: `getExperimentRuns`. | `ExperimentController` |

## Slide Scanner app

`frontend/src/components/slidescanner`, backend `SlideScannerController` (loaded
with Experiment).

The app is for one job, scanning the slides of a tray; the settings it does not show (Z
stacks, several channels, time series) are in the Multi-dimensional acquisition, which takes
over the slides' areas with one click (*How to scan*, last line). Both drive the same engine.
Three tabs:

| Tab | What it does |
|---|---|
| Tray | Four numbered steps: tick and name the slides, *Take overview*, *How to scan* (objective, light, exposure, focus, where to save; under *More settings* overlap, shading, files), *Scan* with the estimate. The sections found are drawn on the tray (click one to leave it out). While a scan runs: the fields taken and the growing scan picture. When it is done, *Your scan is finished* opens its images. |
| Microscope | Live view in the light and with the exposure of the scan; the tray as navigator (double-click to go there), objective, the focus of the slide; two stage positions on one slide mark an area that is scanned with that slide. *‹ Slides and settings* leads back. |
| Scanned slides | `getExperimentRuns`: each image opens in the Image Viewer, each run's folder in the File Manager. |

Each slide has a row of its own under *Slides in the tray*:

- **What of it is scanned (ROI)**: *Tissue found* (the sections of the overview that are not
  clicked away, and drawn areas), *Own areas only*, or *Whole slide* (the glass without 1 mm
  at its rim; focused where tissue was found). Switching keeps the sections and areas.
- **Own areas**: *Draw an area* above the map, then drag over a slide; × deletes a drawn one.
  Or in the Microscope tab, from corner to corner.
- **Live** drives to the tissue near the middle of the slide's first section and shows it in the
  Microscope tab.
- **Focus** drives to the tissue and autofocuses there in the light of the scan (`focusSlide`).
  The Z found is kept with the slide until *Forget* and shown in its row: the scan's focus map
  starts searching there on this slide (`FocusMapConfig.start_z`), and with the focus set to
  *One Z per slide* the slide is scanned at it. A focus measured with another objective is
  carried over by the difference of the two stored foci. When it lies more than 1000 µm from the
  current Z (Z was homed or reset since), the app asks to focus that slide again. When nothing
  gets sharp, the row says why.

*Save to* is the drive all apps write to (the same setting as the storage button in the top bar,
which also tests how fast a drive writes). A scan that does not fit on it is announced before
it starts.

```mermaid
flowchart LR
  A[Tick slides] --> B{Overview camera<br/>calibrated?}
  B -- yes --> C[captureTrayOverview<br/>snapshots stitched in stage µm]
  B -- no --> D[startPrescan<br/>objective with the widest field]
  C --> E[detectTissue<br/>tiles for the scanning objective]
  D --> E
  E --> F[planSlideScan<br/>estimate]
  F --> G[startSlideScan<br/>objective, then startWellplateExperiment]
```

The run is the WellPlate's: one scan area per section, named after its slide
("K-0412 HE A", "K-0412 HE B"), area ids new per run (the focus map reuses a fit
whose id it knows, when it was made with the same objective and covers the area), the section's own focus points, the first slide's clear glass
for the shading reference, OME-Zarr plus stitched OME-TIFF and the pyramid. The plan
is a pure function, `model/slide_scan.py` (tests `test_slide_scan.py`). A changed
objective or overlap finds the sections again (the tiles depend on the field).

### Overview camera

The overview camera is the setup's `experiment.overviewCameraName` (else a
detector named `ObservationCamera`). It is fixed to the stand and the slides move
with the stage, so one mapping from camera pixels to stage µm, taken with the
stage at S₀, places every snapshot:

    stage point = M(pixel) + (S − S₀)

How many snapshots it takes depends on the white behind the slides. The capture plans with
the true shape of the lit area (`overview_camera.capture_positions`): one picture shows about
90 x 59 mm at the slides, so the four slides need 4 positions with white everywhere, 6 or 7
with only the two objectives in front of it.

The picture is also on the WellPlate app's plate map: *New overview*, step 1 of the slide
steps under the map, takes slides 1-4, or those chosen with its arrow; the others keep their
last picture (`captureTrayOverview` pastes the new slides into the stored picture,
`slotTimes` says when each was taken). There it is the layer *Overview camera image*, slide
by slide (`ExperimentController/getOverviewOverlayData`); the layer *Stage map / prescan
tiles* leaves it out, although the StageMap holds it as its prescan (its tile has `source`
`"overview"`). The tab *Overview* shows the overview camera live (a double-click brings the
place under the objective, `overviewPixelToStage`), calibrates it with the stage, lines it
up with the microscope, and names what keeps an overview from being taken now
(`overviewCamera.problems`), as the capture would refuse it:

- **Size.** The camera sends frames of another size than the calibration was taken with.
  A webcam without `captureWidth` / `captureHeight` in its managerProperties opens at
  640 x 480; the FRAME's calibration is at 1280 x 800.
- **Z.** The calibration's Z (stored with it) is where every overview is taken. The capture
  moves Z there only away from the objective, so it needs the stage's `zTowardSample`
  (measured by the FRAME calibration). Without it, or when the way there leads towards the
  sample, Z must be moved there first.

So snapshots at several stage positions stitch into one tray picture
(`model/overview_camera.py`, 50 µm/px, feathered overlaps). `captureTrayOverview`
moves the stage only when one snapshot does not show the ticked slots, returns it
afterwards, and gives the picture to the StageMap as its prescan
(`setPrescanPicture`), so `detectTissue` and the plate map work on it unchanged.

The mapping is the newest of three:

- the calibration with the stage (`calibrateOverviewWithStage`, best): the stage
  carries the loaded slides through the view, and details seen again after known
  steps give scale, tilt and lens distortion. The same frames give the white
  reference: where the camera sees lit white behind the slides, and how bright it is.
  Captures then use only those pixels and divide by the white, at the calibration's Z
  and exposure. Z only moves away from the objective for it, and returns. What it
  cannot know is the pixel under the objective: it keeps the last one. *Line up with
  the microscope* (`alignOverviewWithMicroscope`) sets it from the microscope's own
  pictures: it finds the last scan's picture (every field where the stage took it), else the
  microscope's prescan (its lines are placed by the camera lag), on the last
  tray picture (normalised correlation at 50 µm/px, within 10 mm), and shifts the mapping
  and that picture by the difference; it refuses when the match is below 0.6 or not
  clearly better than anywhere 1 mm or more away. Every finished prescan does it by itself
  (StageMapController, logged; a refusal changes nothing). On the FRAME (2026-12-21) a 4x scan of
  9 x 16 mm with pen marks scored 0.98 against 0.60, and the overview was 2.3 mm off. By
  hand: `anchorOverviewCamera` (a detail's place in the tray picture, and the stage
  position that brings it under the objective). The mapping is stored with the stage
  offset of its frame and follows a new one (another FRAME calibration, another setup);
- the FRAME calibration's overview step (`frameCalibration.result.overview.H`,
  calibration plate);
- points clicked in the app (*Calibrate the overview camera*): one snapshot, the
  four corners of slot 1 and of slot 4 (skip those not seen, four needed),
  stored in `<config>/slidescanner/overview_camera.json`.

The overview camera can have a light of its own, for example an LED strip next to the stage:
choose it in the *Overview* section. While overview pictures are taken it is on and all other
lights are off, then everything is as before. After choosing another light, calibrate with the
stage again: the white reference belongs to the light. How to add a strip to the setup:
[OVERVIEW_CAMERA.md](OVERVIEW_CAMERA.md), §5.8.

Requirements, the two set-ups (dark and white background), the calibration and capture
plan, and the checks still open on the FRAME: [OVERVIEW_CAMERA.md](OVERVIEW_CAMERA.md).

| Endpoint (`SlideScannerController/…`) | |
|---|---|
| `getSlideScannerInfo` | slots, objectives with their field, lights, overview camera state and its light; `overviewCamera.size` and `.z` of its calibration, `.problems`: why an overview would be refused now |
| `setOverviewLight` (POST) | `{name, value}`: the light for overview pictures, saved in the setup; empty name: lights stay as set by hand |
| `snapOverviewCamera` | base64 JPEG, stage position, corners in stage µm once calibrated |
| `overviewPixelToStage` | `x, y, width, height`: the stage position that puts what pixel (x, y) of a width x height picture shows under the objective, `warning` when Z stands away from the calibration's (the slides are seen at another height) or it is not anchored; moves nothing |
| `calibrateOverviewCamera` (POST) | `{pixels, stage, stageX, stageY, width, height}` |
| `calibrateOverviewWithStage` (POST) | `{columns, rows, exposureMs, speed}`, 6 x 5 positions by default; without `exposureMs` the longest that does not saturate the white; moves X and Y over the whole travel, in the background |
| `getOverviewCalibrationState` / `stopOverviewCalibration` | `{running, step, done, total, result, error}` |
| `anchorOverviewCamera` (POST) | `{pictureX, pictureY, stageX, stageY}`: shifts the mapping and the last tray picture |
| `alignOverviewWithMicroscope` (POST) | shifts the mapping and the last tray picture onto the microscope's last scan, else its prescan: `{shiftX, shiftY, score, reference}`; 409 with the reason when the match is not clear; moves nothing |
| `captureTrayOverview` (POST) | `{slots}`; counts as busy for runs and manual moves; also says from how many positions, in what time, and what share of the slides was on lit background (`shown`); slides of the last picture not in `slots` stay |
| `getTrayOverview` | the last tray picture with its bounds, also after a restart (`<config>/slidescanner/tray_overview.png`) |
| `focusSlide` (POST) | `{x, y, profile}`: drives there and autofocuses with the objective in the beam, in the scan's light and exposure: `{z, objectiveSlot}`; 409 with the reason when nothing gets sharp; `AutofocusController/stopAutofocus` ends it |
| `planSlideScan` / `startSlideScan` (POST) | `{slides: [{slot, name, blank, sections, focus}], profile}`; `focus`: the answer of `focusSlide` |

## Tissue detection (`imswitch/imcontrol/model/tissue_detection.py`)

The prescan strips are composed into one overview at 50 µm/px (each strip's
vignetting divided out by the median of the lit strips). Per slide rectangle:

1. **Glass**: the largest lit blob in the slot; the holder and the label are dark.
   A 2 mm band along the glass border, and a band along the slot's long sides
   (1.5 mm in colour, 3 mm in grey), never count as tissue.
2. **Tissue**: optical density against the glass level. In colour, tissue must be
   *stained* (H&E and IHC are coloured; glass edges, the coverslip rim, dust and
   refraction are grey). In grey, long thin lines parallel to the stage axes and
   bands right across the slide (coverslip end, label edge) are removed instead.
   **Pale parts** of a section (weak stain: OD ~0.03, little colour) look like
   glass with dust pixel by pixel. In colour they are followed from the stained
   parts: through areas that, on a ~1 mm median, absorb 0.008 more and are 0.004
   more coloured than the slide's glass, at most 6 mm from stain, never along ink.
   On a FRAME slide this turned two stained lobes with an unscanned 5 mm channel
   between them into one section (93 → 262 mm²); a smear elsewhere stays glass.
3. **Ink** (colour only): black (every channel below ~15 % transmission), green
   (green least absorbed, which no H&E stain does) or deep blue. Classified per
   pixel before pieces are formed, so a circle drawn around a section stays apart
   from it. Ink inside a section (margin dye, pigment, a dot on the tissue) is
   scanned with it and not reported. Grey prescans cannot tell ink from stain; the
   app says so.
4. **Regions**: pieces closer than 3 mm form one region, i.e. one image. Each gets
   a `scanPolygon` (the tissue grown by 400 µm plus 0.7 of a tile step, so the
   plate map's "field centre inside the polygon" tiling covers all of it), its own
   serpentine `tiles`, and 1–9 focus points spread over the tissue (farthest-point
   sampling, 600 µm inside its edge). The backend grows the outline for the
   objective in the beam, which during a prescan is the 4x. The plate map
   therefore grows each region's outline again from its tissue (`outlines`) for
   the objective that scans (`areaBrush.tissueScanArea`), when the areas are made,
   when the objective changes and at Start. On the FRAME (2026-11-29) the 4x step
   had grown a 20x scan's outlines by 1.7 mm instead of 0.7 mm. Regions whose
   outlines still meet are joined into one area.
5. **Blank glass**: for the shading reference, the point farthest from tissue, ink
   and the border among those where the field (plus the reference grid) absorbs
   like the slide's glass in general (within 0.006 OD) and evenly (spread below
   0.012). A reference taken on a brighter patch of glass (0.012 below, 0.018
   across the field) put a 3–5 % left-right tilt into every tile of a FRAME scan;
   references on typical glass of two different slides agreed within 0.3 %.

The prescan keeps colour since this change: `_centreBand` used to keep channel 0
of an RGB frame only, and previews are now written RGB→BGR (red and blue were
swapped in stage-map tiles of colour cameras). Prescan strips are previewed at
`prescanPreviewUm` (25 µm/px) instead of 384 px per 27 mm line.

The camera lag (frames arrive tens of ms after exposure while the stage keeps
moving) is measured between neighbouring lines while the prescan runs (median of
the last 7), starting from the last prescan's lag, or 60 ms after a start
(`PRESCAN_LAG_SEED_S`; 42–90 ms on the FRAME's HIK camera). The lines are a plain
serpentine from the first line on. Earlier versions drove the first line with
contrast out and back to calibrate the lag; on a dark or blank slide that was
every one of the first six lines, which broke the zig-zag, and once it matched
one slide's edge to the next one's (491 ms where 79–86 ms was right). Each line
is kept at preview resolution (block means, ~0.3 MB per line) and, when the
prescan ends, every line placed with a lag more than 5 ms from the settled one is
laid out again under its own tile id (`_placeAgain`).

## Shading correction (`imswitch/imcontrol/model/flatfield.py`)

A brightfield tile is darker towards its corners and differently so per colour
channel; stitched, that is a grid of darker seams with a colour cast. The
reference is blank glass:

- 9 fields on a 3×3 grid 150 µm apart around the glass spot (debris moves between
  them and drops out of the per-pixel median; vignetting and dust on the optics
  stay), plus one dark frame with the light off.
- Refused, with a reason an operator can act on, when saturated, too dark, or when
  more than 5 % of the field changes between the fields (tissue, a slide edge).
- Model per channel: `frame = dark + signal · F`, F = 1 at the brightest part of
  the field. Corrected: `dark + (frame − dark) / F`. The centre keeps its value,
  the corners are lifted to it; exposure and colour balance stay as set.
- Applied to the stitched image only (OME-Zarr canvas, stitched OME-TIFF, OMERO),
  per light (`illuminationChannel`). Individual tiles stay raw. The reference used
  is copied into the run folder (`flatfield_<light>/flatfield.ome.tif` + `.json`)
  and the protocol records `flat_field` (source, file, falloff), so the correction
  can be redone or undone.
- Stored per camera, objective, frame size, binning and light under
  `<config>/flatfield/<key>/`; a run without a glass spot uses the stored one.
- In a run, the fresh reference is taken with the first light that is on, at the
  run's exposure, gain and intensity. In a passthrough run (no light under
  Channels: the sample is lit by hand) no light is switched and there is no dark
  frame; the reference is taken under the light as it is.
- Measured on a FRAME scan (4x, HIK colour camera): raw glass tiles varied 12.7 %
  from centre to corner, corrected ones ±1 % (the rest was the spot problem above).
- About 30 ms per 6 MP RGB tile (OpenCV), in the writer thread.

API: `ExperimentController.captureFlatField` (POST; moves the stage, switches the
light), `getFlatFieldStatus`, `deleteFlatField(key)`; in a run
`parameterValue.flatField`, `flatFieldX/Y` (take a fresh reference there first),
`flatFieldFrames`, `flatFieldSpacingUm`.

## Scan speed

`experiment.scanSpeedXY` in the setup JSON is the instrument's tested XY speed
(stage units; UC2/ESP32: firmware steps/s, 80000 = 25 mm/s at 0.3125 µm/step).
Runs with `parameterValue.speed = 0` (the WellPlate default, shown as "This
instrument") use it; `getHardwareParameters` reports it as `scanSpeedXY`, and the
speed warnings in the WellPlate app only appear above it. Without the key it is
20000 as before.

## Autofocus light

Autofocus without a channel of its own (Z / Focus panel) looks through the run's
first light that is on, at the run's intensity for it, and leaves a passthrough
run's light alone. Before, the focus-map phase, which runs before any tile
switches a light on, focused on dark frames: on a FRAME slide scan every point
was rejected or a noise pick. Passthrough runs also no longer set their first
light to the sentinel power 1 at the start (it darkened a light set by hand).

Slides in one holder are not at one height. On the FRAME (4x, 2026-11-27) slide 3
fell by about 10 µm per mm along Y (above 7490 µm at its top section, below 7252 µm
at its bottom one) and slide 2 lay below 7291 µm. The first point of a region is
searched around the median of the points found so far, so every point of slide 2
(9) and of two slide 3 sections had its focus beyond the ±150 µm window; those
regions were scanned at one Z and came out visibly blurred, while the regions with
a fitted map were sharp. A focus-map point whose curve peaks at an edge of the
window is now searched once more, centred on that edge
(`_autofocus_following_edge`): Z goes at most twice the configured range away, and
a flat curve (no texture) is not followed.

## Find sample

*Find sample* (WellPlate toolbar, and the Live View autofocus panel) finds the
focus of a slide whose focus is unknown (`AutofocusController.findSample`,
`model/find_sample.py`). The dialog shows the window before anything moves:
Z goes up from *From Z* in steps of about one depth of field (λ/NA², 2..50 µm)
and never above *To Z*. The default window reaches 40 steps below the
objective's stored focus and 20 above it, because +Z moves the objective towards
the slide on the FRAME (4x NA 0.1: 5660 → 8160 µm in 50 µm steps; 20x NA 0.75:
15315 → 15465 µm in 2 µm steps), and stays inside the travel limits. Every frame
is scored (variance of the Laplacian at ≤ 768 px). The three sharpest peaks are
swept again at a fifth of the step and compared at their best. On the coarse grid
alone, dust on the coverslip that fell on a step beat the tissue between two
steps. The strongest peak wins, and the others are offered as *Go to*. With no
clear peak, Z goes back to where it started; Stop leaves it where it is. The
WellPlate button lights the run's first channel for the sweep. On the virtual
microscope (10x, ±75 µm in 2.2 µm steps) it found the focus to 1 nm in 21 s.

## Prescan at low, scan at high magnification

*Prescan with* (next to PRESCAN, default: the lowest magnification) picks the
prescan objective. The prescan switches to it, spaces its lines by that
objective's field, lights the run's first lit channel, and puts objective, light,
X, Y and Z back afterwards; the live view keeps running. Started from the 20x, a
4x prescan used to space its lines by the 20x field (273 µm instead of 1.2 mm,
4.5 times as many lines), and with the light off it swept dark slides.

What the switch between the objectives needs:

- **The focus difference.** *Keep focus* moves Z by the difference of the stored
  foci (`focusZ` of the objectives), so both must be measured on the same spot: focus
  the low magnification on tissue and store its Z; lower Z, switch without Keep
  focus, focus the high magnification from below and store its Z. On the FRAME
  (slide 2, 2026-11-28) that gave 7160 µm for the 4x and 15415 µm for the 20x,
  8255 µm apart where 10381 µm had been stored: a Keep-focus switch from the 4x
  focus would have put the 20x 2.1 mm past its focus, towards the slide.
- **Camera settings per objective.** The turret keeps the exposure and gain each
  objective was last used with (`objective.exposures`, `objective.gains`) and sets
  them again when it comes back (FRAME, LED 1023: 0.25 ms at 4x, 4 ms at 20x). A
  Live View preset switches its objective first and then sets its own exposure.
- **Positions follow the focus.** A Keep-focus switch in the UI moves every
  position's Z by the same difference, so tissue found at 4x is scanned at the
  20x focus. Freehand areas now take the current Z (they were created at Z = 0).
- **20x autofocus.** ±60 µm in 6 µm steps with *Two-Stage Focus* (the fine pass
  is ±6 µm in 0.6 µm steps) took about 8 s per focus point.

The 20x test (63 tiles over 2.9 × 2.5 mm, 0.133 µm/px, 2026-11-28):

- A focus-map tile is reached in one XYZ move, so its Z travels during the XY
  move: 0.59 s per tile instead of 0.69 s. A Z that does not change costs
  nothing already (uc2rest skips moves under 1 µm); the 90 ms after the base-Z
  step is the settle (`performanceTPreMs`), not a Z move.
- The section has two sharp layers about 16 µm apart (15392 and 15408 µm at one
  tile, 15410 and 15428 µm at another). The focus points locked onto different
  layers, the fitted plane ran between them, and the lower rows came out soft.
- Without tile overlap the tiles are placed by stage coordinates only; at
  0.133 µm/px a 1–2 µm stage error is a visible seam. At 20x use 10–15 % overlap
  and stitch with Ashlar.
- The 20x shading reference had corners 9 % darker than the centre (18–20 % at 4x).

## Plate map

One colour per meaning (legend under the map, swatches in *Layers*): red is only
the microscope (its field and a dot, drawn last); blue is what will be scanned
(dashed outlines, also of freehand and tissue areas) and, filled, what the run has
taken (`sigExperimentTileAcquired`); planned tiles are grey lines, drawn only when
a tile is at least 8 px on screen (18000 planned 20x tiles of a slide read as a
solid "scanned" block); green is the tissue *Detect tissue* found; cyan the
clear-glass spot. Prescan and overview images lie underneath everything. The stage
trail is a layer, off by default. While the focus map and the shading reference
are measured the run reports `running` with `phase: "preparing"`, and the
focus-map settings survive a page reload.

**Brush.** The *Brush* tool corrects an area by hand: *Add* grows it and
*Erase* cuts it away (Alt swaps while painting). The brush radius is in µm.
A stroke edits the area it starts in; an adding stroke also edits the nearest
area within the radius, and one clear of every area makes a new area. On an
area from *Detect tissue* the brush paints the tissue (green). The scan outline
is then the tissue grown by the same margin the detection uses (400 µm + 0.71 of
a tile step), so tiles still cover the tissue edge. On a freehand, rectangle or
circle area it paints the outline itself. After the stroke, the outline, tiles,
focus points (those still on the tissue) and the area's centre follow. An erased
hole or a split-off piece stays one area (outline loops, even-odd), and erasing
everything removes the area. An erase stroke clears slivers thinner than 60 µm
inside its reach. Otherwise an eraser that just missed the edge left a thread of
tissue that held the scan outline (and its tiles) in place. A stroke that paints
an area into another area of its kind (tissue into tissue, outline into outline)
joins them: one area, one image, keeping the name of the area being edited.
On the FRAME (2026-11-29) two detected regions were painted into each other
until they covered the same tissue. The run then took 1,172 of the second
region's 2,826 fields a second time, on its own grid, after the first region had
finished: a "finger" at the top was scanned again.

**Overlapping areas.** Areas that still overlap (a drawn rectangle over tissue,
or areas from before this change) are tiled together at Start: one grid, every
field once, one region named after the first (`areaBrush.joinOverlappingAreas`
in `CoordinateCalculator`). A note under the map names such groups.

**Last scan.** Under the experiment controls, once nothing runs: the newest run
(start, frames, time), *Open image* (Image Viewer; one button per slide or area, up to four)
and *Show in File Manager* (its folder).

**Start and end of a run.** Whatever app is open, a message says that imaging started and, when
its image is written, "Your imaging is finished. Do you want to see the result?" with a button
that opens it (`RunNotifier.jsx`). A run that ended early says why (`getExperimentStatus().error`:
the step that failed and its error); a run stopped by hand says nothing.

**Estimated duration.** The summary under the steps uses the pace of the newest run that took at
least 50 images (`getExperimentRuns().pace`, from its `step_timings.json`): seconds to the next
field and seconds per image, the lights that are on, and about 8 s per focus point. On the FRAME
(20x, 2026-12-23) 1,118 fields come out at the 8.7 minutes they took.

**Stage Map.** A live map left running no longer refuses the WellPlate prescan
("A scan is already running") or the experiment: they stop it.

## Image orientation

Tiles are placed by stage position, so every camera frame must have the stage's
orientation. The flip comes from the pixel calibration of the objective in use
(`cameras` in its record, the sign of the scale in X and Y). The
camera and light path are the same for every objective, so all objectives of one
camera must agree. On the FRAME the hand-clicked 20x calibration (June 2026) said
"flips Y" and the 4x grid calibration none: every 20x frame was turned upside
down, and a stitched 20x scan looked as if its rows were in the wrong order. With
each tile flipped back, 82 % of that scan's row seams join better (column seams:
73 % better as they are). Calibrations that disagree are now reported at startup,
by `getAvailableDetectors` (`flipWarnings`) and in the calibration tab.

On 2026-11-29 the 20x was calibrated again with `calibrateStageAffine` (3 × 3 grid,
±50 µm, on red blood cells in focus), with these results:

- No flip, rotation 177.1° (4x: 179.2°), 0.1216 / 0.1199 µm/px (X / Y; quality: 6
  of 9 positions used, 0.72 µm RMS error).
- The June calibration had 0.1343 / −0.1323 µm/px, rotated 152°. 20x scans
  therefore also stepped 10 % further than a field and left narrow gaps between
  the tiles.
- The 20x is now 4.94 times the 4x (0.596 µm/px), as it should be.
- A check with two moves (X +150 µm, Y +100 µm, patch matching) gave 0.1193 µm/px
  along X and 0.1216 along Y. The mean agrees, but the calibration has the axes
  the other way round, so each axis is uncertain by about 2 %. Use a few percent
  of tile overlap.

## Stitched image of a large scan

The OME writer keeps a region's stitched canvas (OME-Zarr, and the OME-TIFF from
it) while it fits on the data disk: its uncompressed size must be at most half
the free space (zarr stores only the chunks tiles reach, compressed). Memory is
bounded either way (zarr chunks, band-wise pyramid). What grows with the canvas
is the pass at the end that builds the pyramid. A larger canvas, or one above
`IMSWITCH_MAX_CANVAS_GIB` where that is set (e.g. 2 on a Pi with an SD card),
leaves single TIFF tiles, and the log says so. A fixed 16 GiB cap used to drop
the OME-Zarr of every 20x slide: the FRAME's 2026-11-29 regions came to 32 and
77 GiB with 223 GB free, and the run wrote only single TIFFs although OME-Zarr
was chosen.

That pass at the end of a region (the stitched OME-TIFF read back from the
canvas, the pyramid, the OMERO upload) runs in the background: the stage goes on
to the next region meanwhile (`model/io/background_finalizer.py`). It used to be
the step "Finalize OME writer for tile N", during which the stage stood still,
and it started before the region's last frames had left the write queue: a scan
ending in the canvas's top row could lose that row in the stitched OME-TIFF. Now
the region is handed over behind its frames. Imaging slows down rather than
lose data: it waits when two regions are still being written, and before each
frame while free RAM would drop below the reserve (`IMSWITCH_MIN_FREE_RAM_MB`,
default 20 % of the RAM, between 400 MB and 2 GB) and the writer still has
frames or a region in hand. The pyramid build gets half of the RAM above the
reserve. The Experiment panel shows what is being written and how long imaging
waited (`getExperimentStatus().writer`, `stitchedPending` images to go). The run
is over, and the next one may start, once the last frame is taken; its images
are written meanwhile.

**Overview level.** The full pyramid is off by default (it costs minutes on a
slide), so an image wider or higher than 4096 px gets one small level while its
tiles are written: `NgffImage` keeps it at the power of two that fits
(`OVERVIEW_PX` in `model/aufgaben/storage.py`), and the exported OME-TIFF carries
it as its last level. It costs about 4 % of the writing time. File Manager
previews read only that level.

**Image Viewer.** Opens OME-Zarr and OME-TIFF (the server hands a TIFF out as
zarr, `/FileManager/tiffzarr/…`). It draws the overview level first and the full
resolution only where it shows, and never holds more than 48 megapixels of one
level, so a slide opens as fast as a field. A large image without small levels
(written before 2026-12-23) shows its middle, with a note. Its list on the left
names a run by its start and an image by its slide or area; everything a run wrote
is under the run, whichever folder it lies in (`omeZarrModel.placeOf`).

## Output step

| Choice | What it writes |
|---|---|
| OME-TIFF (default) | `stitched.ome.tif` per slide or area, after the scan, in the background. `ome_write_tiff` and `ome_write_stitched_tiff` are two flags for this one file. |
| OME-Zarr | The same image as the canvas itself, `<area>.ome.zarr`, complete when the scan ends. |
| Individual TIFFs | Every field as taken, under `tiles/`. With one of the above every field is written twice. |
| Smaller copies | The 2x, 4x and 8x pyramid (`ome_pyramid`). |

A run with one field per position writes that field in the chosen format. Until
2026-12-23 such a run saved nothing when only the stitched OME-TIFF was chosen,
which is the default (`scan_plan.writer_flags`).

## The camera during a scan

The live view and the scan share one camera. Closing the live view during a scan
closes the view only; the camera stops when the run is over. A live view opened
during a scan stays open after it. No field gets an old picture: a camera that sends
nothing is started again, twice, then the run ends with *The camera sends no
pictures* (`hardware_api._grabNewFrame`). Until 2026-12-23 closing the live view
stopped the camera under the scan: the fields after it were black on the FRAME, and
the last picture over and over on other cameras.

Each picture is triggered once the stage stands still. Two things broke that until
2026-12-23: an autofocus inside a scan left the camera free running for the rest of
the scan, and with exposures longer than the time between two fields (from about
0.3 s) every picture could be the one triggered at the field before, exposed while
the stage moved. The scan's autofocus now leaves the trigger mode alone, and the Hik
driver drops a picture that comes sooner than its exposure takes
(`CameraHIK.snapSoftwareTrigger`). The Allied Vision and Toupcam drivers have the same
code without that check: not tried there.

## Performance mode

The stage controller scans an area on its own: it moves, switches the light and triggers the
camera (`experiment_performance_mode.py`, firmware `stagescan`); ImSwitch only files the pictures.
Each area is scanned as its full rectangle, all of it at one height (its own, or where Z stands),
and the live image stands still meanwhile. Autofocus, focus map and shading correction are left out.

- **What the controller cannot do** runs in normal mode, and the web app says why: fields that do
  not lie on a grid or are at different heights inside an area, planes at uneven distances, lights
  with different exposures or gains, patterns of the LED matrix, a camera or a stage without triggers.
- **Trigger.** By cable (TTL from the controller to the camera), or by the computer when the
  controller asks for a picture. The stage then stands until the computer has done so: on the Pi
  that takes 1 ms, but some 100 ms now and then while the SD card is busy.
- **Time per picture**: the move, the settle time with the light on, and from the trigger on the set
  time or what the camera needs for a picture (exposure and readout) plus 5 ms, whichever is longer.
- **A slow disk** costs time, not pictures: a large area is scanned in parts whose pictures fit into
  the free memory, and the next part begins when they are written.
- **What ends a run**, with the reason: a move that does not arrive, a light that does not switch, a
  trigger that brings no picture for 10 s, a picture that cannot be saved. Pictures that got lost on
  the way leave their places empty and are counted.
- **Z stacks, time points, Pause, Stop.** A stack is relative to the area's height, and a time point
  goes through all areas before the next one begins. Pause lets the stage wait before its next field
  with the light off; a time point that comes due meanwhile begins late. Stop ends all of it.
- **Tested** 2026-12-28 with the FRAME's camera (3072 × 2048, colour, 14 ms) on a simulated
  controller, trigger by the computer: every picture of runs of 120 arrived and was saved. The
  camera was triggered 1 ms after the controller had asked (13 ms at most), at 72 ms per picture
  with a settle time of 20 ms and at 156 ms with the default times. Not tried yet: the FRAME's own
  controller, stage and light, and a trigger cable.

### Strobed: the stage does not stop

With `performanceStrobe` (Output step: "At each field"; Slide Scanner: More settings, "Strobed scan")
the stage travels through each line of fields and a flash of some µs takes each picture
(`strobed_sweep.py`). Sweep, flash and settings are the strobed prescan's
([STROBED_STAGEMAP_WORKPACKAGES.md](STROBED_STAGEMAP_WORKPACKAGES.md)).

- **One light**, which the controller can flash. The length of the flash is its brightness; power,
  exposure and gain of the channel do not set it. Otherwise the scan runs in normal mode and says why.
- **Speed**: the lowest of the stage's own, one field per picture of the camera, and one pixel of blur
  during the flash. With 0.12 µm pixels: 2 mm/s with a flash of 60 µs, 6 mm/s with 20 µs.
- **Focus map and even brightness are used.** The height does not change during a sweep, so a line is
  split where the focus map differs by more than twice the depth of field (2 µm with 20x/0.75). Only the
  fields that were asked for are kept, not the full rectangle.
- **Missing pictures**: a line is scanned again, up to 4 times, for fields without a picture, or with
  one further beside them than the overlap. The first sweeps also measure how late the stage starts.
- **Every picture is placed where it was taken**, in the whole image and in the individual TIFFs. That X is
  worked out from the controller's positions; in the strobed prescan seams were 14 µm off in the middle
  case and 27 at most. For 20x take an overlap of 10 %, and Ashlar when the seams show.
- **A long scan** is as fast as the drive saves: about 1 picture/s on the SD card of a Raspberry Pi with
  6 MP in colour. Before that the memory takes 100 to 200 pictures.
- **Tested** on 2027-01-02 with the FRAME's camera on a simulated controller, trigger by the computer, one
  picture every 67 ms: two scans of 6 × 4 fields, all 24 pictures in their places. Once the camera missed a
  trigger, and a second sweep brought that picture. Not tried yet: stage, focus map and flash of a FRAME,
  and how well the pictures fit together.

## Untested / open

- Ink thresholds are set from synthetic data and the H&E stain vectors; they need
  checking on colour prescans of real pen marks (blue, black, green, red).
- Red ink is not classified (it is close to eosin).
- IHC with DAB (brown) counts as stained tissue; strongly blue counterstains near
  the blue-ink rule have not been tried.
- Pale-tissue growth is tuned on one H&E/DAB slide; very pale sections without any
  stained part are still missed, and a coloured smear touching a section would be
  followed (up to 6 mm).
- Tiles are placed at their stage positions without overlap blending; the
  WellPlate tile overlap defaults to 0 (visible seams at 20x, see above).
- Autofocus on thick sections at 20x picks whichever layer is sharper at each
  point: it needs to keep to one layer (e.g. the peak nearest the region's
  median), or a few Z planes with extended depth of field.
- Scans taken with the June 20x calibration (before 2026-11-29) have mirrored
  tiles and 10 % gaps; they need each tile flipped in Y and placing with
  0.1207 µm/px.
- The joined-area note, the regrown outlines and the brush joining are tested in
  Jest and on the virtual microscope, not yet in a run on the FRAME.
- Find sample is tested on the virtual microscope only; on the FRAME a dirty
  slide showed a dust plane 1.5 mm above the tissue (outside the 20x window).
- At start-up a position reply can read an axis as 0 (X once read 725 µm instead
  of 52309 µm); any later read corrects it, and prescans and runs read the
  position afresh, but the UI showed the wrong X until then.
- Slide Scanner app: tested in Jest and on the virtual microscope only. Open on
  the FRAME: tissue detection on overview-camera pictures (tuned on transmitted
  light prescans; the overview camera sees the slides under room light), the
  clicked calibration's accuracy at the slot corners, the light the overview
  camera needs, and whether a re-homed stage keeps the mapping. The tray map turns
  round with `plateMapRotationDeg` (180) like the plate map; whether it then shows
  the tray as it lies on the FRAME is still to be checked. The plan for checking
  these on the FRAME:
  [OVERVIEW_CAMERA.md](OVERVIEW_CAMERA.md) §6.
