# Overview camera for the FRAME slide scanner: requirements

For whoever designs the optics and mechanics of the overview camera. Status 2026-12-13.
"CAD" marks numbers from the FRAME model; the rest come from the ImSwitch code or are
worked out here. Nothing on this page has been measured on new hardware yet.

## Why a new camera

The Slide Scanner app ([SLIDE_SCANNER.md](SLIDE_SCANNER.md)) starts with a picture of the
slide tray. It finds the tissue sections on that picture and scans only those through the
objective. The picture comes either from a prescan through the objective (minutes per tray)
or from the overview camera (seconds). The software for the camera is in place; the camera
is not. Today a USB webcam in the lamp arm looks down at the stage at an angle:

- 640 × 480 or 1920 × 1080 px, depending on the unit. One pixel covers 0.08–0.38 mm, and
  the size changes across one picture because of the angle, so small biopsies and labels
  are lost.
- Auto exposure is the default (manual works only through V4L2), and the lamp's glare is in
  the picture.
- Through the slide it sees the objective and the stand, which look different at every
  stage position.

## How the software uses it

- The camera is fixed to the stand, and the stage moves the tray under it. One homography H
  maps a pixel to a stage position: `stage = H(pixel) + (S − S_cal)`, where S is the stage
  position of the picture. H is fitted once, from at least 4 known points: slot corners
  clicked in the app, or the FRAME calibration.
- If one picture does not show the whole tray, the software moves the stage and takes more
  pictures with 15 % overlap. It stitches them in stage µm.
- The result, at 50 µm per pixel, goes to the same tissue finder as the objective prescan.
  The finder expects **transmitted light**:
  - clear glass is bright and even;
  - tissue is darker, with an optical density above 0.03 (about 7 % darker than the glass);
  - stained tissue is coloured.

  It keeps pieces from 0.5 mm² and adds 0.4 mm around each section before planning the
  fields.
- The camera can be any detector ImSwitch drives, named in the setup
  (`experiment.overviewCameraName`). After each stage move, the software takes the second
  new frame of the live stream.

H describes a plane, seen from a fixed place through a lens without distortion. Lens
distortion, a camera that moves, a changed focus and a slide at another height all show up
as position errors, so the hardware has to keep them small.

## Requirements

MUST: the app does not work well without it. SHOULD: wanted, can come later.

| # | | Requirement | Target | Why |
|--|---|--------------|---------|--------|
| | | **Picture** | | |
| P1 | MUST | Pixel size at the slide, everywhere in the field | ≤ 30 µm | a sharp 50 µm tray picture; pieces of 0.5 mm² |
| P2 | MUST | Resolution, centre and corners | 10 lp/mm (USAF group 3, element 3) | matches P1 |
| P3 | MUST | Depth of field | ≤ 50 µm blur over ±0.5 mm | slide, coverslip and holder tolerances |
| P4 | MUST | Colour sensor (Bayer RGB), white balance fixed | | colour tells faint eosin from glass and marker ink from tissue; the user sees the tray in colour |
| P5 | MUST | Linear signal: manual exposure, gain and white balance; no auto modes, gamma, sharpening or noise filter | 8 bit or more (10–12 better) | the finder works on log intensity ratios |
| P6 | MUST | Looks straight onto the slide, from above or below | ≤ 5° tilt | an angled view changes the pixel size across the field (about 3× today) |
| | | **Position** | | |
| G1 | MUST | Every part of the tray can be brought into view | view centre ≤ ½ field from the objective axis, in X and in Y | the tray fills the stage travel (see below) |
| G2 | MUST | Position error from overview pixel to stage, anywhere on the tray | ≤ 100 µm rms, ≤ 200 µm max | the scan adds 0.4 mm around each section |
| G3 | MUST | Lens distortion left after fitting H | ≤ 50 µm rms (about 0.1–0.2 %, depending on the field) | the software does not correct distortion |
| G4 | MUST | Parallax for a slide 0.15 mm higher or lower | ≤ 50 µm: working distance ≥ 3 × half the field diagonal, or object-side telecentric | a non-telecentric lens sees a higher slide larger |
| G5 | MUST | The camera stays put: drift over 8 h (room ±3 K), and after refitting it or moving the lamp arm | ≤ 30 µm at the slide | otherwise recalibrate |
| G6 | MUST | Focus and aperture locked | no ring a user can turn | refocusing changes the scale |
| | | **Light** | | |
| L1 | MUST | Diffuse backlight on the other side of the slide from the camera, filling the field as the camera sees it | | the finder needs bright glass behind the tissue |
| L2 | MUST | Evenness over any one slide | ±3 % | the tissue threshold is 7 % |
| L3 | MUST | White LED (phosphor), CRI ≥ 80, DC or PWM ≥ 20 kHz | stable to ±1 % during a capture | H&E colours; PWM makes bands with a rolling shutter |
| L4 | MUST | Switched and dimmed from ImSwitch, on a FRAME light channel (CAN) | | the capture switches it |
| L5 | MUST | No light source or its mirror image in the field; little room light | room light ≤ 2 % of the glass signal | glare hides tissue (today) |
| L6 | SHOULD | Diffuse light on the label side | | a label picture with each scan, barcodes later |
| | | **Camera** | | |
| C1 | MUST | A driver ImSwitch has, on the Pi 5 (Linux arm64) | HIK preferred (the main camera's SDK) | no new driver |
| C2 | MUST | Live stream at full resolution | ≥ 2 fps; rolling shutter is fine, no trigger needed | the stage stops for each picture |
| C3 | MUST | Told apart from the main camera | its own serial number | two cameras of one model must not swap at boot |
| C4 | MUST | Heat | ≤ 2 W, not on the stage, the sample plate or the objective | focus moves about 1.7 µm per K (model) |
| | | **Mechanics** | | |
| M1 | MUST | Fixed to the stand, not on the stage and not in the drawer | | the software's model |
| M2 | MUST | Stays clear of the transmitted light path and of the full XY travel and Z range, with the slide holder (12.5 mm high) and the laser lid (23 mm) on the plate | | the FRAME stays a general microscope |
| M3 | MUST | Parts that hold the alignment are metal | | printed parts creep and soften |
| M4 | MUST | Locking connector; the cable clears everything that moves | | |
| M5 | SHOULD | A cleanable window if the lens faces up | | dust |
| | | **Speed** | | |
| S1 | SHOULD | 4-slide tray, from click to picture | ≤ 15 s, so about 6 pictures at most | |

Besides HIK, ImSwitch drives ToupTek, Basler, Allied Vision, Daheng, The Imaging Source,
Raspberry Pi CSI cameras and UVC webcams. UVC works only if exposure and white balance can be
fixed.

## Field size and placement

The tray (four slides, 121 × 78 mm with margins) nearly fills the stage travel
(127.9 × 88.0 mm, CAD): only 3.5 mm (X) and 5 mm (Y) are left on each side. A camera that
looks at a point d away from the objective axis reaches the far end of the tray only if half
its field is at least d, in X and in Y (G1). X runs across the slides, Y along them.

| Field at the slide (X × Y) | Pictures per tray / slide | Pixels at 30 µm | View centre from the objective axis (X / Y) | Working distance for G4 |
|---|---|---|---|---|
| 45 × 43 mm | 6 / 2 | 1500 × 1430 (2.1 MP) | ≤ 22 / 21 mm | ≥ 95 mm |
| 66 × 86 mm (two slides) | 2 / 1 | 2200 × 2870 (6.3 MP) | ≤ 33 / 43 mm | ≥ 165 mm |
| 125 × 82 mm (whole tray) | 1 / 1 | 4170 × 2730 (11.4 MP) | ≤ 62 / 41 mm | ≥ 225 mm |

Room around the slide (CAD):

- The underside of the lamp head is about 75 mm above the slide.
- On the axis, the brightfield diffuser hangs down to about 42 mm above the slide.
- The front lens of the 4x objective is at least 13 mm below the slide.
- Z lifts the slide over 7.2 mm (+1.3 to +8.5 mm).

Options we see (not decisions):

| Place | For | Against |
|---|---|---|
| Below the slide, beside the objective, looking up; a large diffuser in the lamp head | transmitted light, as the tissue finder expects; the labels face this side (slides lie coverslip-down) | little room; the objective may block part of the view; the lens faces up |
| On the objective slider as a third position, driven onto the axis like an objective | d = 0, so any field size works; the lamp is the backlight | longer slider travel; a larger diffuser; working distance about 50 mm (distortion, parallax) |
| In the lamp arm, looking straight down (where it is today) | room; no dust | nothing can light the slide from below, so only reflected light: that needs a new tissue finder, and the labels are seen from behind |

## What the software adds, depending on the design

- Every overview is taken at one fixed Z of the sample plate, the Z used for the calibration.
  Any non-telecentric lens needs this; it is not done yet.
- The capture switches the overview light (today the app uses whatever light is on).
- A flat-field from an empty slot, if L2 is only met with one.
- A fixed mask for pixels that are always blocked, for example by an objective.
- A distortion correction from a grid slide, if G3 cannot be met.
- Cropping the label and reading its barcode, once labels are visible.

## Acceptance tests

| # | Test | Pass |
|--|------------|-------|
| T1 | USAF 1951 target at the slide plane: field centre and four corners | group 3, element 3 resolved |
| T2 | Calibrate, then put dot-grid or pinhole slides in all four slots. For ≥ 20 points per slot, compare the overview position with the position found through the 4x objective | ≤ 100 µm rms, ≤ 200 µm max |
| T3 | T2 again after 8 h, after homing, and after refitting the camera or moving the lamp arm | shift ≤ 30 µm |
| T4 | Clean blank slides in all slots | glass level within ±3 % per slide; within ±1 % between two captures |
| T5 | Four H&E slides (a needle biopsy, a faint section, one with marker pen), tissue finder unchanged | every piece ≥ 0.5 mm² found; the pen marked as ink; no glass edge or label taken for tissue |
| T6 | Tray overview, from click to picture | ≤ 15 s |
| T7 | SHOULD: a label with a DataMatrix of 0.25 mm modules and 2 mm handwriting | readable in the picture |

## Open points

- Above or below the slide? The backlight goes on the other side.
- We assume the slides lie coverslip-down in the holder (the objective looks through the
  coverslip), so tissue and label face down. Please confirm.
- Can the overview backlight also be the brightfield diffuser? A larger diffuser raises the
  illumination NA of the microscope.
- The 0.15 mm in G4 is an estimate (holder, slide, coverslip). The drawings may give a better
  number.
