# Overview camera hardware: hand-over to the CAD session (FRAME and FRAME-OPM)

Status 2026-12-14. **For:** a Claude session on the Windows machine with Autodesk Inventor,
the FRAME CAD (`TechnicalDocs-openUC2-FRAME/Production_Files/CAD_Files/FRAME_V1.0/`) and
`openUC2-CAD-new`. **From:** the Pi session on a FRAME (software and measurements:
[OVERVIEW_CAMERA.md](OVERVIEW_CAMERA.md)). **Goal:** the facts needed to choose the overview
camera's hardware for the next revision, on the FRAME and on the FRAME-OPM:

- the camera's angle: today's 15° tilt, or straight down (90° to the slides);
- the background under the slides: dark (today), a display or flat LED panel, or an LED strip
  with white surfaces;
- room for calibration marks on the slide holder.

Answers go into the table at the end. The Pi side merges them into OVERVIEW_CAMERA.md
(Appendix A and §8).

## What the Pi session found (2026-12-13/14)

| Finding | Source |
|---|---|
| The webcam (HBVCAM, "Suyin HD Camera") sits in the lamp head's second cube, lens ≈ 75 mm above the slide, tilted 15° towards the objective axis. It gives 1280 × 800 MJPEG at most; exposure, gain and white balance are now fixed by the setup. | CAD (FR110 #0008); rig |
| The height-adjustable diffuser FRAME-6150 (condenser) hid the lower ~45 % of the camera's picture. It was removed on 2026-12-14. | rig |
| With a dark background the glass looks black; the tissue is lit only by stray light. | rig |
| A phone screen placed as a background under a slide gave an even, bright background: the tissue shows as in transmitted light. That is the picture the tissue finder needs. | rig, 2026-12-14 |
| An AprilTag (36h11, id 100) sits on the slide holder at the lowest X/Y corner. The camera sees it with the stage at X 6 / Y 0 mm; within the travel it reaches only the top-left corner of the picture. | rig |
| The software fits lens distortion and the tilt from marks moved by the stage (`model/overview_camera.py`); it cannot correct slides that lie higher or lower than the calibration plane (parallax, requirement G4). | code |
| Microscopy needs the space directly under each slide for the objective column at every XY, so a background there is only possible if it leaves the column free. | CAD (Appendix A of OVERVIEW_CAMERA.md) |

## Ground rules

As in the FRAME skill's Inventor hand-over:

1. **Read only.** Do not save, check in, rename or regenerate any Inventor file. If a question
   needs a model change, describe it instead.
2. Name the source of every answer: file, occurrence path, feature, parameter or measurement.
3. Say how sure you are: `CAD-exact`, `measured in CAD`, `estimated` or `not in CAD`.
4. mm and degrees. Coordinates: x across the slides, +y towards the arm (back), 0 = objective
   axis, z up; give the z of the slide plane (4x focus) of the file you use.
5. Answer for FR120 first, FR110 where it differs; for the FRAME-OPM name the assembly.
6. No names of customers or outside people.

## Questions: FRAME

| ID | Question |
|---|---|
| OC1 | **Without the condenser.** With FRAME-6150 removed, what is the lowest fixed part above the slides, and at which z? Does anything else in the lamp head (lamp cube, asphere holder, laser lid) cut the camera's line of sight to the slots? |
| OC2 | **Straight-down camera in cube 2.** Can a UVC board (≈ 38 × 38 mm, M12 lens, ≈ 20 mm deep) look straight down from cube 2, lens centre at y ≈ +40…+50, lens front ≤ 77 mm above the slide? Give the free volume in cube 2 and the field edge on the slide for a 60° and an 80° diagonal field. Describe the insert that would replace PRT-2078 (metal alignment faces per requirement M3). |
| OC3 | **Longer working distance.** Requirement G4 (≤ 50 µm shift for a slide 0.15 mm higher or lower) needs ≥ 95 mm from the lens to the slide for a 45 × 43 mm field. Is there a place higher in the head or on the arm where a straight-down camera could sit 95–165 mm above the slide, and what would it see past the lamp cube? |
| OC4 | **Display or LED panel under the slides.** For each place, give the free volume and its distance below the slide: (a) the floor behind the objective slider (Appendix A: x ±45, y +30…+82, ≤ 14 mm high); (b) the floor in front of it (x ±45, y −78…−22); (c) a third position on the objective slider, beside the objectives; (d) any fixed place where a 5–7" display (≈ 150 × 70 × 8 mm) could lie under the slides without blocking the objective at any XY. |
| OC5 | **LED strip and white surfaces.** Where could an LED strip (8–10 mm wide) run low inside the stand to light the floor and the slider top, and which surfaces seen through the slides could be white (slider top, floor, the insides of the stage plates)? Cable route to the electronics box. |
| OC6 | **Sight lines.** For the camera of today (lens at (0, +50, +75) above the slide, tilted 15° towards the axis) and a straight-down one at (0, +40, +77): which stand part is seen through each part of each slot, at the stage's travel ends and in the middle? A drawing like Appendix A's section is enough. |
| OC7 | **Marks on the slide holder.** Where can small marks (AprilTags, 8–15 mm square, printed or engraved) sit on the slide holder, at the height of the slide's tissue plane or with a known offset from it, so that the stage can move each mark across much of the camera's picture? Today's tag at the low X/Y corner reaches only one picture corner. Candidates: along the front and back edges, between the slots. Give the holder's free surfaces and their z. |
| OC8 | **The slide plane.** Height of the tissue plane (slide underside, coverslip down?) relative to the holder's top surface, per slot; the spread from the holder's tolerances (G4 assumes 0.15 mm). |

## Questions: FRAME-OPM

| ID | Question |
|---|---|
| OP1 | Which FRAME-OPM assembly is current: `FRAME_OPM/OPM - 100^6 - Andor/Toupcam/Tucsen`, `tmp_OPM.iam`, or `FR110 - 1003 - Substructure 1 shift OPM` and its FR120 twin? Does it keep the lamp head FRAME-6102 with its second cube for the overview camera? |
| OP2 | What fills the space under the slides in the OPM variant (the 0.7x telecentric lens on the axis, the R75/R80 arc rails, the LZ25 Z stage, the 50° camera adapter, the light-sheet creator)? Are the floor areas of OC4 (a) and (b) free there? |
| OP3 | Is anything above the sample in the OPM variant (light-sheet optics, covers) in the overview camera's line of sight, or does it take cube 2? |
| OP4 | The sight-line check of OC6 for the OPM variant, and OC7/OC8 if its slide holder differs. |
| OP5 | If cube 2 is taken: where else could an overview camera look at the slide tray on the FRAME-OPM (straight down or tilted), with its free volume? |

## Answer format

| ID | Answer | Unit | Source (file › occurrence › feature) | Certainty |
|---|---|---|---|---|
| OC1 | Lowest part without 6150: … at z … | mm | FR120 - 0000 › … | measured in CAD |
