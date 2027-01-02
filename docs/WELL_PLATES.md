# Well plates on the plate map

The WellPlate app (Multi-dimensional acquisition) draws the stage and what lies on it. For a
well plate it needs to know where the plate is: which stage position is the centre of A1, and
how the plate is turned. This page explains how that is measured once per plate type and how
wells then become scan positions, in the UI and over SiLA.

## Picking a plate

The **Layout** picker has two groups:

| Group | What | Where the wells are |
|---|---|---|
| Holders | Blank, 4 Slide Heidstar, Ropod, DEP Chip | Fixed stage µm (built into the UI) |
| Plates, slides and dishes | Every labware definition the backend knows (`imswitch/imcontrol/model/labware/definitions`): Corning 6–384, Greiner 96, ibidi 8-well, 35 mm petri dishes (whole, or with a 14 or 21 mm window), ... | Computed by the backend from the plate's placement (`getPlateLayout`) |

The Opentrons-style labware panel that used to sit above the map is gone: its well patterns,
condition labels and sub-position grids are now options of the Well tool.

## Three coordinate levels

| Level | What | Set by | Changes |
|---|---|---|---|
| Motor steps | the driver's step counter (device frame, µm = steps × `stepsize`) | homing: zero at the end switch | every homing |
| Stage µm | what ImSwitch shows and moves to: device position minus the stage offset | the FRAME calibration (via step, `setStageOffsetAxis`) | rarely; every position stored in stage µm then names another place. Travel limits, the loading and the transport position are kept in motor positions and stay |
| Plate | where a plate lies on the stage (placement, below) | **Place plate**, SiLA `SetPlateOrigin` | per plate type, any time |

Placing a plate never changes the stage coordinates. On a plate, the plate map's right-click
"*W* is centred now" places the plate as well. Only on a holder layout (Heidstar, Ropod, ...) does
right-click "We are here (shift stage coordinates)" rewrite the stage offset, after a confirmation.

## Map orientation

ImSwitch's plate map draws stage X to the right and stage Y down: the stage origin is the top
left corner. Homing should put it where a plate's A1 lies, back left as seen by the user: then
+X runs to the right and +Y towards the user, and plates look on the map the way they lie.

A FRAME setup that homes X and Y at the front right (`homeDirectionX/Y: 1`,
`stepsizeX/Y: -0.3125`, as the bundled FRAME setups do) shows every plate turned by 180°. Swapping both
(`homeDirectionX/Y: -1`, `stepsizeX/Y: 0.3125`) moves the origin back left. Everything measured
in the old direction is then turned with it: the stage offset and travel limits (run the FRAME
calibration again), plate placements, saved positions, the transport and loading positions
(save them again), and the camera calibration (both image axes flip: negate the stored
matrices, or calibrate again).

For a stage whose origin cannot be moved, **Layers → "Turned round: stage origin at the bottom
right"** turns the map instead. It is saved for the instrument (`experiment.plateMapRotationDeg`
in the setup, `setPlateMapRotation`), not per browser. Stage coordinates do not change; only the
drawing turns, and labels stay upright.

```mermaid
flowchart LR
  P["Plate, as it lies<br/>(A1 top left)"] -->|placement:<br/>a1 + R(angle)| S["Stage µm"]
  S -->|map rotation<br/>0 or 180°| M["Plate map"]
```

## Placing a plate (once per plate type)

Labware definitions say where each well is on the plate (Opentrons JSON, µm, y towards row A).
The **placement** puts the plate on the stage (`model/labware/placement.py`):

    stage = a1 + R(angle) · (x − x_A1, y_A1 − y)

`a1` is the stage position of A1's centre, `angle` the plate's rotation (0°: A1 at the stage
origin corner with rows along +Y; 180°: turned round). Until a plate type is measured, it lies
in its footprint at the stage origin, turned like the map.

**Place plate** (the line under the toolbar) measures it:

1. Centre the first well (A1) in the camera image (Camera feed tab, or the picture-in-picture
   over the map) and press **Set: centred now**. That fixes the position; the angle stays as
   measured before, else the map's.
2. Centre a well far from it (the last one, P24 on a 384-well plate) and press **Set** again.
   That measures the angle. Two wells whose distance does not match the plate (a misnamed well)
   are refused.
3. Wells larger than the field of view: drive to three points on A1's rim and press **Rim
   point** each time; the circle through them gives A1's centre (and its diameter as a check).

**Go to** drives the stage to where the placement puts a well, to check it, at the plate map's XY
speed (the XY speed selector), like a click in Move mode. **Forget measurement** returns to the
default. The placement is saved in the setup
(`experiment.platePlacements`), so the map, typed well lists, experiments and SiLA all use the
same one.

## Choosing wells

With the **Well** tool, click or drag over wells, or type them under the map ("A1:P24, C, 12":
wells, ranges, rows, columns, `all`) and press **Add wells**. Each well becomes one position:

| Per well | Scan |
|---|---|
| Centre | One field at the well's centre |
| Grid | n × n fields around the centre; the field of the objective in place at Start sets the pitch, with the tiling overlap |
| Whole well | The well's circle (or rectangle) tiled; **Coverage** (%) scans a centred share of the well's area instead (Squid's well coverage: the radius, or each half side, times √(coverage/100)) |

Under the Coverage field the map shows the size of that area and how many fields the objective
in place takes for it (first well of the layout, with the tiling overlap). When the
illumination does not light the whole well (the 384-well plate on a FRAME), a lower coverage,
Centre or a small grid avoids dark edge fields. **Condition** labels the wells added (it goes into the
region metadata). Each well is one scan region: one OME-Zarr / stitched image per well.

## Over HTTP and SiLA

| HTTP (`ExperimentController`) | SiLA (`ExperimentController` feature) |
|---|---|
| `getPlateLayout(load_name)`, `getPlateWells(load_name, wells)` | `MoveToWell(labware, well)` |
| `setPlatePlacement` (POST: `wells` or `rim_well` + `rim_points`) | `SetPlateOrigin(labware, well)`, `SetPlateOrientation(labware, well)` |
| `getPlatePlacement`, `resetPlatePlacement` | `CalibratedLabware` |
| `getPlateMapRotation`, `setPlateMapRotation(degrees)` | |
| scan positions from the UI | `ImageWells` (centre), `ScanWells(fields_x, fields_y, overlap)` |

None of the placement calls moves the stage. SiLA requires a measured placement
(`PlateNotCalibrated` otherwise); a plate origin taught over SiLA before December 2026
(`sila2.plateOrigins`) is read as A1's position.

## Aufgaben jobs

A job's `well_plate` resource holds a useq plate plan (plate type, selected wells, A1 and a
rotation). useq runs a plate's rows towards −Y, the plate map and the FRAME towards +Y; read
with useq's convention every well but A1 landed mirrored, and no rotation undoes a mirror. Jobs
therefore place wells like the plate map (`model/aufgaben/plates.py`), as the resource's
`placement` says:

| `placement` | Wells from |
|---|---|
| `stage` (default) | The plate placement of this microscope when the job runs (Place plate, SiLA), else where the plate map draws the plate |
| `plan` | The plan's `a1_center_xy` and `rotation`, columns along +X and rows along +Y |

`getAufgabenWellPlate(load_name, wells)` fills A1 and the rotation from the placement and takes
typed wells. In the Aufgaben app the resource has its own editor: plate, wells, where the wells
are, and the A1 and angle it holds. A whole useq sequence with a plate plan (the `mda` step,
`importAufgabenUseq`) is placed the same way; the points inside a well keep their offsets.

## Stage Map

The Stage Map app turns with the plate map: when the map is turned round (Layers), the Stage
Map shows the stage the same way, and double-click, drag and the arrow keys follow it.
