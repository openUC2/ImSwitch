# Pixel size, rotation and flip of a camera

How a camera's picture lies on the stage: what is measured, where it is kept, who uses it, and
how to get a good calibration. The code is `PixelCalibrationController` (storage, endpoints, the
run) and `camera_stage_mapping/affine_stage_calibration.py` (the mathematics). The calibration of a
whole FRAME, which does this for every lens, is in `FRAME_CALIBRATION_HANDOVER_PI.md`.

## The matrix

A calibration is one 2×3 matrix from pixels to stage µm:

```
stage_x = a11 * pixel_x + a12 * pixel_y + tx
stage_y = a21 * pixel_x + a22 * pixel_y + ty
```

The pixels are those of the camera's raw picture, before any flip. From the matrix come
(`signed_scales`):

- the pixel size: the length of each column in µm per pixel; the camera gets the mean of the two,
- the flip: a negative `a11` is a flip in X, a negative `a22` one in Y,
- the rotation that is left, a few degrees for an aligned camera. A camera that is turned by about
  90° cannot be described by flips.

`tx` and `ty` are close to 0 and not used.

## Where it is kept

In the setup file, in the record of the lens the camera looks through:

```json
"objective": {"slots": [
  {"name": "4x",  "cameras": {"WidefieldCamera": [[0.5982, 0.0011, 0.0], [-0.0009, 0.5941, 0.0]]}},
  {"name": "20x", "cameras": {"WidefieldCamera": [[0.1216, 0.0002, 0.0], [-0.0002, 0.1199, 0.0]]}}
]}
```

- A camera without a lens (the overview camera, every camera of a stand without objectives) has its
  matrix in `PixelCalibration.cameras`, in the same form.
- A single number instead of a matrix is a pixel size that somebody typed. The pictures get that
  scale, the flip stays as it is, and the camera does not count as calibrated. A size typed for a
  lens that is calibrated scales its matrix.
- The quality numbers of a run are shown for the decision to keep it and are not stored.
- Files from before December 2026 (`PixelCalibration.affineCalibrations["<camera>::<slot>"]`) are
  converted when they are read (`model/setup_conversion.py`).

## Who uses it

`PixelCalibrationController` gives every camera its pixel size and its flip (`setPixelSizeUm`,
`setFlipImage`) at start, after a lens change and after a calibration. Scans, snaps, their metadata,
stitching and the field of view of a lens ask the camera; nothing else keeps a pixel size.

The flip belongs to the camera and its light path, so the calibrations of all lenses must agree on
it. If they do not, one of them is wrong, and its stitched scans have every tile mirrored: there is
a warning at start, in the calibration tab, and as `flipWarnings` in `getAvailableDetectors`.

## Endpoints

All under `/PixelCalibrationController/`. `objectiveId` is the slot as text, `"0"` or `"1"`; left
out it is the lens in the beam. Errors come as `{"success": false, "error" or "message": …}`.

| Endpoint | |
|---|---|
| `POST calibrateStageAffine` | starts a run in the background: `detectorName`, `objectiveId`, `stepSizeUm` (100), `pattern` (`cross` or `grid`), `nSteps` (points per side of the grid), `backlashUm`. **Moves the stage** in X and Y |
| `GET getCalibrationProgress`, `POST stopPixelCalibration` | the step it is at; ends it |
| `GET getPendingCalibration`, `POST applyPendingCalibration`, `POST discardPendingCalibration` | a result waits until somebody accepts it, if needed with corrected pixel sizes |
| `POST manualPixelSizeCalibration` | the pixel size from the same feature clicked before and after a known move |
| `POST manualFourPointCalibration` | the whole matrix from one such pair in X and one in Y |
| `GET getCalibrationData`, `POST setCalibrationData`, `GET deleteCalibration` | the stored matrix |
| `GET getPixelSizeUm` | pixel size and signed scales of a calibrated camera |
| `GET getAvailableDetectors`, `GET getCalibratedDetectors` | the cameras and which lenses are calibrated for them |
| `POST resetDetectorFlip` | flip off, for clicking on the raw picture |
| `POST measureBacklash` | the play of one axis, for information. **Moves the stage** |

## A good calibration

The run takes a picture, moves by known steps, and measures by how many pixels the picture shifted
(phase correlation against the first one, slow brightness changes filtered out). A least-squares fit
gives the matrix; points further off than three times the usual error are left out.

- **Sample**: in focus, with fine structure over the whole field, evenly lit, not overexposed.
- **Step**: 10 to 20 % of the field of view: about 100–150 µm with a 10x, 50–100 µm with a 20x,
  25–50 µm with a 40x.
- **Pattern**: `cross` is fast (one step to each side); `grid` with 3 × 3 points or more is better
  when the result will be used for stitching.

The result is refused as unreliable (`validation_ok` in the metrics) when the error (`rmse_um`) is
above 10 µm, the mean correlation below 0.2, the condition number above 100, or fewer than 4 points
are left. A good one has an error below 1 to 2 µm and a correlation above 0.3 to 0.5.

| What you see | What to check |
|---|---|
| large error | focus, structure in the sample, a smaller step, a loose stage |
| low correlation | light, contrast, another place on the sample |
| X and Y sizes differ by more than about 2 % | step size of the stage axes (`stepsizeX`, `stepsizeY`) |
| more than about 10° rotation | turn the camera back in its mount, then calibrate again |
| "< 1 px image displacement" | the stage did not move, the picture did not change, or there is nothing to see |
