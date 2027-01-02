# What changes with serial protocol 3

For everybody who uses ImSwitch, sets it up or writes scripts for it: what is different on the branch
`feat/protocol-3` from `feat/slide-scanner` before it, what is gone, and what was seen and left as it is.

ImSwitch, UC2-REST and the firmware of all boards belong together from now on
([FIRMWARE_VERSIONING.md](FIRMWARE_VERSIONING.md)).
Programs that talk to a board without ImSwitch: `docs/dev/sw/interface/how-to/move-to-protocol-3.md` in openUC2/docs.

## At the microscope

- **Boards with old firmware need an update first.** The web app says so after the start, and "Update now" brings
  all boards up to date, about a minute each. With `"autoUpdateFirmware": true` in the block `uc2Config` of the
  setup it starts without asking.
- **The lens protection is on**, also where a setup had it off. It works once the focus of a lens and the direction
  to the sample are stored; the Objective page says what is missing. Of the bundled FRAME setups only
  FRAME-berry-muscle has the direction ([OBJECTIVE_GUARD.md](OBJECTIVE_GUARD.md)).
- **What did not arrive ends the work.** An experiment, a job or a SiLA command fails with the reason when an axis
  ran into its end switch, was stopped, or did not find its home. Before, it went on, and the metadata had the
  target as the position.
- **The gamepad is locked while a run drives the stage**, and it cannot take an axis that ImSwitch moves (*). The
  triangle button only sends a message; before, it also freed an axis from its end switch and set its position to
  0. Switching a laser with the gamepad leaves the others alone.
- **ImSwitch asks for a homing only when one is needed.** The boards keep the positions and know which axis was
  homed. After a restart of ImSwitch alone there is nothing to ask.
- **Performance mode** saves every picture at its place or says what is missing, and can be paused (*). When a scan
  runs in normal mode instead, the page says why ([SLIDE_SCANNER.md](SLIDE_SCANNER.md)).
- **Backlash is measured, but no move adds it any more.** Before, the position was wrong by the backlash after an
  axis had reversed.
- **A focus map holds for the lens and the area it was measured with.** Before, a map was used again after a lens
  change, and the 20x took its pictures at the heights of the 4x.
- **A focus lock ends when one of its steps is refused**, and the page shows it as off.
- **Z stacks** have the real distance of their planes in the image. In files from before it says 1 µm, whatever the
  distance was.

(*) with `v2026.01.19-4-46` or newer on the main board. An older one refuses it.

## In setup files

Old files are converted when they are read. The first save keeps the old one beside it, as
`<name>.json.before-objective-records`, and an older ImSwitch can only read that one.

| Before | Now |
|---|---|
| one list per value in `objective`: `objectiveNames`, `zPositions`, … | one record per lens in `objective.slots` |
| `PixelCalibration.affineCalibrations` | `cameras` in the record of the lens; `PixelCalibration.cameras` for cameras without a lens |
| `focusCeilingZ`, `limitModes`, `limitMargins`, `guard.enabled` | gone. One Z limit, worked out from the lenses; `objective.protect` switches it |
| `guard.turretClearanceUm`, `guard.holder` | `objective.retractUm`, `objective.holder` |
| `sila2.zTowardSample` | `zTowardSample` of the stage |
| `safeDistanceZHoming` of the ESP32 stage, `sila2.safeZ` | the retract height |
| `backlash…`, `nudgeOnStart` of the stage | ignored |
| `identity`, `host`, `port`, `override_firmwarecheck` of the ESP32 | ignored. `serialport` can be `"auto"`, and a port that the computer does not have counts as that |

## In scripts over HTTP

| Gone | Instead |
|---|---|
| `UC2ConfigController/actDigitalIn` | `getDigitalIn` |
| `UC2ConfigController/setupDigitalOutPin` | the pins are part of the firmware |
| `ExperimentController/startFastStageScanAcquisitionFilePath` | `startFastStageScanAcquisition` returns the path |
| `FocusLockController/setZStepLimit`, `getZStepLimit` | nothing ever read the value; `safety_move_limit` of the PI controller is the largest step |
| `PixelCalibrationController/applyBacklash`, `applyToStage` of `measureBacklash` | |

- A refused motion or Stop is a **409** with `reason` and `message`, an error of the board a **503**.
- `movePositionerXYZ` with `isBlocking` has `end` in its answer: `reached`, `stopped`, `limit` (an end switch),
  `replaced` or `error`.
- `startStageScan` and `startFastStageScanAcquisition` begin where the stage stands when a start is left out. A 0 is
  the position 0 now.
- `startFastStageScanAcquisition` always scans every other row backwards (`isSnakeScan` is gone), and
  `triggerMode="software"` works without a trigger cable.
- `sendTrigger` counts the outputs from 1 to 3, like the other endpoints for them.
- The arguments `timeout` and `is_blocking` are gone where a board is asked: every request waits for its one answer.
- New: `ObjectiveController/stepStoredFocus`, the stored focus and the Z limit in small steps.

## Seen, and left as it is

- `moveToTransportPosition` switches the end switches of Z off. They stay off until ImSwitch restarts, or until they
  are switched on in Motor Settings.
- When every point of a focus map fails, the log says so, and the scan goes on at the height where it started.
- The autofocus keeps the upper 8 of 16 bits of a picture. Of a mono camera with 12 bits that leaves 16 grey levels,
  too few for a dim picture. A colour camera with 8 bits loses nothing.
- `PositionerController/setPositioner` and `enalbeMotors` do nothing with an ESP32 stage. Use `movePositioner` and
  `setMotorsEnabled`.
- A UC2 v4 with the CAN bus cannot update the boards behind it. Each of them is flashed over its own USB port.
- The adapter for Micro-Manager, `uc2canopen` 0.2 and the test pages of the web flasher speak the old protocol.
