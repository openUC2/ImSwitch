# Stage limits and objectives: the model (decided 2026-12-28)

What ImSwitch knows about the limits of the stage and about its objectives, and where. **Built** on the
branch `feat/protocol-3` as decided; what was checked on the FRAME is in
`docs/HANDOVER_PI_MOTION_STACK.md`. How to use it: `docs/OBJECTIVE_GUARD.md`.

The rules are the code of `imswitch/imcontrol/model/stage_limits.py`, and the examples below its unit
test, `imswitch/imcontrol/_test/unit/test_stage_limits.py`. Neither needs hardware.

Sections 2 and 3 describe what was there before, as the reason for the model. The code they name is
gone. Line numbers are of ImSwitch `261a584f`, UC2-REST `9e8b270` and uc2-esp32 `4db90be7`.

## 1. In short

- **One Z limit**, set by the lens that would touch first, wherever it stands. Every lens may pass its
  focus by half its working distance.
- **One description of what is above the lenses** (the sample's height and tilt, its glass, its
  holder). Later a volume measured by a sensor can feed it too.
- **One record per objective**, which holds everything about that lens.
- **One place that is asked** before a move and by everything that needs a Z range.
- Section 2 says why commit `ba9c6ea4` was as large as it was, section 3 where the values lived before.

## 2. What commit `ba9c6ea4` worked around

"Motor board" means the CAN board that drives one axis; "master" the board on USB that passes commands
on to them. The fixes are the new serial protocol of the hand-over document; this table is the reason
for it.

| # | What ImSwitch did | Because | ImSwitch dropped, once the cause was gone |
|---|---|---|---|
| 1 | Counts a move as arrived only when the board has reported the axis there, and tells UC2-REST to forget its own value before each look | UC2-REST writes the commanded target into `currentPosition` before the command is sent, and keeps it after a failed send or a Stop (`motor.py:971-977`). After a doubtful report it reads the board again and, if no answer comes, stores the commanded target as if the board had reported it (`motor.py:1064`) | `_guardArrived`, `_guardForget`, `_guardCounts`, `_isAt`, the before/after comparison in `_moveDevice` |
| 2 | Reads the board up to four times and needs two readings that agree; distrusts a reading in which two axes have the same step count | Firmware bug: every motor board also took in the position messages of the other motor boards and overwrote its own position with them. 1 to 2 % of the answers carried the turret's position (`docs/FIRMWARE_HANDOVER_CAN_POSITIONS.md`). **Fixed in `bc6d881e` (2026-12-19), on the motor boards, not on the master** | `_guardStandsAt`, `_guardDoubt`, `_guardAlike` |
| 3 | Waits 0.25 s after each command, then reads until an axis no longer changes, to learn that it stands | The board cannot say whether an axis moves: the plain `/motor_get` takes `isRunning` from the master's own driver, which a CAN axis does not update (`MotorJsonParser.cpp:121`). Nothing is sent while an axis moves. Some moves end without any message: one of length 0, one shorter than 10 ms, one refused by an end switch, a Stop of an axis at rest. A motor board that does not answer gives the old value, unmarked (`DeviceRouter.cpp:576`). UC2-REST's `get_position()` returns 0.0 for a lost answer and does not replace a value it already has | `_guardSettle`, `_guardSwitched`, `guardStart` and `_zLost` shrink to one question to the board; `IN_TRANSIT_S` and `AT_REST_S` go |
| 4 | Sends Stop twice, 50 ms apart, and looks after every send whether a Stop came meanwhile | Commands of two threads reach the board in any order: UC2-REST has no lock around "decide and send", and `stop()` is not confirmed. On a motor board one command per axis waits; a later one replaces it (`CANopenModule.cpp:2214-2223`) | The second Stop, `_lastSent`, `_Move.sure`. A Stop counter that a waiting move checks stays (about 10 lines) |
| 5 | Works out where a relative move may end as a range, and waits for earlier commands to get there | The motor board works out the target of a relative move when it carries it out, from wherever the axis is then. A move that cuts another one short starts from where that one was cut (`FAccelStep.cpp:135-138`) | `guardEnds`, `_guardFromHere`, the `relative` flags: ImSwitch sends absolute targets only |
| 6 | Keeps the area of a scan that the board runs on its own until the board's end message, estimates its duration in case that message is lost, and lets the next scan wait | Firmware: a second scan command overwrites the settings of the running scan *before* it checks "already running"; the refusal is only logged and the host gets `return: 1` (`MotorJsonParser.cpp:152-249`). The board cannot be asked whether a scan runs. A Stop of the axes does not end a scan. An end message is dropped when the output queue is full for 100 ms (`SerialProcess.cpp:290`) | The duration estimates, the waiting, `SCAN_ENDS_S`. One flag read from the board stays |
| 7 | Gives the motor boards a range per axis for the gamepad (`BoardLimits.py`, 419 lines) | The gamepad drives the motor boards past ImSwitch. **The firmware has no travel limit:** a `softlimits` command is answered with `return: 1` and ignored (`DeviceRouter.cpp:279-285`); the code went with the move to CANopen (`bfb36657`, 2026-06-11) | All of `BoardLimits.py` and the switch "Limits on the motor board", now. It comes back with the gamepad work |

What stays in `GuardedStage.py` and is not a workaround:

- per axis one range where it may be: a point while it stands, the stretch between start and target
  while it moves, until the board's end message;
- one lock around "check and send", so that two commands at once are checked one after the other;
- the order "lens back first, then sideways" for a move that is only safe that way.

## 3. Where the values lived before

### 3.1 Four bounds on Z towards the sample

| Bound | Stored in | Frame | Set by | Checked in |
|---|---|---|---|---|
| Travel limit `minZ`, `maxZ`, `limitZenabled` | stage `managerProperties` | device | Motor Settings | `PositionerManager.checkTravelLimits` |
| Focus ceiling `focusCeilingZ` with `zTowardSample` | stage `managerProperties` | device | FRAME calibration, step "save" (nearest focus + 300 µm); Motor Settings; set aside by the calibration for its first focus search | `checkTravelLimits`, unless the lens protection is on |
| SiLA `sila2.focusCeilingZ`, `sila2.zTowardSample` | setup block `sila2` | device | by hand | pushed into the stage's ceiling at start (`SiLa2Controller.py:160`) |
| Lens protection: per lens `zPositions` (focus), `workingDistances`, `limitModes`, `limitMargins`, `noseDiameters`, and `objective.guard` (sample points, glass, holder, parked lens, clearance) | setup block `objective`; the holder's 3D model in the user folder | focus: user; sample points and holder: device | Objective page; FRAME calibration (the foci) | `GuardedStage.py` on every move; replaces the ceiling while it is on |

Five more places work out a Z range of their own from these: autofocus (`_zBounds`), find sample (40
steps below the stored focus, 20 above), the focus lock (`setZStepLimit`), the focus slider in the live
view, and the SiLA limits (`maxRelativeZ`, `maxAutofocusRange`).

### 3.2 Four fits of the sample's height

| Where | Fits | For |
|---|---|---|
| `model/aufgaben/focus_map.py` (`FocusMap`) | constant, plane, spline or RBF through focus points | focusing while a scan runs |
| `model/objective_guard.py` (`fit_surface`) | plane through "The sample is in focus here" points | the Z limit over a tilted slide |
| `model/z_leveling.py` (`fit_plane`) | plane through focus points | how far apart the two Z lifts are |
| `FrameCalibrationController._measureTilt` | focus at points spread over the target | the calibration's tilt step |

### 3.3 Four "go back first" heights

`safeDistanceZHoming` (stage, before homing X and Y), `sila2.safeZ` or `safePositionZHoming`,
`objective.guard.turretClearanceUm` (before the turret turns), and `zRetreatUm` of the FRAME
calibration (before it changes the lens).

### 3.4 Five places for an objective's values

| Place | Holds |
|---|---|
| Setup block `objective` | 14 lists side by side, one entry per slot: `pixelsizes`, `NAs`, `magnifications`, `objectiveNames`, `immersions`, `objectivePositions` (turret), `zPositions` (focus), `xyOffsets`, `exposures`, `gains`, `workingDistances`, `noseDiameters`, `limitModes`, `limitMargins` |
| `ObjectiveManager` | a copy of each list, and the writing back |
| `ObjectiveController` | a second copy of seven of them (`_zPositions`, `_pixelsizes`, …) |
| `objective_guard.Lens` | a third form, built from the copies by `_refreshGuard` |
| Setup block `PixelCalibration` | per camera and slot the measured affine, from which the real pixel size and the image flip come. `objective.pixelsizes` is only a fallback for old setups |

### 3.5 Where they are found

| Value | Found by the FRAME calibration (step) | Also set at |
|---|---|---|
| Travel X, Y | `travel` (end switches) | Motor Settings |
| Z direction to the sample | `zdirection` (asks the operator) | Objective page, setup |
| Focus per lens | `objective0`, `objective1` | Objective page ("Use current"), "Store focus" in the live view, `setPositions` |
| Focus ceiling | `save` | Motor Settings, `sila2` block |
| Pixel size and flip per lens | `objective0`, `objective1` | Pixel Calibration page |
| Parcentricity `xyOffsets` | `objective1` | setup |
| Working distance, nose | not found | Objective page |
| Height and tilt of the sample in place | `tilt` (optional); the scan's focus map | Objective page ("The sample is in focus here") |
| Sample holder | not found | Objective page (edges, or a 3D model) |

## 4. The model

Everything stored is in the **device frame** (µm from the home switches), like the travel limits. The
user frame is for showing positions. The model takes the Z offset to be 0, as it is in every setup file.

### 4.1 Three rules

1. **Travel.** Every axis stays inside its travel range.
2. **One Z limit.** Each lens on the turret may pass its focus, towards the sample, by half its working
   distance. Where its front is under the sample holder, it stays 300 µm below the holder instead. The
   limit is the lowest of these over all lenses: it is set by the lens that would touch first, whether
   that one is in the beam or beside it. Going back is always allowed.
3. **Lens back.** The turret turns only with Z at the *retract height* or further back: 2 mm below where
   the first lens would touch, or below the holder if that hangs lower.

Checked is the way of a move, not only its target.

A lens whose working distance is not known may pass its focus by 300 µm, the number of the old focus
ceiling. So there is always a limit as soon as a focus is stored and the Z direction to the sample is
known.

An axis that was not homed since its motor board started may be anywhere in its travel. While that is Z,
it must not approach the sample, and the turret must not turn.

### 4.2 What is above the lenses: one interface

The rules need two things about the surroundings, and nothing else:

| Question | Meaning |
|---|---|
| `lowest(rect)` | how much higher than the reference sample the sample in place lies over this area, at its lowest point there |
| `rim(rect)` | how far the sample holder hangs below the sample over this area; 0 where it is open |

The *reference sample* is the one the foci were stored on. Whatever can answer the two questions can
feed the limits:

| Source | Answers | In the code |
|---|---|---|
| The stored foci alone | flat, open | `Above` |
| **One set of focus points** of the sample in place, with the plane through them | `lowest` | `SampleInPlace`, `Plane`; see below |
| The holder as one rectangle, or as a 3D model | `rim` | `Window`, `HolderMap` |
| A volume measured by a dedicated sensor | both | not there yet; nothing else changes when it comes |

**One set of focus points.** "The sample is in focus here", every autofocus that succeeds, the focus
map a scan measures and the tilt step of the calibration all add to the same points of the sample in
place. The scan focuses with its whole map (`FocusMap`, a spline). The limit uses only the plane through
the points, because one wrong focus result must not lift it:

- a tilt of at most 3°, lowered until no measured point lies on the lens' side, and never above the
  highest point measured;
- one or two autofocus results only lower the limit; what the operator says also raises it;
- an autofocus result more than 200 µm off the others means that another sample is in: the earlier
  autofocus results are dropped, the operator's points stay.

There is one least-squares plane, `stage_limits.fit_plane`; the focus map, the lift levelling and the
calibration use it too.

**The glass.** With its thickness not known, the whole height difference to the reference counts as
glass that may be in the way, so only half of it is given to the lens. With the thickness entered, the
gap is worked out from it.

**"The sample window"**, which the proposal asked about, is the simplest form of the holder: the
rectangle of X and Y in which the lens front is under the opening and not under the frame. It stays,
next to the 3D model, as one of the two ways to answer `rim`.

### 4.3 Examples

A 4x (20 mm working distance, focus at 5000) and a 20x (1 mm, focus at 5600), 38 mm apart on the
turret, +Z towards the sample. These are checks in
`test_stage_limits.py`.

| Situation | Limit | Set by |
|---|---|---|
| Either lens in the beam, level sample | 6100 | the 20x: 5600 + half of 1 mm |
| Sample 400 µm higher, glass not known | 6300 | the 20x, with 600 µm of gap left |
| Level sample seen through a 1 mm slide | 5827 | the 20x, with 454 µm of gap |
| Slide tilted by 10 µm per mm, 20x in the beam | 6100 | the 20x |
| The same slide, 4x in the beam | 5720 | the 20x beside it, where the slide lies 380 µm lower |
| 20x under the holder's frame, 2.8 mm deep | 3500 | the holder |
| Retract height; with that holder | 4600; 3500 | the 20x; the holder |
| A lens without a working distance, focus at 5000 | 5300 | the 300 µm |

A pair can be impossible: with a 40x/0.95 (0.18 mm, focus at 5600) beside a 10x (focus at 5800), the
40x would touch before the 10x is in focus. The model names such a lens (`unreachable()`), and the
Objective page has to show it.

### 4.4 One record per objective

```json
"objective": {
  "slots": [
    {"name": "4x", "magnification": 4, "NA": 0.2, "immersion": "Air",
     "turretA": 0, "focusZ": 5000, "xyOffset": [0, 0],
     "workingDistanceMm": 20.0, "noseDiameterMm": 26,
     "exposureMs": 12, "gain": 0,
     "cameras": {"WidefieldCamera": [[0.86, 0, 0], [0, -0.86, 0]]},
     "calibrated": {"WidefieldCamera": "2026-12-22T09:26:41"}},
    {"name": "20x", "...": "..."}
  ],
  "protect": true, "retractUm": 2000, "glassUm": null, "holder": null
}
```

`cameras` holds the affine from pixels to stage µm that the calibration measures. The pixel size and
the flip come out of it, so they are not stored a second time. Cameras that do not look through an
objective (the overview camera) stay in `PixelCalibration`. While a camera was not calibrated with a lens
`cameras` may hold a plain pixel size (µm) that somebody typed in; rotation and flip are then not known.
`calibrated` says when an affine was measured; a pixel size typed in later removes the date.

The setup file is converted once, when it is loaded (`model/setup_conversion.py`): the 14 lists and the
entries of `PixelCalibration` become records, and the old keys are not written again. A copy of the file
as it was stays beside it (`….json.before-objective-records`).

### 4.5 One `Limits` object

One per stand; the stage manager builds it from what it knows at every question (`GuardedStage.limits`).
Fields: the travel ranges, the Z direction to the sample, the objective records, what is above the lenses
(4.2), the glass, `retractUm`.

| Question | Used by |
|---|---|
| `zLimit(rect, slot)`: the limit over an area, and the lens that sets it | every move; autofocus, find sample, focus lock and the focus slider for their Z range; the SiLA property FocusCeiling |
| `retractZ(rect)`: where the lens is back | lens change, homing X and Y, SiLA's SafeFocusPosition |
| `refusal(where, target)`: why a move must not start | `PositionerManager`, once, for all interfaces |
| `unreachable()`: lenses another lens keeps from their focus | Objective page |

### 4.6 What replaces what

| Before | Now |
|---|---|
| `min<axis>`, `max<axis>`, `limit<axis>enabled` | stay, read into `Limits.travel` |
| `zTowardSample` (stage) | stays, the one place for it |
| `focusCeilingZ` (stage), `sila2.focusCeilingZ`, `sila2.zTowardSample` | gone: `zLimit` |
| The 14 lists of `objective` | `objective.slots` |
| `PixelCalibration.affineCalibrations[camera][slot]` | `slots[k].cameras[camera]` |
| `limitModes`, `limitMargins`, `objective.guard.parkedLens` | gone: half the working distance, for every lens, always |
| `objective.guard.enabled`, `.turretClearanceUm`, `.glassUm`, `.holder` | `objective.protect`, `.retractUm`, `.glassUm`, `.holder` |
| `objective.guard.surface` and its plane fit | the one set of focus points (4.2) |
| `objective.guard.firmwareLimits`, `BoardLimits.py` | gone until the gamepad work |
| `objective_guard.py` (`ObjectiveGuard`, `Lens`, `fit_surface`) | `model/stage_limits.py`; `HolderMap` and the STL reader move there unchanged |
| `safeDistanceZHoming` (relative to where Z stood when ImSwitch started) | gone: homing X or Y takes the lens back to `retractZ`. Homing all leaves Z at its end switch where that is the end away from the sample |
| `sila2.safeZ`, `safePositionZHoming` (-5000 on a FRAME, behind the end switch) | gone: `retractZ`, else the end of the Z travel |
| `zRetreatUm` of the calibration | gone: the turret turns with Z at its end switch |

## 5. What changes for the user

| Before | Now |
|---|---|
| The lens protection is off until someone switches it on; until then the focus ceiling holds | There is one limit as soon as a focus is stored. `protect: false` switches it off for storing a focus after a lens change, and the web app says so for as long as it is off |
| "Half way to the glass", "Own range" or "No limit" per lens | Half the working distance, for every lens |
| A switch for the lens beside the beam | It always counts |
| The limit follows the tilt only after three points were set on the Objective page | It also follows the points an autofocus or a scan's focus map found |
| Focus ceiling in Motor Settings and in the `sila2` block | Gone. SiLA's FocusCeiling shows the limit at the present place |
| "Limits on the motor board" (does nothing on today's firmware) | Gone until the gamepad work |

How the new limit compares, worked out from the formulas and not measured:

- For a lens without a working distance it is never closer to the sample than the old focus ceiling.
- For lenses with one it is the old lens protection's limit. That lies beyond the focus ceiling: 6100
  instead of 5900 in the example of 4.3. Whoever ran with the protection off gets 200 µm more there.

## 6. One calibration

The FRAME calibration is the one routine that finds the values. It writes them into the records and
the `Limits` object only, with one save at the end.

| Step | Finds | Writes |
|---|---|---|
| `zdirection` | Z direction to the sample | `zTowardSample` |
| `travel` | far end switches of X and Y | travel range |
| `objective0`, `objective1` | focus, affine | `slots[k].focusZ`, `slots[k].cameras[camera]` |
| `objective1` | parcentricity | `slots[1].xyOffset` |
| `tilt` | focus points over the target | the one set of focus points |
| `save` | nothing more: the ceiling is no longer a value of its own | the setup |

For its first focus search, before any focus is known, the calibration asks a `Limits` object built
from its own guess (focus guess, working distance). A Z direction that the first focus proves wrong is
corrected at once.

By hand, on the Objective page only: the lens (name, working distance and nose from the lens list),
the glass, "The sample is in focus here", the holder.

## 7. Decisions (user, 2026-12-28)

| Question | Decision |
|---|---|
| Range past the focus | Half the working distance, as the lens protection has it today |
| Which lens limits | One limit, from the more dangerous lens: the one that would touch first, given both foci and working distances |
| Tilt of the sample, glass thickness, the holder's 3D model | Kept. The tilt matters for the focus over the whole sample too, so the limit and the focus share one set of points |
| Z offset | Probably none: the model assumes 0, and the Pi session checks the FRAME's setup first |
| `sila2.focusCeilingZ`, `sila2.zTowardSample` | Go; FocusCeiling is served from the limit, and the change of its wording is fine |
| Travel limits on the motor boards | The firmware has none (all of it is in youseetoo/uc2-esp32). Not now: with the gamepad, later, and never in a way that can lock an axis (hand-over, section 9) |
| Later | An allowed volume measured by a dedicated sensor replaces the sources of 4.2 behind the same two questions |
