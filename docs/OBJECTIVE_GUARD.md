# Lens protection

Keeps the front lens away from the sample and its holder. A 20x/0.75 has about 1 mm of working
distance, a 4x about 17 mm, so one Z limit for all lenses either lets the 20x through the slide or
stops the 4x too early. With the lens protection every objective has its own limit, and every stage
move is checked against it before it starts.

Off by default. Switched on and off on the **Objective** page.

## Setting it up

1. Open the Objective page. Each lens is drawn with its working distance and the range it may use.
2. Set the working distance (WD) and the width of the front of both lenses. "Choose lens…" fills
   in typical values; compare them with the engraving on the lens.
3. Set the focus of both lenses: focus with the lens in the beam and press "Use current" beside
   "In focus at Z", or run the FRAME calibration.
4. Say which Z direction leads to the sample, if it is not known yet (the FRAME calibration finds it).
5. Switch "Protect the lenses" on. It refuses, and says why, while something is missing.

With each new sample: focus on it with the low magnification and press **"The sample is in focus here"**
under "The sample". One or two points give its height, three or more its tilt. All lenses' limits
move along, but never past the highest point measured: on a tilted slide, measure its far end too.
Taking the sample out (transport position, or "Another sample is in") forgets these points.

After another lens or another holder was fitted, the stored foci are wrong by the difference and the
limits with them. A FRAME calibration finds the new focus as long as it lies within the old limits. If
it is refused, switch the protection off, focus by hand and look at the lens while doing it, store the
focus, and switch it on again.

## What is allowed

`s = Z` counted towards the sample; numbers in µm.

| | |
|---|---|
| gap | the working distance; less when the sample is seen through glass of known thickness. With unknown glass, the whole height difference to the stored focus counts as glass |
| contact | focus + height of the sample + gap |
| allowed past the focus | "Half way to the glass": half the gap. "Own range": the number set, never closer than 100 µm to contact. "No limit" |
| under the holder | contact − rim depth − 300, where the front of the lens overlaps the holder |
| clear height | contact − 2000 (`turretClearanceUm`), or lower if the holder or half the gap asks for it. Below it the turret may turn and XY may go anywhere |

The lens beside the beam counts too (`parkedLens`): Z brings both lenses closer to the sample, and a
4x that uses its 17 mm would push the 20x into the slide.

Checked is the way, not just the target: XY and Z of one command run side by side, so every place
between start and target has to be free. Where only an order makes it safe, ImSwitch goes back first
and then sideways. Going back is always allowed. A jog ends at the limit. After Stop, an end switch or a
stall, ImSwitch asks the board where the lens stands; what was still to come (the way sideways, the
turret, Z back up) is left out. Stop also calls off a move whose check is still waiting for the
board, and letting go of a jog button calls off the jog.

When it begins to work (switched on, or ImSwitch starts with it), ImSwitch asks the board where the
axes stand. Until the board has answered, only going back is allowed.

A scan that the motor board runs on its own counts with its whole area until the board says that it
has ended. The next one waits for that: the firmware would use the steps of the new scan for the one
still running.

Changing the objective: Z back to the clear height, the turret, then Z up to the focus. If the new
lens would come too close there, it stays back and says so.

While it is on, it replaces the one limit for all lenses (`focusCeilingZ`). While it is off, that one
counts as before.

## The sample holder

"The sample holder" on the Objective page: drive the optical axis to the edges of the window and
press that side's button, or put a window of known size around the present place ("Middle is here").
The map shows how high the lens in the beam may go where.

Instead of a window, the underside of the holder can come from a 3D model (STL in mm, placed with its
middle where the optical axis is). It becomes a height map in 1 mm steps, kept in the user folder
(`objective_guard/holder.npz`).

## The gamepad

The gamepad talks to the motor boards directly, past ImSwitch. "Limits on the motor board" (More
settings) gives the boards the limits too. This needs uc2-esp32 firmware with soft limits
(`motor/SoftLimit.h`) on the CAN master **and** on the motor boards; ImSwitch asks and shows whether
they can. Without it, the gamepad is not limited.

A board only knows a range per axis, so ImSwitch sends one in which every combination is safe: either
the window with Z up to the lowest limit in it, or Z below the clear height and XY free. With the
gamepad the way out of the window is therefore: Z back, to the edge of the window, wait two seconds,
on. ImSwitch widens the range just before its own moves (`BoardLimits.prepare`) and takes the ranges
back when it ends.

## What it cannot do

* It knows the sample only from the stored foci and the points measured on it. A thicker slide put in
  without telling it ("The sample is in focus here", or transport) can be hit within the allowed range.
* Before Z was homed, its position means nothing: until then Z moves towards the sample and lens
  changes are refused, and with the sample holder considered also moves in X and Y.
* It counts in the stage's µm, the working distance is in real mm. A Z step size that is set too large
  makes the limits stricter than shown, one that is set too small makes them unsafe: check the step
  size (move Z by 1000 µm and measure) before relying on it.
* Homing Z ignores it (it leads away from the sample on a FRAME; where it does not, it is refused).
* Moves of the board's own scripts and of other hosts are only covered by the limits on the board.

## API (`/api/ObjectiveController/…`)

Lengths in µm, user frame, unless named mm.

| | |
|---|---|
| `getObjectiveGuard` | the whole state: on/works/why not, per lens focus, range, limit; the limit here and how far it is; surface; holder; board |
| `setObjectiveGuardEnabled(enabled)` POST | 409 with `{reason, message}` while something is missing |
| `setObjectiveGuardSettings` POST | `parkedLens`, `turretClearanceUm`, `zTowardSample`, `firmwareLimits`, `holder` |
| `setObjectiveParameters(objectiveSlot, …)` | `workingDistance` (mm), `noseDiameter` (mm), `limitMode` auto/custom/off, `limitMargin` |
| `getObjectiveLibrary` | the lenses to choose from |
| `addObjectiveGuardPoint` POST `{glassUm}` | the sample is in focus here |
| `clearObjectiveGuardSurface` POST | another sample |
| `teachHolderEdge(edge)` POST | `xMin`, `xMax`, `yMin`, `yMax`, `centre` |
| `setHolderModel`, `clearHolderModel` POST | the holder's underside from an STL |
| `getObjectiveGuardMap(slot, nx, ny)` | the limit over the travel, for drawing |
| `retractObjective` POST | Z back to the clear height |

A refused move is **409** `{reason: "objectiveGuard", message}`; the signal `sigObjectiveGuardChanged`
carries the state after each change, `sigStageLimit` the refusals.

Setup file: `objective.workingDistances`, `noseDiameters`, `limitModes`, `limitMargins` (per slot) and
`objective.guard`. The points measured on a sample are not stored.

## Code

`model/objective_guard.py` geometry · `managers/positioners/GuardedStage.py` checks before each move ·
`managers/positioners/BoardLimits.py` limits on the motor boards ·
`controllers/objective_guard_api.py` endpoints · `frontend/src/components/objective/` Objective page.
Tests: `_test/unit/test_objective_guard.py`, `test_objective_guard_api.py`, `test_board_limits.py`,
`test_objective_guard_board.py` (random commands from many threads against a simulated motor board).
