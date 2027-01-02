# Lens protection: the Z limit

Keeps the front lenses away from the sample and its holder. A 20x/0.75 has about 1 mm of working
distance, a 4x about 17 mm, and Z brings both closer to the sample at once: the one in the beam and
the one beside it. So there is **one Z limit** for the stand. It is worked out from every lens on the
turret, and the lens that would touch first sets it. ImSwitch checks every stage move against it
before the move starts, whichever interface it comes from.

This page is for using it. The rules, the formulas and worked examples are in
[LIMITS_AND_OBJECTIVE_MODEL.md](LIMITS_AND_OBJECTIVE_MODEL.md), section 4.

It is on unless someone switched it off on the **Objective** page. It needs two things before it can
work: a stored focus, and the Z direction that leads to the sample. While one is missing there is no Z
limit, and the Objective page says what is missing.

The page shows the limit at the present place, the lens that sets it and why, and one card per lens with
everything stored about it: name, magnification, NA, working distance, width of the front, focus, turret
position, the shift of its picture, the pixel size and when it was measured, and the exposure and gain it
was last used with. Motor Settings has the motors and their travel ranges only; the SiLA settings show the
limit without a way to change it. A refused move gives the same message everywhere, with a button to the page
that has the limit: the Objective page, or the travel range of the axis.

## Setting it up

1. Objective page: set the working distance (WD) and the width of the front of both lenses. "Choose from
   the lens list…" fills in typical values; compare them with the engraving on the lens. A lens without a working
   distance may pass its focus by only 300 µm, and that stops the other lens too: the 4x can then keep
   the 20x from its focus.
2. Run the FRAME calibration. It finds the Z direction to the sample and the focus of both lenses.
   Without it: say on the Objective page which direction leads to the sample, then focus with each lens
   and press "Use current" beside "In focus at Z".

**Stickers on the lenses.** Each lens of the list has a number. With two stickers of that number on the front
of the lens, "Read the stickers" in the dialog of the lens list finds the lens in the picture of the
observation camera and offers its values for this place on the turret. Nothing is taken without a click. A
sticker of another lens than the slot is set up for is an error message: read the engraving on the lens.

- `uv run --extra dev python scripts/lens_tag_sheet.py` writes the stickers as a PDF for A4. Print it at 100 %.
- They go on either side of the glass, not on the side of the next lens, with their white margin. The slope of the
  barrel is fine: on the Nikon 20x both were read as they are (FRAME, 2026-12-30). One readable sticker is enough.
- A slide above the lens can hide them, a pen line on it is enough: take the slides out first.
- The lens in the beam is lit from above and its stickers can drown in that light: switch the lamp off first.
- The list is `imswitch/_data/objectives.json`. A new lens gets a line there with the next free `tag`, up to
  49. A number that is on a lens is never given to another one.
- Which lens is in the beam comes from the optical axis in that picture, which the calibration of the slide
  scanner measures. Without it the numbers are read, but not where they are.

**A new sample.** The stored foci belong to the sample they were measured on. The limit follows the
sample in place through the places where it was found in focus:

- every autofocus that finds it, find sample, and the focus map of a scan;
- **"The sample is in focus here"** on the Objective page, under "The sample". Use the low magnification,
  which is in focus far away from the glass.

One or two autofocus results can only lower the limit. Three that do not lie on a line give the tilt of
the sample. What the operator says also raises the limit when the sample lies higher. The limit never
rises above the highest place measured: on a tilted slide, measure its far end too. The points,
and the focus maps of the scans, are forgotten when the sample is taken out (transport position) or
"Another sample is in" is pressed.

**Another lens or another holder.** The stored foci are then wrong, and the limit with them. The FRAME
calibration finds the new focus as long as it lies before the old limit.

**The limit stops the lens before the picture is sharp.** Go on with **"Stored focus"** under the live
picture of the Objective page, 10 or 100 µm a step: the lens, its stored focus and the Z limit go along
together, and the protection stays on. Watch the picture, and the lens. Press "Use current" when it is
sharp. The steps start within 100 µm of the stored focus, and end where another lens or the holder would
come too close.

## What is allowed

| | |
|---|---|
| Gap | The working distance; less when the sample is seen through glass of known thickness. With unknown glass the whole height difference to the stored focus counts as glass |
| Past the focus | Half the gap; 300 µm for a lens without a working distance |
| Under the sample holder | 300 µm below it, where the front of the lens reaches under it |
| Retract height | 2 mm below where the first lens would touch (`objective.retractUm`), or below the holder if that hangs lower. There and behind it the turret may turn, and X and Y may go anywhere |

Going back from the sample is always allowed. Checked is the way, not only the target: X, Y and Z of one
command run side by side, so every place in between has to be free. Where only an order makes a move
safe, ImSwitch goes back first and then sideways. A jog ends at the limit.

## What it does by itself

- **Changing the objective:** Z back to the retract height, the turret, then Z up to the focus. If the
  new lens would come too close there, it stays back and the page says why.
- **Homing X or Y:** Z back to the retract height first. Homing all: Z first, and it stays at its end
  switch until X and Y are done, where that is the end away from the sample.
- **After a power cycle** the board counts on from its last position; whether an axis was moved by hand
  meanwhile, it cannot know. Z has to be homed before it
  may approach the sample or the turret may turn ("Home Z" on the Objective page); X, Y and the turret count as being anywhere until they
  are homed. When ImSwitch starts it homes a turret that was not homed, and for that Z first;
  then the turret turns to the first lens.
- **Transport position:** on a FRAME it lies past the focus. It is refused unless the sample is out.
- **Stop** calls off everything that was still to come: the way sideways, the turret, Z back up.
- **FRAME calibration:** the turret turns with Z at its end switch; its focus searches end at the limit.
- **Focus lock:** a step that is refused ends the lock.

## The sample holder

"The sample holder" on the Objective page: drive the optical axis to the edges of the window and
press that side's button, or put a window of known size around the present place ("Middle is here").
The map shows how high the lens in the beam may go where.

Instead of a window, the underside of the holder can come from a 3D model (STL in mm, placed with its
middle where the optical axis is). It becomes a height map in 1 mm steps, kept in the user folder
(`objective_guard/holder.npz`).

## What it cannot do

* It knows the sample only from the stored foci and the points measured on it. A thicker slide put in
  without telling it can be hit within the allowed range.
* An autofocus on the wrong side of the glass counts as the sample too. It lowers the limit until the next
  one corrects it or "Another sample is in" is pressed; the message of the refused move says so.
* It counts in the stage's µm, the working distance is in real mm. A Z step size that is set too large
  makes the limit stricter than shown, one that is set too small makes it unsafe: check the step
  size (move Z by 1000 µm and measure) before relying on it.
* The gamepad talks to the motor boards directly and is not limited. The same holds for the board's own
  scripts and for other hosts.
* It works with the ESP32 stage and the virtual stage, not with a stage on the direct CANopen or the
  Micro-Manager driver.

## API (`/api/ObjectiveController/…`)

Lengths in µm, user frame, unless named mm.

| | |
|---|---|
| `getObjectiveGuard` | the whole state: `enabled`, `active`, `problem` (why it does not work); per lens focus, working distance, limit; `limit` here with the lens that sets it and the distance to it; `clearZ` (retract height); sample; holder |
| `setObjectiveGuardEnabled(enabled)` POST | on or off |
| `setObjectiveGuardSettings` POST | `turretClearanceUm`, `zTowardSample` (positive/negative), `holder` |
| `setObjectiveParameters(objectiveSlot, …)` | `workingDistance` (mm), `noseDiameter` (mm) and the other values of the lens |
| `getObjectiveLibrary` | the lenses to choose from (`imswitch/_data/objectives.json`) |
| `readLensTags` POST | the stickers the observation camera sees now: `[{tag, slot, lens}]`. Moves, lights and stores nothing |
| `addObjectiveGuardPoint` POST `{glassUm}` | the sample is in focus here |
| `clearObjectiveGuardSurface` POST | another sample |
| `teachHolderEdge(edge)` POST | `xMin`, `xMax`, `yMin`, `yMax`, `centre` |
| `setHolderModel`, `clearHolderModel` POST | the holder's underside from an STL |
| `getObjectiveGuardMap(slot, nx, ny)` | the limit over the travel, for drawing |
| `retractObjective` POST | Z back to the retract height |

A refused move is **409** `{reason: "objectiveGuard", message}`. The signal `sigObjectiveGuardChanged`
carries the state after each change, `sigStageLimit` the refusals.

Setup file: `objective.slots[k].focusZ`, `.workingDistanceMm`, `.noseDiameterMm`; `objective.protect`,
`.retractUm`, `.holder`; `zTowardSample` in the stage's managerProperties. The points measured on a sample
are not stored.

## Code

`model/stage_limits.py` rules · `managers/positioners/GuardedStage.py` asks them before each move ·
`controllers/objective_guard_api.py` endpoints · `model/lens_tags.py` stickers · `frontend/src/components/objective/` Objective page.
Tests: `_test/unit/test_stage_limits.py`, `test_guarded_stage.py`, `test_objective_guard_api.py`, `test_lens_tags.py`,
`test_objective_guard_board.py` (random commands from many threads against a simulated motor board).
