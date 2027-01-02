# Numbers of the objective slots

A slot is **0 or 1** everywhere: in the setup file (`objective.slots[0]`), in the records
(`stage_limits.Objective.slot`), in `ObjectiveController` (`moveToObjective(slot)`,
`setObjectiveParameters(objectiveSlot, …)`, `getstatus()["currentObjective"]`), in the keys of the
pixel calibration (`objectiveId` `"0"` or `"1"`) and in the web app's state. `null` or `None` as the
current slot means that it is not known, for example while the turret moves or before it was homed.

Two places count from 1:

- **what a person reads**: the web app says "Slot 1" and "Slot 2",
- **SiLA**: a lens is addressed by its name, or as `"1"` and `"2"` when the names in the setup are
  empty or not unique (`sila2/io/frames.py`).

The board knows no slots. The turret is axis A, and each record has its position (`turretA`, µm).
