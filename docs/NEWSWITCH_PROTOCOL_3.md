# newswitch with serial protocol 3

What has to change in newswitch before it can work with firmware and UC2-REST of serial protocol 3
(`feat/protocol-3`). For whoever takes on that work. Read on 2026-12-29 in newswitch 2.1.0 (`12ad4cb`); nothing
was run, so the sizes are estimates.

**It does not work as it is.** Nothing breaks by itself, though: newswitch pins UC2-REST to a commit, and that pin
is 62 commits older than the branch. It breaks when somebody moves the pin or flashes the new firmware.

| Transport in the `microscope.yml` | What happens with the new firmware |
|---|---|
| `canopen` (all of the configurations with a real board) | Axes move. Homing works on the board, but newswitch reports "failed or timed out" |
| `rest` | The connection fails at the import from `uc2rest.aio`: the event classes are gone |

Files below are in `backend/newswitch/managers/drivers/uc2/` unless a folder is named.

## First: the CAN bus (120 to 140 lines)

This is all that the present microscopes need.

- A motor board broadcasts its position, a status word and one more byte. This byte was the state of the homing.
  Now it is the number of the command that the status belongs to (`motor/MotionReport.h` of the firmware).
- `canopen_bus.py` `_homed()` waits for the old state, and so does `home_and_wait()` of uc2canopen 0.2, which the
  turret uses.
- Instead: write a number from 16 to 254 to object 0x200F, then the command. Wait for a status with that number and
  an end. DOCS/SERIAL_PROTOCOL.md of uc2-esp32, "On the CAN bus", has the order.
- A move gets a real end the same way. Today one that an end switch has blocked counts as arrived.

## Then: the serial port (260 to 320 lines)

| Place | Change |
|---|---|
| `rest_bus.py`, connecting | `AsyncUC2Client.create()` has no `identity`; without a board it raises `NoAnswer`, with an old one `FirmwareMismatch`. That error has the `port`, which flashing needs |
| `rest_bus.py`, events | `events()` gives dictionaries: `position`, `estop`, `message` |
| `rest_bus.py`, positions | the board sends none during a move of the host: ask with `get_positions()` while an axis moves, as ImSwitch does ten times a second |
| `rest_bus.py`, moves | `move_axis()` returns a `Move`; its `end` replaces the check of the position |
| `rest_bus.py`, homing | `home_axis()`. **Pass the direction**: newswitch passes none, the old default was +1, the new one is -1, and the wrong one drives an axis away from its switch |
| `rest_bus.py`, objective | drive axis A to the position of the slot, as `canopen_bus.py` does; the firmware has no `/objective_act` |
| `replies.py`, `firmware.py` | `/state_get` is flat: `uc2`, `firmware`, `image`, `board`, `role` |
| `instrument/options.py` | `identity` goes; direction, speed, polarity and offset of the homing come |
| `backend/pyproject.toml` | the pin of uc2-rest |

About 240 lines of tests go with it (`test_uc2_serial.py`, `test_uc2_firmware.py`, `test_records.py`).

## Watch out

- `on_start` of the firmware is `flash` unless a description says otherwise (`instrument/hardware.py`). A description
  that names an older release puts protocol 2 back on every board when the server starts. Change these pins together
  with the firmware.
- The pinned UC2-REST cannot talk to the new firmware either: it recognises a board by the `++` that is no longer
  sent. Library, firmware and newswitch change on the same day.
- `galvo_status` has a fault of its own: newswitch looks for `scan_active`, the firmware sends `scanActive`.
