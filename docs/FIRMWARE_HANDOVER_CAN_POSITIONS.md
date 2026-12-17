# Firmware hand-over: wrong axis positions on the CANopen FRAME

For the work on [youseetoo/uc2-esp32](https://github.com/youseetoo/uc2-esp32). Observed from
ImSwitch on one FRAME, 2026-12-17, with the master on `ff0147d` (image
`esp32_UC2_canopen_master_release.bin`, built 2026-12-16). Line numbers are of that commit.
The firmware versions of the four motor satellites were not read; check them first.

Set-up: nodes 10, 11, 12, 13 are single-axis motor satellites for A, X, Y, Z
(stepper ids 0, 1, 2, 3).

## Summary

| # | What happens | How sure is the cause | Effect |
|---|---|---|---|
| 1 | X or Y is reported with **A's** position, in `/motor_get` and in move reports | From the code, and a fixed window per axis once per second fits it; not yet confirmed on the bus | Positions 30 mm off; a move can be reported finished too early; perhaps a false "homed" |
| 2 | A move that a limit switch ends is reported as a normal `isDone: 1` | Switch suspected, not proven; that the reason is not passed on is in the code | The host believes it arrived |
| 3 | `endoffset` of `/home_act` never reaches a satellite | From the code | The release distance in the setup does nothing on CAN |
| 4 | After the boards were flashed, Z = 0 was about 35 700 steps too low | Not known, three candidates below | Stored focus positions would drive the slide into the objective |

## 1. A's position in other axes

### Observed

Out of 295 complete `/motor_get` replies 8 were wrong, and out of 225 move reports 3. It was
always A's value, never another axis':

```text
{"motor":{"steppers":[{"stepperid":0,"position":99175},{"stepperid":1,"position":0},{"stepperid":2,"position":99175},{"stepperid":3,"position":0}]},"qid":26}
{"motor":{"steppers":[{"stepperid":0,"position":99175},{"stepperid":1,"position":99175},{"stepperid":2,"position":210890},{"stepperid":3,"position":0}]},"qid":115}
{"steppers":[{"stepperid":1,"position":99175,"isDone":1}],"qid":150}
```

In the first one Y has A's value although X, read in between, is right. So it is not a leftover
of the previous SDO read. The next reply, a second later, is right again.

The wrong replies come at fixed moments of the second. From 13:22 to 13:30 all six fell into
two narrow windows: at 346, 358, 359 and 364 ms, and at 979 and 998 ms. Between 335 and 375 ms
three replies were right and four wrong; the about 160 replies outside the windows were all
right. Something that repeats every second opens them.

A second test, after a restart, with all axes at rest: 2339 replies in 3 minutes. X carried A's
position in 42 of them (1.8 %), all between 775 and 825 ms of the second. Y did in 22 (0.9 %),
all between 750 and 775 ms, and Z once. Outside these windows there were none. Each axis
has its own window, and the windows do not move within the 3 minutes.

### Likely cause

All nodes are built with the same object dictionary, and a satellite also receives what is
meant for the master:

1. `lib/uc2_od/OD.c:60`: RPDO1 listens to COB-ID 0x18A, node 10's TPDO1, and writes it to
   `0x2001:01` (position), `0x2004:01` (status) and `0x2016:01` (homing). This is active on the
   satellites too. Nothing in `CANopenModule.cpp` switches it off.
2. Sub-index 01 is also where every single-axis satellite publishes **its own** values:
   TPDO1 maps `0x2001:01` (`OD.c:145`), and the master reads `0x2001:01` by SDO
   (`DeviceRouter.cpp`, `handleMotorGet`: `sub = route->subAxis + 1` = 1).
3. `syncModulesToTpdo()` rewrites the satellite's values only when its own position, status or
   homing state changes. At rest that is the heartbeat bit, once per second.

So A's message overwrites the values in X, Y and Z, and they stay wrong until that satellite's
next own change. The length of the window is the time between A's heartbeat and the
satellite's. It is constant after power-up and different for each axis.

While an axis moves, its values are rewritten every millisecond, but its TPDO may wait up to
10 ms (inhibit time). If A's message arrives in that time, the axis sends A's position **and
A's status**. The master sees "running -> stopped" and reports `isDone: 1`
(`applyRemoteMotorUpdate`), with A's position. That fits the three wrong move reports.

`0x2016:01` is overwritten as well. The master reports a homing as done when the state changes
to 2. If A was homed before, X, Y or Z could be reported "homed" while still homing. This was
not observed, only read in the code.

### Proposed fix

On satellites, switch the four motor RPDOs off before `CO_CANopenInitPDO()`
(`CANopenModule.cpp:1601`):

```cpp
if (runtimeConfig.isSlave()) {           // 0x18A..0x18D are for the master's slots
    OD_PERSIST_COMM.x1400_RPDOCommunicationParameter.COB_IDUsedByRPDO |= 0x80000000u;
    OD_PERSIST_COMM.x1401_RPDOCommunicationParameter.COB_IDUsedByRPDO |= 0x80000000u;
    OD_PERSIST_COMM.x1402_RPDOCommunicationParameter.COB_IDUsedByRPDO |= 0x80000000u;
    OD_PERSIST_COMM.x1403_RPDOCommunicationParameter.COB_IDUsedByRPDO |= 0x80000000u;
}
```

Check that no satellite needs one of them. The multi-axis satellites are affected too: they
also publish in `0x2001:01..04`. All satellites have to be flashed; the master alone does not
fix it.

### Test

- **Reproduce:** park the axes at four different positions and poll
  `{"task":"/motor_get","position":true}` for five minutes at about 10 Hz. Count replies in
  which two axes have the same steps, and note the time within the second.
- **Confirm the cause:** disconnect node 10. The errors must stop. Or read `0x2001:01` of
  node 11 by SDO right after node 10's TPDO1.
- **Accept the fix:** no wrong reply in five minutes, and none in 500 moves of X and Y with A at
  rest at another position.

ImSwitch asks again when two axes report the same steps (`ESP32StageManager.getPosition`,
commit `b7250a4e`). That hides the wrong replies, not the early `isDone`.

## 2. A move ended by a limit switch looks like a finished one

**Observed:** Z was sent from 6400 to 12800 steps and stopped at 11836. The report was
`{"steppers":[{"stepperid":3,"position":11836,"isDone":1}],"qid":171}` and then
`{"qid":171,"state":"done"}`. The collision detector was not armed. Z then came back to 0
without lost steps, so the motor did not stall.

**In the code:** `evaluateHardLimitForAxis()` on the satellite stops the motor and reports with
qid −3, but only on the satellite's own serial port. TPDO1 carries position, status and homing,
with no bit for the limit. The master sees "stopped" and reports success.

**Proposal:** use a free bit of the status word (`0x2004`, bit 2) for "stopped by a limit", and
let the master add it to the report, for example `"hardLimit":1` together with `isDone`.

## 3. `endoffset` is not forwarded

`DeviceRouter.cpp`, `handleHomeAct`, reads `endoffset` and passes it on for local axes. For
remote axes it writes speed, direction, timeout, `endstoprelease` and polarity, but not
`endoffset`. uc2rest sends only `endoffset`. The FRAME's setup asks for −10000 steps on Z, and
nothing happens.

If this is fixed, the sign needs care: Z homes with direction −1, so −10000 would drive it
back **into** the home switch. ImSwitch's setup files would have to change at the same time.

## 4. Z = 0 at the wrong height

**Observed:** on 2026-12-08 and 2026-12-15 the 4x objective was in focus at about Z = +8100 (ImSwitch
units, 0.3125 per step). On 2026-12-17 it was in focus at −3050. X and Y were right within
0.3 mm. In between the boards were flashed (2026-12-16), and the user homed the axes.

**Candidates, none of them proven:**

- **Stored position:** a satellite writes its position to flash when a move ends
  (`sendMotorPos`) and takes it back at start (`setup`, `"motor" + axis`). If the power goes
  during a move, or the flash is erased, the number no longer fits the place.
- **False "homed" (see 1):** ImSwitch sends the next move as soon as a homing is reported done. If
  the report came early, that move would interrupt the homing.
- **Wrong switch:** both ends of an axis share one input. After a start without a stored
  lockout direction, homing cannot tell which end it stands on.

**Proposal:** report per axis whether it has been homed since power-up (`0x2047`, "referenced",
exists for the encoder axes), and include it in `/motor_get`. The host can then refuse moves
to stored positions.
